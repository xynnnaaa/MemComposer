"""Telecom adaptation of vcahce_share's native SegmentPointerPolicy and SFT loss."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

from . import DIM, K


@dataclass
class Selection:
    indices: torch.Tensor
    selected: torch.Tensor
    selected_mask: torch.Tensor
    log_likelihood: torch.Tensor
    entropy: torch.Tensor
    span_starts: torch.Tensor | None = None
    span_ends: torch.Tensor | None = None
    span_mask: torch.Tensor | None = None

    def sets(self):
        """Zero-based local positions in retrieval order. Ignore padded actions."""
        return [sorted(i for i, keep in zip(ids, mask) if keep)
                for ids, mask in zip(self.indices.tolist(), self.selected_mask.tolist())]


class SegmentPointerPolicy(nn.Module):
    def __init__(self, embedding_dim=DIM, hidden_dim=256, layers=2, heads=4):
        super().__init__()
        self.proj = nn.Linear(embedding_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fusion = nn.Linear(4 * hidden_dim + 1, hidden_dim)
        self.register_buffer("rank", torch.arange(K, dtype=torch.float32) / (K - 1))
        self.project = nn.Identity()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.contextualizer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.query = nn.GRUCell(hidden_dim, hidden_dim)
        self.start = nn.Parameter(torch.zeros(1, hidden_dim))
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pointer_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.stop = nn.Linear(hidden_dim, 1)
        self.scale = hidden_dim ** -0.5

    def fuse(self, query_emb, memory_emb):
        if memory_emb.shape != (query_emb.size(0), K, query_emb.size(1)):
            raise ValueError("Expected [B,D] queries and [B,10,D] memories")
        m = self.norm(self.proj(memory_emb))
        q = self.norm(self.proj(query_emb)).unsqueeze(1).expand_as(m)
        rank = self.rank.to(m).view(1, K, 1).expand(m.size(0), -1, -1)
        return self.fusion(torch.cat((q, m, q * m, (q - m).abs(), rank), dim=-1))

    def encode(self, query_emb, memory_emb, valid_mask):
        x = self.fuse(query_emb, memory_emb)
        encoded = self.contextualizer(self.project(x), src_key_padding_mask=~valid_mask)
        state = encoded.masked_fill(~valid_mask.unsqueeze(-1), 0).sum(1)
        state = state / valid_mask.sum(1, keepdim=True).clamp_min(1)
        return x, self.key(encoded), state

    def step(self, keys, state, decoder_input, available, can_stop):
        state = self.query(decoder_input, state)
        scores = (keys * self.pointer_query(state).unsqueeze(1)).sum(-1) * self.scale
        logits = torch.cat((scores, self.stop(state)), dim=1)
        legal = torch.cat((available, can_stop[:, None]), dim=1)
        return state, logits.masked_fill(~legal, torch.finfo(logits.dtype).min)

    def select(self, query_emb, memory_emb, valid_mask, max_k=K, greedy=True, min_k=1):
        """Sample or decode without replacement. Keep gradients for future REINFORCE."""
        if not 1 <= min_k <= max_k <= K:
            raise ValueError("Require 1 <= min_k <= max_k <= 10")
        x, keys, state = self.encode(query_emb, memory_emb, valid_mask)
        batch = x.size(0)
        decoder_input = self.start.expand(batch, -1)
        available = valid_mask.clone()
        active = available.any(-1)
        rows = torch.arange(batch, device=x.device)
        chosen, masks, logps, entropies = [], [], [], []
        for step in range(max_k):
            can_stop = ~active | (step >= min_k)
            state, logits = self.step(keys, state, decoder_input, available, can_stop)
            dist = Categorical(logits=logits)
            action = logits.argmax(-1) if greedy else dist.sample()
            keep = active & (action != K)
            index = action.masked_fill(~keep, 0)
            chosen.append(index)
            masks.append(keep)
            logps.append(dist.log_prob(action).masked_fill(~active, 0))
            entropies.append(dist.entropy().masked_fill(~active, 0))
            decoder_input = x[rows, index]
            available = available & ~(F.one_hot(index, K).bool() & keep[:, None])
            active = keep & available.any(-1)
        indices = torch.stack(chosen, dim=1)
        return Selection(indices, x[rows[:, None], indices], torch.stack(masks, dim=1),
                         torch.stack(logps).sum(0), torch.stack(entropies).sum(0))

    def forward(self, query_emb, memory_emb, valid_mask, **kwargs):
        return self.select(query_emb, memory_emb, valid_mask, **kwargs)


def teacher_forcing_loss(policy, query_emb, memory_emb, valid_mask, targets):
    """Targets are [B,T] with STOP=10 and ignored padding=-100."""
    x, keys, state = policy.encode(query_emb, memory_emb, valid_mask)
    rows = torch.arange(x.size(0), device=x.device)
    decoder_input = policy.start.expand(x.size(0), -1)
    available = valid_mask.clone()
    # Keep the reference SFT convention: STOP competes even at step zero.
    can_stop = torch.ones_like(valid_mask[:, 0])
    scores = []
    for action in targets.unbind(1):
        state, logits = policy.step(keys, state, decoder_input, available, can_stop)
        scores.append(logits)
        keep = (action >= 0) & (action < K)
        index = action.masked_fill(~keep, 0)
        decoder_input = torch.where(keep[:, None], x[rows, index], decoder_input)
        available = available & ~(F.one_hot(index, K).bool() & keep[:, None])
    return F.cross_entropy(torch.stack(scores, dim=1).flatten(0, 1), targets.flatten(),
                           ignore_index=-100)
