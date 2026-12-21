"""On-policy group-relative REINFORCE. Only the SFT pointer network is trainable."""
import json
import random
from statistics import mean

import torch

from . import K
from .rl_trials import trial_key


def objective(logp, entropy, task, lengths, entropy_weight, k_penalty, k_max):
    """[groups, samples]. Dynamic filtering uses the unpenalized task reward."""
    keep = task.amax(dim=1) > task.amin(dim=1)
    reward = task - k_penalty * (lengths - k_max).clamp_min(0)
    advantage = (reward - reward.mean(dim=1, keepdim=True)).detach()
    losses = -(advantage * logp + entropy_weight * entropy).mean(dim=1)
    return losses, keep, advantage


def select(model, cache, rows, group_size, device, greedy=False):
    batch, _ = cache.collate(rows)
    inputs = {name: batch[name].to(device).repeat_interleave(group_size, dim=0)
              for name in ("query_emb", "memory_emb", "valid_mask")}
    return model(**inputs, greedy=greedy, min_k=1, max_k=K)


def evaluate_sets(trials, scope, rows, groups, seeds, limit, skip_identical=False):
    # Keep sample multiplicity for the baseline and the gradient, even for permutations.
    skipped = [skip_identical and len(set(map(tuple, group))) == 1 for group in groups]
    keys = [[[trial_key(scope, row, ids, seed, limit) for seed in seeds] for ids in group]
            if not skip else [] for row, group, skip in zip(rows, groups, skipped, strict=True)]
    results = trials.evaluate(key for group in keys for sample in group for key in sample)
    return [[[results[key]["reward"] for key in sample] for sample in group] for group in keys]


def update(model, optimizer, cache, rows, trials, seeds, args, step):
    # eval() disables dropout while retaining gradients for sampled actions including STOP.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    indices = list(range(len(rows)))
    random.Random(args.seed + step).shuffle(indices)
    group = args.group_size
    records, losses = [], []
    for round_id in range(args.max_rounds):
        start = round_id * args.gen_batch
        batch = [rows[i] for i in indices[start:start + args.gen_batch]]
        if not batch:
            break
        # A deterministic stream per round permits replay after interrupted API calls.
        torch.manual_seed(args.seed + step * args.max_rounds + round_id)
        sampled = select(model, cache, batch, group, args.device)
        sets = sampled.sets()
        groups = [sets[i:i+group] for i in range(0, len(sets), group)]
        scores = evaluate_sets(trials, f"train-{step}", batch, groups, seeds[:args.trials],
                               args.max_steps, skip_identical=True)
        logp = sampled.log_likelihood.view(-1, group)
        entropy = sampled.entropy.view_as(logp)
        lengths = logp.new_tensor([[len(ids) for ids in g] for g in groups])
        # Identical selections have exactly zero spread under deduplication. No API needed.
        task = logp.new_tensor([[mean(s) for s in g] if g else [0.] * group for g in scores])
        per_group, keep, advantage = objective(logp, entropy, task, lengths, args.entropy,
                                                args.k_penalty, args.k_max)
        actions = [[j for j, valid in zip(ids, mask) if valid] for ids, mask in
                   zip(sampled.indices.tolist(), sampled.selected_mask.tolist())]
        for i, row in enumerate(batch):
            used = bool(keep[i]) and len(losses) < args.batch
            if used:
                losses.append(per_group[i])
            records.append(dict(task_id=row["task_id"], opening_sample=row["opening_sample"],
                                window=row["window"], actions=actions[i*group:(i+1)*group],
                                sets=groups[i], successes=scores[i] or None,
                                task_reward=task[i].tolist() if scores[i] else None,
                                advantage=advantage[i].tolist(), informative=bool(keep[i]),
                                used=used, entropy=entropy[i].detach().mean().item()))
        if len(losses) == args.batch:
            break

    path = args.out / f"groups_{step:04d}.jsonl"
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    stats = dict(step=step, groups=len(records), used_groups=len(losses),
                 identical_groups=sum(r["successes"] is None for r in records),
                 zero_spread_groups=sum(not r["informative"] for r in records),
                 unique_sets=mean(len(set(map(tuple, r["sets"]))) for r in records),
                 mean_k=mean(len(s) for r in records for s in r["sets"]),
                 entropy=mean(r["entropy"] for r in records), attempts=trials.used)
    stats.update(trials.summary(f"train-{step}"))
    if not losses:
        raise RuntimeError(f"No informative groups within the sampling cap. {stats}")
    loss = torch.stack(losses).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
    optimizer.step()
    stats.update(loss=loss.item(), grad_norm=norm.item(),
                 used_task_reward=mean(mean(r["task_reward"]) for r in records if r["used"]))
    return stats


@torch.no_grad()
def validate(model, cache, rows, trials, seeds, args, step):
    model.eval()
    sets = select(model, cache, rows, 1, args.device, greedy=True).sets()
    results = evaluate_sets(trials, f"validation-{step}", rows, [[s] for s in sets],
                            seeds[:4], args.val_max_steps)
    scores = [g[0] for g in results]
    return dict(step=step, rows=len(rows), pass1=mean(map(mean, scores)),
                pass4=mean(int(all(s)) for s in scores), mean_k=mean(map(len, sets)),
                attempts=trials.used, sets=sets, successes=scores,
                **trials.summary(f"validation-{step}"))
