"""Read frozen features. Labels, task IDs and coverage masks stay outside model inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from . import BANK, DIM, K

MODEL = "Qwen3-Embedding-8B"


def load_rows(directory, name):
    with (directory / f"{name}.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def query_prefix(bank=BANK):
    manifest = json.loads((bank / "index_manifest.json").read_text())
    if manifest["embedding_model"] != MODEL or manifest["dimension"] != DIM:
        raise ValueError("Expected a Qwen3-Embedding-8B memory bank")
    return f"Instruct: {manifest['query_instruction']}\nQuery: "


def text_key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_features(path):
    with np.load(path, allow_pickle=False) as cache:
        if cache["model"].item() != MODEL or cache["pooling"].item() != "LAST":
            raise ValueError(f"Wrong embedding configuration in {path}")
        vectors, keys = cache["vectors"], cache["keys"].tolist()
    if (vectors.shape != (len(keys), DIM) or vectors.dtype != np.float32 or
            not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
        raise ValueError(f"Invalid embedding cache {path}")
    return dict(zip(keys, torch.from_numpy(vectors)))


class EmbeddingCache:
    def __init__(self, path: Path, bank=BANK):
        self.vectors = read_features(path)
        self.prefix = query_prefix(bank)
        self.memory_keys = {f.parent.name: text_key(f.read_text().strip())
                            for f in bank.glob("*/digest.txt")}

    def collate(self, rows):
        try:
            queries = [self.vectors[text_key(self.prefix + r["opening"])] for r in rows]
            memories = [torch.stack([self.vectors[self.memory_keys[f]] for f in r["folders"]])
                        for r in rows]
        except KeyError as exc:
            raise ValueError("Missing or changed features. Run memory_selector.embed again.") from exc
        batch = dict(query_emb=torch.stack(queries), memory_emb=torch.stack(memories),
                     valid_mask=torch.ones(len(rows), K, dtype=torch.bool))
        if "gold_indices" in rows[0]:
            targets = []
            for r in rows:
                ids = r["gold_indices"]
                if not ids or ids != sorted(set(ids)) or min(ids) < 0 or max(ids) >= K:
                    raise ValueError(f"Invalid local gold indices: {ids}")
                targets.append(torch.tensor(ids + [K], dtype=torch.long))
            batch["targets"] = pad_sequence(targets, batch_first=True, padding_value=-100)
        return batch, rows
