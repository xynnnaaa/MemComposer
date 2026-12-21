"""Export greedy selections in retrieval order, without running the executor."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import WORK
from .data import EmbeddingCache, load_rows
from .model import SegmentPointerPolicy


@torch.inference_mode()
def predict(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = SegmentPointerPolicy()
    model.load_state_dict(checkpoint["selector_state_dict"])
    model.to(args.device).eval()
    cache = EmbeddingCache(args.cache)
    loader = DataLoader(load_rows(args.data, args.split), batch_size=32, collate_fn=cache.collate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        for batch, rows in loader:
            batch.pop("targets", None)
            output = model(**{key: value.to(args.device) for key, value in batch.items()})
            for row, ids in zip(rows, output.sets(), strict=True):
                record = {key: row[key] for key in ("task_id", "opening", "opening_sample", "window")}
                record.update(indices=ids, folders=[row["folders"][i] for i in ids])
                print(json.dumps(record, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORK / "data")
    parser.add_argument("--cache", type=Path, default=WORK / "embeddings.npz")
    parser.add_argument("--checkpoint", type=Path, default=WORK / "sft/best_validation_f1.ckpt")
    parser.add_argument("--out", type=Path, default=WORK / "test_selections.jsonl")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    predict(parser.parse_args())
