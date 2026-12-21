"""Teacher-forced Set Cover imitation. Only window 0 validation F1 selects the model."""
import argparse
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from . import WORK
from .data import EmbeddingCache, load_rows
from .model import SegmentPointerPolicy, teacher_forcing_loss


def metrics(rows, predictions):
    """Micro F1 across windows, macro coverage and optimality per example."""
    hits = predicted = gold = exact = optimal = count_error = 0
    coverage = 0.0
    for r, ids in zip(rows, predictions, strict=True):
        target, picked = set(r["gold_indices"]), set(ids)
        hits += len(target & picked)
        predicted += len(picked)
        gold += len(target)
        exact += picked == target
        count_error += abs(len(picked) - len(target))
        union = 0
        for i in picked:
            union |= r["coverage_masks"][i]
        coverage += union.bit_count() / r["target_size"]
        ceiling = 0
        for mask in r["coverage_masks"]:
            ceiling |= mask
        optimal += union == ceiling and len(picked) == len(target)
    n = len(rows)
    return dict(n=n, precision=hits/max(1, predicted), recall=hits/max(1, gold),
                f1=2*hits/max(1, predicted+gold), exact_match=exact/n,
                mean_k=predicted/n, gold_k=gold/n, mean_count_error=count_error/n,
                coverage=coverage/n, optimal_set_rate=optimal/n)


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    rows, predictions = [], []
    total = actions = 0
    for batch, examples in loader:
        data = to_device(batch, device)
        n = int((batch["targets"] != -100).sum())
        total += n * teacher_forcing_loss(model, **data).item()
        actions += n
        del data["targets"]
        predictions.extend(model(**data).sets())
        rows.extend(examples)
    result = metrics(rows, predictions)
    result["loss"] = total / actions
    for label, single in (("single", True), ("multi", False)):
        pairs = [(r, ids) for r, ids in zip(rows, predictions)
                 if (len(r["gold_indices"]) == 1) == single]
        if pairs:
            result[label] = metrics(*zip(*pairs))
    return result


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cache = EmbeddingCache(args.cache)
    train_rows = load_rows(args.data, "train")
    val = load_rows(args.data, "validation")
    if {r["task_id"] for r in val} & {r["task_id"] for r in train_rows}:
        raise ValueError("Training and validation tasks overlap")
    val0 = [r for r in val if r["window"] == 0]
    if not val0 or not train_rows:
        raise ValueError("Expected training rows and window 0 validation rows")
    args.out.mkdir(parents=True, exist_ok=True)
    log_dir = args.log_dir or args.out
    log_dir.mkdir(parents=True, exist_ok=True)
    history = log_dir / "metrics.jsonl"
    if history.exists() or any(args.out.glob("*.ckpt")):
        raise FileExistsError(f"Choose fresh output directories: {args.out}, {log_dir}")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["train_tasks"] = sorted({r["task_id"] for r in train_rows})
    config["validation_tasks"] = sorted({r["task_id"] for r in val})
    (log_dir / "config.json").write_text(json.dumps(config, indent=2)+"\n")

    def loader(rows, shuffle=False):
        return DataLoader(rows, batch_size=args.batch_size, shuffle=shuffle,
                          collate_fn=cache.collate,
                          generator=torch.Generator().manual_seed(args.seed))
    batches = loader(train_rows, shuffle=True)
    validation = loader(val0)
    training_eval = loader(train_rows)
    model = SegmentPointerPolicy().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print("Parameters", sum(p.numel() for p in model.parameters()))
    print("Validation W0 Top-1", metrics(val0, [[0]] * len(val0)))
    best_f1, lowest_loss, stale = -1.0, float("inf"), 0
    for epoch in range(1, args.epochs+1):
        model.train()
        for batch, _ in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = teacher_forcing_loss(model, **to_device(batch, args.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip,
                                           error_if_nonfinite=True)
            optimizer.step()
        stats = evaluate(model, validation, args.device)
        record = dict(epoch=epoch, train=evaluate(model, training_eval, args.device),
                      validation_window0=stats)
        with history.open("a") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
        print(f"Epoch {epoch} train loss {record['train']['loss']:.5f} "
              f"val0 loss {stats['loss']:.5f} F1 {stats['f1']:.4f} "
              f"K {stats['mean_k']:.2f} coverage {stats['coverage']:.4f}", flush=True)
        names = ["last"]
        if stats["loss"] < lowest_loss:
            lowest_loss = stats["loss"]
            names.append("best_validation_loss")
        if stats["f1"] > best_f1:
            best_f1, stale = stats["f1"], 0
            names.append("best_validation_f1")
        else:
            stale += 1
        for name in names:
            path = args.out / f"{name}.ckpt"
            tmp = path.with_suffix(".tmp")
            torch.save(dict(selector_state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                            config=config, metrics=record, epoch=epoch), tmp)
            tmp.replace(path)
        if stale >= args.patience:
            break
    print(f"Best validation window 0 micro F1 {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORK / "data")
    parser.add_argument("--cache", type=Path, default=WORK / "embeddings.npz")
    parser.add_argument("--out", type=Path, default=WORK / "sft")
    parser.add_argument("--log-dir", type=Path, help="Metrics and config directory (defaults to --out)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    train(parser.parse_args())
