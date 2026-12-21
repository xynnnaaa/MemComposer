"""Fine-tune the SFT pointer policy using live Telecom simulations."""
import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import torch

from . import BANK, K, ROOT, WORK
from .data import EmbeddingCache, load_rows
from .model import SegmentPointerPolicy
from .rl import update, validate
from .rl_trials import BudgetExceeded, Trials, telecom


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=WORK / "data")
    p.add_argument("--cache", type=Path, default=WORK / "embeddings.npz")
    p.add_argument("--out", type=Path, default=WORK / "rl")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--checkpoint", type=Path,
                      default=ROOT / "memory_selector/checkpoint/best_validation_loss.ckpt")
    init.add_argument("--from-scratch", action="store_true")
    p.add_argument("--resume", action="store_true", help="Continue from OUT/last.ckpt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--entropy", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--k-max", type=int, default=7)
    p.add_argument("--k-penalty", type=float, default=.02)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--batch", type=int, default=8, help="Target number of informative groups")
    p.add_argument("--gen-batch", type=int, default=16, help="Queries per sampling round")
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=70, help="Telecom steps per training trial")
    p.add_argument("--val-max-steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5, help="0 disables paid validation")
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--max-simulations", required=True, type=int,
                   help="Cumulative attempt budget including validation and retries")
    a = p.parse_args(argv)
    if (min(a.batch, a.gen_batch, a.max_rounds, a.steps, a.trials, a.max_steps, a.val_max_steps,
            a.workers, a.save_every, a.max_simulations, a.k_max) < 1 or a.k_max > K
            or a.group_size < 2 or min(a.retries, a.eval_every) < 0
            or a.batch > a.gen_batch * a.max_rounds or min(a.lr, a.clip) <= 0
            or min(a.entropy, a.k_penalty) < 0
            or not all(map(math.isfinite, [a.lr, a.clip, a.entropy, a.k_penalty]))):
        p.error("Invalid training parameters or sampling limits")
    return a


def dataset(directory, bank=BANK):
    split = json.loads((directory / "split.json").read_text())
    train_ids, val_ids = set(split["train"]), set(split["validation"])
    if (len(train_ids) != 42 or len(val_ids) != 11 or train_ids & val_ids
            or (train_ids | val_ids) & set(split["test"])):
        raise ValueError("Expected disjoint 42/11 SFT split")
    sources = {f.parent.name: json.loads(f.read_text())["task_id"]
               for f in bank.glob("*/memory.json")}

    def read(name, tasks, windows):
        rows = [{k: r[k] for k in ("task_id", "opening_sample", "opening", "window", "folders")}
                for r in load_rows(directory, name) if r["window"] in windows]
        expected = {(t, o, w) for t in tasks for o in range(4) for w in windows}
        if len(rows) != len(expected) or {
            (r["task_id"], r["opening_sample"], r["window"]) for r in rows
        } != expected:
            raise ValueError(f"Unexpected {name} samples")
        for row in rows:
            pool = row["folders"]
            if len(pool) != K or len(set(pool)) != K or any(
                    sources[f] == row["task_id"] or sources[f] in split["test"] for f in pool):
                raise ValueError("Invalid or leaking candidate pool")
        return rows

    return read("train", train_ids, (0, 1)), read("validation", val_ids, (0,))


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def report(path, stats):
    path.write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")
    print(path.name, {k: v for k, v in stats.items() if not isinstance(v, list)}, flush=True)


def train(args, model, cache, train_rows, val_rows, trials, seeds):
    last = args.out / "last.ckpt"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in {"resume", "max_simulations", "workers", "retries", "steps", "save_every"}}
    config.update(seeds=seeds, data_sha256=hashlib.sha256(
        json.dumps([train_rows, val_rows], sort_keys=True).encode()).hexdigest())
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("RL configuration, seeds or dataset changed on resume")
        model.load_state_dict(state["selector_state_dict"])
    else:
        if last.exists() or trials.used:
            raise FileExistsError("Use --resume or a fresh output directory")
        epoch = None
        if not args.from_scratch:
            sft = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            for name, rows in (("train_tasks", train_rows), ("validation_tasks", val_rows)):
                if set(sft["config"][name]) != {r["task_id"] for r in rows}:
                    raise ValueError("Checkpoint and RL task splits differ")
            model.load_state_dict(sft["selector_state_dict"])
            epoch = sft["epoch"]
        state = dict(step=0, sft_epoch=epoch, config=config, best_pass1=-1., validated=0)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
    else:
        state.update(selector_state_dict=model.state_dict(), optimizer=optimizer.state_dict())
        save(state, last)
    print(f"SFT epoch {state['sft_epoch']}, RL step {state['step']}, "
          f"attempts {trials.used}/{args.max_simulations}", flush=True)
    while True:
        step = state["step"]
        if args.eval_every and step > state["validated"] and step % args.eval_every == 0:
            val = validate(model, cache, val_rows, trials, seeds, args, step)
            report(args.out / f"validation_{step:04d}.json", val)
            state.update(validated=step, validation=val)
            if val["pass1"] > state["best_pass1"]:
                state["best_pass1"] = val["pass1"]
                save(state, args.out / "best_validation_pass1.ckpt")
            save(state, last)
        if step >= args.steps:
            return state
        step += 1
        stats = update(model, optimizer, cache, train_rows, trials, seeds, args, step)
        report(args.out / f"step_{step:04d}.json", stats)
        state.update(step=step, metrics=stats, selector_state_dict=model.state_dict(),
                     optimizer=optimizer.state_dict())
        save(state, last)
        if step % args.save_every == 0:
            save(state, args.out / f"step_{step:04d}.ckpt")


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = args.out / "trials.sqlite"
        if not args.resume and not args.from_scratch and not args.checkpoint.is_file():
            raise FileNotFoundError(f"Missing SFT checkpoint {args.checkpoint}")
        if args.resume:
            if not journal.is_file() or not (args.out / "last.ckpt").is_file():
                raise FileNotFoundError("Resume requires both last.ckpt and trials.sqlite")
        elif any(p.name != ".lock" for p in args.out.iterdir()):
            raise FileExistsError("Use a fresh --out or --resume")
        rows, val = dataset(args.data)
        cache = EmbeddingCache(args.cache)
        all_rows = rows + val
        for i in range(0, len(all_rows), 32):
            cache.collate(all_rows[i:i+32])
        run_one, seeds = telecom(all_rows, args.trials)
        torch.manual_seed(args.seed)
        model = SegmentPointerPolicy()
        with closing(sqlite3.connect(journal)) as db:
            trials = Trials(db, run_one, args.workers, args.retries, args.max_simulations)
            train(args, model, cache, rows, val, trials, seeds)


if __name__ == "__main__":
    try:
        main(arguments())
    except BudgetExceeded as exc:
        raise SystemExit(f"{exc}. Increase --max-simulations and use --resume.") from None
