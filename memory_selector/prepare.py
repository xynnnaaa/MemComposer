"""Prepare supervision only from the released 53-task Telecom training set."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from pyarrow import parquet

from . import BANK, DATA, K, ROOT, WORK

# Legacy evaluation scripts use sibling imports. Use the very same 1-based
# optimizer as the published local experiments, without running a simulation.
sys.path[:0] = [str(ROOT / "training/tau2_qwen"), str(ROOT / "memcomposer/tau2")]
try:
    from train74_setcover import atoms, choose
finally:
    del sys.path[:2]


def stratify(tasks, seed):
    # Largest remainder allocation for the 11 validation tasks: 6/4/1.
    groups = defaultdict(list)
    for task in sorted(tasks):
        n = len(atoms(task))
        groups[0 if n <= 3 else 1 if n <= 5 else 2].append(task)
    if [len(groups[i]) for i in range(3)] != [27, 18, 8]:
        raise ValueError("Expected released Telecom task counts 27/18/8")
    rng = random.Random(seed)
    return {t for i, n in enumerate((6, 4, 1)) for t in rng.sample(groups[i], n)}


def prepare(out, seed=42):
    folder = DATA / "training/tau2/qwen/telecom"
    source = {p.parent.name: json.loads(p.read_text())["task_id"]
              for p in BANK.glob("*/memory.json")}
    def read(name):
        rows = parquet.read_table(folder / name, columns=["extra_info"]).to_pylist()
        return [r["extra_info"] for r in rows]

    train, test = read("train.parquet"), read("val.parquet")
    tasks = {e["task_id"] for e in train}
    test_ids = {e["task_id"] for e in test}
    if len(test_ids) != 40 or test_ids.intersection(tasks) or test_ids.intersection(source.values()):
        raise ValueError("Invalid test split or test memories in training bank")
    val_ids = stratify(tasks, seed)
    outputs = {"train": [], "validation": [], "test": []}
    pools = defaultdict(list)
    openings = {}
    for split, rows in (("train", train), ("test", test)):
        for e in rows:
            task, op, w = e["task_id"], e["opening_sample"], e["window"]
            pool = e["folders"]
            sources = [source[f] for f in pool]
            if (len(pool) != K or len(set(pool)) != K or task in sources
                    or sources != e["source_task_ids"] or e["rank_offset"] != K*w):
                raise ValueError(f"Invalid candidates for {task}, opening {op}, window {w}")
            row = dict(task_id=task, opening=e["opening"], opening_sample=op,
                       window=w, rank_offset=K*w, folders=pool)
            if split == "test":
                if w != 0:
                    raise ValueError("Expected top-10 test candidates")
                outputs["test"].append(row)  # No test labels, no checkpoint selection here.
                continue
            key = (task, op)
            if openings.setdefault(key, e["opening"]) != e["opening"]:
                raise ValueError("Two windows must share the same opening")
            pools[key].extend(pool)
            target = atoms(task)
            ranks, _ = choose(target, sources)
            if not ranks:
                raise ValueError("Empty supervision incompatible with min_k=1")
            # Offline diagnostics only. Neither the task ID nor masks enter forward().
            bits = {name: 1 << j for j, name in enumerate(sorted(target))}
            row.update(gold_indices=[r-1 for r in ranks], target_size=len(target),
                       coverage_masks=[sum(bits[t] for t in atoms(s) & target) for s in sources])
            outputs["validation" if task in val_ids else "train"].append(row)

    expected = {(t, op, w) for t in tasks for op in range(4) for w in range(2)}
    if (len(train) != len(expected) or len(test) != 40 or
            {(e["task_id"], e["opening_sample"], e["window"]) for e in train} != expected):
        raise ValueError("Expected 53 tasks × four openings × two windows and 40 test rows")
    for fs in pools.values():
        if len(set(fs)) != 20 or max(Counter(source[f] for f in fs).values()) > 2:
            raise ValueError("Expected 20 distinct candidates, at most two per source task")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
        print(name, len(rows), "rows", len({r["task_id"] for r in rows}), "tasks",
              "gold K", dict(Counter(len(r["gold_indices"]) for r in rows if "gold_indices" in r)))
    (out / "split.json").write_text(json.dumps(dict(seed=seed, train=sorted(tasks-val_ids),
        validation=sorted(val_ids), test=sorted(test_ids)), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.out, args.seed)
