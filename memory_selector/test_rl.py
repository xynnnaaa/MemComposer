"""Offline RL tests. Never imports the live simulator or reads any API credential."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from . import K
from .model import SegmentPointerPolicy
from .rl import evaluate_sets, objective, update
from .rl_trials import BudgetExceeded, Trials, trial_key
from .train_rl import arguments, dataset, train


SEEDS = [626729, 373753, 361454, 1567]
ROW = dict(task_id="t", opening="q", opening_sample=0, window=0,
           folders=[f"m{i}" for i in range(K)])


class SyntheticCache:
    def collate(self, rows):
        return dict(query_emb=torch.ones(len(rows), 16),
                    memory_emb=torch.arange(K * 16).float().reshape(1, K, 16).expand(len(rows), -1, -1),
                    valid_mask=torch.ones(len(rows), K, dtype=torch.bool)), rows


def simulate(task, opening, folders, seed, base, limit):
    assert seed in SEEDS and base is None
    if task == "val":
        assert limit == 100
        score = int(seed != SEEDS[0])
    else:
        assert limit == 70
        score = int("m0" in folders)
    return dict(reward=score, termination="USER_STOP")


class RLTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.args = arguments(["--max-simulations", "500", "--device", "cpu", "--group-size", "16",
                               "--trials", "2", "--batch", "1", "--gen-batch", "1", "--steps", "1",
                               "--eval-every", "1", "--out", str(self.path)])
        torch.manual_seed(42)
        self.model = SegmentPointerPolicy(embedding_dim=16, hidden_dim=16)

    def test_raw_reward_filter_and_mean_only_gradient(self):
        logp = torch.zeros(2, 3, requires_grad=True)
        entropy = torch.ones_like(logp, requires_grad=True)
        task = torch.tensor([[.5, .5, .5], [.5, .625, .5]], requires_grad=True)
        lengths = torch.tensor([[2, 8, 10], [1, 8, 1]])
        loss, keep, adv = objective(logp, entropy, task, lengths, .01, .02, 7)
        self.assertEqual(keep.tolist(), [False, True])
        torch.testing.assert_close(adv[1], torch.tensor([-.035, .07, -.035]))
        loss[keep].mean().backward()
        torch.testing.assert_close(logp.grad[1], -adv[1]/3)
        torch.testing.assert_close(logp.grad[0], torch.zeros(3))
        self.assertAlmostEqual(entropy.grad[1, 1].item(), -.01/3)
        self.assertIsNone(task.grad)

    def test_permutation_dedup_scope_and_resume(self):
        run = Mock(side_effect=simulate)
        groups = [[[1, 0], [0, 1], [2]]]
        for scope, count in [("train-1", 4), ("train-1", 4), ("train-2", 8)]:
            trials = Trials(self.db, run, 1, 0, 8)
            values = evaluate_sets(trials, scope, [ROW], groups, SEEDS[:2], 70)
            self.assertEqual(values, [[[1, 1], [1, 1], [0, 0]]])
            self.assertEqual(run.call_count, count)
        self.assertEqual(run.call_args_list[0].args[2], ["m0", "m1"])
        with self.assertRaises(BudgetExceeded):
            evaluate_sets(trials, "train-2", [dict(ROW, opening="q2")], groups, SEEDS[:2], 70)
        self.assertEqual(run.call_count, 8)
        self.assertEqual(evaluate_sets(trials, "x", [ROW], [[[0], [0]]], SEEDS, 70, True), [[]])

    def test_retry_and_exhaustion(self):
        key = trial_key("train-1", ROW, [0], 1, 70)
        run = Mock(side_effect=[OSError(), dict(reward=1, termination="MAX_STEPS"), OSError()])
        trials = Trials(self.db, run, 1, 1, 3)
        self.assertEqual(trials.evaluate([key])[key]["reward"], 0)
        self.assertEqual(trials.used, 2)
        with self.assertRaises(BudgetExceeded):
            trials.evaluate([trial_key("train-2", ROW, [0], 1, 70)])
        with self.assertRaises(RuntimeError):
            Trials(self.db, Mock(side_effect=OSError()), 1, 0, 4).evaluate(
                [trial_key("train-2", ROW, [0], 1, 70)])

    def test_flat_groups_do_not_update(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        trials = Trials(self.db, lambda *a: dict(reward=0, termination="USER_STOP"), 1, 0, 200)
        with self.assertRaisesRegex(RuntimeError, "No informative groups"):
            update(self.model, optimizer, SyntheticCache(), [ROW, ROW], trials, SEEDS, self.args, 1)
        self.assertFalse(optimizer.state)
        records = (self.path / "groups_0001.jsonl").read_text().splitlines()
        self.assertEqual(len(records), 2)
        self.assertFalse(any(json.loads(line)["used"] for line in records))

    def test_sft_update_validation_and_resume(self):
        self.args.checkpoint = self.path / "sft.ckpt"
        torch.save(dict(epoch=43, selector_state_dict=self.model.state_dict(),
                        config=dict(train_tasks=["t"], validation_tasks=["val"])), self.args.checkpoint)
        before = self.model.stop.bias.detach().clone()
        val = [dict(ROW, task_id="val")]
        def launch(args):
            with closing(sqlite3.connect(args.out / "trials.sqlite")) as db:
                trials = Trials(db, simulate, 2, 0, 500)
                return train(args, self.model, SyntheticCache(), [ROW], val, trials, SEEDS)

        state = launch(self.args)
        self.assertEqual(state["sft_epoch"], 43)
        self.assertFalse(self.model.training)
        self.assertFalse(torch.equal(self.model.stop.bias, before))
        self.assertEqual(state["best_pass1"], .75)
        self.assertEqual(state["validation"]["pass4"], 0.)
        self.assertTrue((self.path / "best_validation_pass1.ckpt").exists())
        self.args.resume, self.args.steps = True, 2
        resumed = launch(self.args)
        self.assertEqual(resumed["step"], 2)
        self.model = SegmentPointerPolicy(embedding_dim=16, hidden_dim=16)
        self.args.out = self.path / "continuous"
        self.args.out.mkdir()
        self.args.resume = False
        continuous = launch(self.args)
        torch.testing.assert_close(resumed["selector_state_dict"], continuous["selector_state_dict"])
        self.assertEqual(resumed["metrics"], continuous["metrics"])

    def test_split_and_label_removal(self):
        split = dict(train=[str(i) for i in range(42)],
                     validation=[str(i) for i in range(42, 53)], test=["test"])
        (self.path / "split.json").write_text(json.dumps(split))
        for folder in ROW["folders"]:
            (self.path / folder).mkdir()
            (self.path / folder / "memory.json").write_text(json.dumps(dict(task_id="source")))
        for name in ("train", "validation"):
            with (self.path / f"{name}.jsonl").open("w") as stream:
                for task in split[name]:
                    for op in range(4):
                        for w in (0, 1):
                            print(json.dumps(dict(ROW, task_id=task, opening_sample=op, window=w,
                                                  gold_indices=[99], coverage_masks=[1])), file=stream)
        rows, val = dataset(self.path, self.path)
        self.assertEqual((len(rows), len(val)), (336, 44))
        self.assertEqual({r["window"] for r in val}, {0})
        self.assertEqual(set(rows[0]), set(ROW))
        (self.path / "m0/memory.json").write_text(json.dumps(dict(task_id="0")))
        with self.assertRaises(ValueError):
            dataset(self.path, self.path)


if __name__ == "__main__":
    unittest.main()
