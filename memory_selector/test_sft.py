"""Offline correctness tests. No pretrained weights or network required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import DIM, K
from .data import EmbeddingCache, MODEL
from .embed import build_cache
from .model import SegmentPointerPolicy, teacher_forcing_loss
from .prepare import atoms, choose
from .train import metrics


class PolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = SegmentPointerPolicy(embedding_dim=16, hidden_dim=16).eval()
        self.inputs = (torch.randn(3, 16), torch.randn(3, K, 16),
                       torch.ones(3, K, dtype=torch.bool))

    def test_local_rank_and_query(self):
        q, m, _ = self.inputs
        torch.testing.assert_close(self.model.rank, torch.arange(K) / 9)
        self.assertFalse(torch.allclose(self.model.fuse(q, m), self.model.fuse(-q, m)))

    def test_first_stop_and_action_average(self):
        with torch.no_grad():
            for p in self.model.parameters():
                p.zero_()
        targets = torch.tensor([[3, K, -100], [1, 2, K], [0, 8, K]])
        loss = teacher_forcing_loss(self.model, *self.inputs, targets)
        # Each gold selection masks one candidate, STOP is legal throughout SFT.
        expected = torch.tensor([11., 10., 11., 10., 9., 11., 10., 9.]).log().mean()
        torch.testing.assert_close(loss, expected)
        with torch.no_grad():
            self.model.stop.bias.fill_(100.)
        selected = self.model(*self.inputs)
        self.assertEqual(selected.sets(), [[0], [0], [0]])
        torch.testing.assert_close(selected.log_likelihood, torch.full((3,), -torch.log(torch.tensor(10.))))

    def test_gradients_and_variable_length(self):
        loss = teacher_forcing_loss(self.model, *self.inputs,
                                    torch.tensor([[3, K, -100], [1, 2, K], [0, 8, K]]))
        loss.backward()
        for param in self.model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        self.model.zero_grad()
        mask = self.inputs[-1]
        mask[0, 1:] = False
        mask[1, 3:] = False
        with torch.no_grad():
            self.model.stop.bias.fill_(-100.)
        sample = self.model(*self.inputs, greedy=False)
        self.assertEqual(sample.sets(), [[0], list(range(3)), list(range(K))])
        self.assertTrue(torch.isfinite(sample.log_likelihood).all())
        self.assertTrue(torch.isfinite(sample.entropy).all())
        (sample.log_likelihood + sample.entropy * 0.01).sum().backward()
        self.assertTrue(torch.isfinite(self.model.proj.weight.grad).all())

    def test_ties_and_partial_cover(self):
        target = atoms("[issue]a|b|c[PERSONA:Hard]")
        ranks, missed = choose(target, ["[issue]b", "[issue]a", "[issue]a"])
        self.assertEqual((ranks, missed), ([1, 2], ["c"]))
        row = dict(gold_indices=[0, 1], coverage_masks=[1, 2, 2], target_size=3)
        stats = metrics([row], [[0, 2]])
        self.assertEqual(stats["optimal_set_rate"], 1)
        self.assertEqual(stats["exact_match"], 0)
        self.assertEqual(stats["f1"], 0.5)
        self.assertAlmostEqual(stats["coverage"], 2/3)


class CacheTest(unittest.TestCase):
    def test_cache_reuse_and_batch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index_manifest.json").write_text(json.dumps(dict(
                embedding_model=MODEL, dimension=DIM, query_instruction="retrieve")))
            folders = [str(i) for i in range(K)]
            for f in folders:
                (root / f).mkdir()
                (root / f / "digest.txt").write_text("case " + f)
            row = dict(opening="example", folders=folders)
            for name in ("train", "validation", "test"):
                (root / (name + ".jsonl")).write_text(json.dumps(row))
            texts = []

            def encode(chunk):
                texts.extend(chunk)
                return torch.randn(len(chunk), DIM)

            cache = root / "features.npz"
            build_cache(root, cache, 16, lambda: encode, root)
            build_cache(root, cache, 16, lambda: self.fail("Cache miss"), root)
            self.assertEqual(len(texts), 11)
            self.assertIn("Instruct: retrieve\nQuery: example", texts)
            self.assertIn("case 0", texts)
            examples = [dict(row, gold_indices=[0]), dict(row, gold_indices=[2, 5])]
            batch, _ = EmbeddingCache(cache, root).collate(examples)
            self.assertEqual(batch["targets"].tolist(), [[0, K, -100], [2, 5, K]])
            self.assertEqual(tuple(batch["query_emb"].size()), (2, DIM))
            self.assertEqual(tuple(batch["memory_emb"].size()), (2, K, DIM))


if __name__ == "__main__":
    unittest.main()
