"""Checks for the released procedure. No video data or network access required."""
import itertools
import unittest

import numpy as np
import torch

from rac import RAC, MODELS, VOCABULARIES
from rac import evidence, pooling, schedule

torch.set_num_threads(2)


class PoolingTest(unittest.TestCase):
    def test_held_view_cannot_nominate_its_own_label(self):
        rng = torch.Generator().manual_seed(341)
        scores = torch.randn(18, 3, 8, 25, generator=rng)
        protected, nominations, gap = pooling.anchors(scores)
        for v in range(3):
            other = scores.clone()
            other[:, v] *= -100
            torch.testing.assert_close(nominations[:, v], pooling.anchors(other)[1][:, v])
            torch.testing.assert_close(protected[:, v].long().argmax(1), gap[:, v].argmax(1))

    def test_all_anchor_positions(self):
        indices = torch.tensor(list(itertools.product(range(8), repeat=3)))
        anchors = torch.zeros(len(indices), 3, 8, dtype=torch.bool)
        anchors.scatter_(2, indices.unsqueeze(-1), True)
        rng = torch.Generator().manual_seed(72)
        for grid in (torch.zeros(3, 8), torch.arange(24).reshape(3, 8),
                     torch.arange(24).reshape(8, 3).T, torch.randint(0, 13, (3, 8), generator=rng)):
            times = grid.expand_as(anchors)
            for scores in (torch.zeros_like(times), torch.rand(times.shape, generator=rng)):
                mask = pooling.omissions(scores, times, anchors)
                self.assertFalse((mask & anchors).any())
                self.assertTrue((mask.sum(2) == 2).all())
                order = times.flatten(1).argsort(dim=1, stable=True)
                dropped = mask.flatten(1).gather(1, order)
                self.assertTrue((dropped.reshape(-1, 6, 4).sum(2) == 1).all())
                self.assertFalse(dropped.unfold(1, 3, 1).all(-1).any())

    def test_assignment_against_full_enumeration(self):
        rng = np.random.default_rng(125)
        for _ in range(5):
            scores = torch.tensor(rng.random((1, 3, 8)))
            times = torch.tensor(rng.integers(0, 17, size=(1, 3, 8)))
            anchors = torch.zeros_like(scores, dtype=torch.bool)
            anchors[0, range(3), rng.integers(0, 8, size=3)] = True
            mask = pooling.omissions(scores, times, anchors)
            slots = times.flatten().argsort(stable=True).reshape(6, 4).numpy()
            assignments = np.array(list(itertools.product(*slots)))
            legal = np.all(np.column_stack([
                ((assignments // 8) == k).sum(1) == 2 for k in range(3)
            ]), 1)
            valid = legal & ~anchors.numpy().ravel()[assignments].any(1)
            optimum = scores.numpy().ravel()[assignments[valid]].sum(1).min()
            self.assertAlmostEqual(float(scores[mask].sum()), optimum, places=12)


class EvidenceTest(unittest.TestCase):
    def test_normalized_mix_can_reverse_the_sign(self):
        x = np.empty((1, 3, 8, 2))
        x[0, 0, :, 0] = -0.2
        x[0, 0, ::2, 1] = np.sqrt(0.96)
        x[0, 0, 1::2, 1] = -np.sqrt(0.96)
        x[0, 1:, :, 0] = 0.3
        x[0, 1:, :, 1] = np.sqrt(0.91)
        self.assertGreater(x[..., 0].min(2).mean(), 0)
        bound = -evidence.upper_support(x, np.array([[-1.0, 0.0]]))
        self.assertAlmostEqual(bound[0], -0.4 / 3, places=10)

    def test_shared_weights(self):
        x = np.tile(np.eye(2), (1, 3, 4, 1))
        act = np.array([[0.1, 0.8]])
        setting = np.array([[-0.4, 0.3]])
        paired = -evidence.upper_support(x, setting - act)
        separate = -evidence.upper_support(x, -act) - evidence.upper_support(x, setting)
        self.assertAlmostEqual(paired[0], 0.5)
        self.assertAlmostEqual(separate[0], -0.2)

    def test_bound_dominates_sampled_weights(self):
        rng = np.random.default_rng(213)
        x = evidence.unit(rng.normal(size=(17, 3, 8, 32)))
        directions = rng.normal(size=(17, 32))
        upper = evidence.upper_support(x, directions)
        for _ in range(128):
            weights = rng.dirichlet([0.1] * 8, size=(17, 3))
            z = evidence.unit((x * weights[..., None]).sum(2)).mean(1)
            self.assertTrue((np.einsum("ij,ij->i", z, directions) <= upper + 1e-8).all())

    def test_both_wordings_required(self):
        x = torch.tensor([1.0, 0.0]).expand(2, 3, 8, 2)
        words = {}
        for phrase in ("first", "second"):
            words[phrase + "_real"] = np.array([[1.0, 0.0], [0.0, 1.0]])
            words[phrase + "_blank"] = np.array([[0.0, 1.0], [1.0, 0.0]])
        args = (x, x[:, 0, 0].numpy(), np.array([0, 1]), np.array([1, 1]), words)
        np.testing.assert_array_equal(evidence.verify(*args), [0, 1])
        words["second_real"] = words["second_blank"].copy()
        np.testing.assert_array_equal(evidence.verify(*args), [1, 1])


class InterfaceTest(unittest.TestCase):
    def test_illustrated_schedule(self):
        native = np.array([[0, 15, 30, 45, 60, 75, 90, 94],
                           [36, 51, 66, 81, 96, 111, 126, 130],
                           [72, 87, 102, 117, 132, 147, 162, 166]])
        ids, ticks = schedule.plan(native, 202, "open8")
        self.assertEqual(ids, (0, 2, 3))
        np.testing.assert_array_equal(ticks[2], [38, 53, 109, 124, 175, 184, 193, 201])

    def test_all_banks_and_both_input_formats(self):
        rng = np.random.default_rng(654)
        native = np.arange(24, dtype=np.int64).reshape(3, 8)
        proposals = schedule.proposals(native, 32)
        for model, classes in itertools.product(MODELS, VOCABULARIES):
            reader = RAC(model, classes)
            x = rng.normal(size=(6, 8, reader.dim)).astype(np.float32)
            views, used = reader.plan(native, 32)
            full = reader.predict(x, proposals, 32, native)
            short = reader.predict(x[list(views)], used, 32, native)
            np.testing.assert_array_equal(full, short)
            self.assertIn(full[0, 2], list(full[0, :2]))
            with self.assertRaises(ValueError):
                reader.predict(x, proposals + 1, 32, native)
            with self.assertRaises(ValueError):
                reader.predict(x * 0, proposals, 32, native)

    def test_missing_times(self):
        x = np.ones((3, 8, 768), dtype=np.float32)
        t = np.full((3, 8), -1)
        for name in ("open8", "mote8"):
            y = RAC(name, "hmdb51").predict(x, t, 40, t)
            self.assertEqual(len(np.unique(y)), 1)
        with self.assertRaises(ValueError):
            RAC("xclip", "hmdb51").predict(x, t, 40, t)


if __name__ == "__main__":
    unittest.main()
