"""Reciprocal Anchor Consensus depends on evidence, not action identities."""
import unittest
import numpy as np
import torch

from rac import RAC, consensus, pooling


class ConsensusTests(unittest.TestCase):
    def choose(self, s, candidates=None, reverse=False, threshold=1.5):
        a, e = candidates if candidates else (0, 1)
        vectors = np.array([[1., 0.], [.96, .28], [-1., 0.]])
        relation = consensus.neighbors(vectors)
        source = torch.tensor([a])
        rival = torch.tensor([e])
        current = np.array([a if reverse else e])
        _, peer, gap = pooling.anchors(s)
        return consensus.decide(s, peer, gap, source, rival, current, relation, threshold)[0]

    def setUp(self):
        self.s = torch.zeros(1, 3, 8, 3)
        self.s[:, :, :, 0] = .07
        self.s[:, :, 0, 0] = .10
        self.s[:, 0, 6, 1] = .09

    def test_protect_only_when_related(self):
        self.assertEqual(self.choose(self.s), 0)
        self.assertEqual(self.choose(self.s, candidates=(0, 2)), 2)

    def test_shared_prediction_is_retained(self):
        # Frame scores favor class 0, but both text branches already chose class 1.
        self.assertEqual(self.choose(self.s, candidates=(1, 1)), 1)

        reader = RAC("open8", "hmdb51")
        native = np.arange(24).reshape(3, 8)
        _, times = reader.plan(native, 32)
        for label in (0, 1):
            feature = reader.words["base"][label]
            clip = np.tile(feature, (3, 8, 1))
            result = reader.predict(clip, times, 32, native)
            np.testing.assert_array_equal(result, [[label, label, label]])

    def test_brief_peak(self):
        self.s[:, 0, 6, 1] = .32
        self.assertEqual(self.choose(self.s), 1)
        self.assertEqual(self.choose(self.s, reverse=True), 0)

    def test_weak_held_view(self):
        self.s[:, 0, :, 2] = .17
        self.assertEqual(self.choose(self.s), 1)

    def test_tied_neighbors(self):
        np.testing.assert_array_equal(consensus.neighbors(np.eye(3)), [-1, -1, -1])

    def test_no_label_specific_behavior(self):
        self.assertEqual(self.choose(self.s[:, :, :, [1, 0, 2]], (1, 0)), 1)

    def test_text_neighbors_match_the_active_vocabulary(self):
        reader = RAC("mote8", "ucf101")
        self.assertEqual(reader.neighbor.shape, (len(reader.names),))
        self.assertEqual(reader.threshold, 1.5)
        np.testing.assert_array_equal(reader.neighbor, consensus.neighbors(reader.words["base"]))

    def test_tied_threshold_keeps_description(self):
        s = torch.zeros_like(self.s)
        s[:, :, :, 0] = .125
        s[:, 0, 6, 1] = .3125
        self.assertEqual(self.choose(s, threshold=1.5), 1)

    def test_opposition_at_an_omitted_position_is_still_used(self):
        # An uncertain 3rd class makes the rival peak dispensable for pooling.
        s = self.s.clone()
        s[0, 0, 6] = torch.tensor([.07, .32, .32])
        clock = torch.arange(24).reshape(1, 3, 8)
        protected, votes, gap = pooling.anchors(s)
        logits = 100 * s
        h = (logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
        dropped = pooling.omissions(h, clock, protected)
        self.assertTrue(dropped[0, 0, 6])
        self.assertTrue((votes == 0).all() and (gap.amax(2) > 0).all())
        self.assertEqual(self.choose(s), 1)
        self.assertEqual(self.choose(s.masked_fill(dropped[..., None], 0.)), 0)

    def test_overlapping_views_can_protect_a_shared_timestamp(self):
        clock = torch.arange(8).expand(1, 3, 8)
        protected, votes, gap = pooling.anchors(self.s)
        omitted = pooling.omissions(torch.zeros_like(gap), clock, protected)
        self.assertEqual(clock[protected].tolist(), [0, 0, 0])
        self.assertFalse(omitted[protected].any())
        self.assertTrue((votes == 0).all())
        self.assertEqual(self.choose(self.s), 0)

    def test_no_override_for_an_anchor_margin_of_zero(self):
        s = self.s.clone()
        s[0, 2, :, 2] = s[0, 2, :, 0]
        _, votes, gap = pooling.anchors(s)
        self.assertTrue((votes == 0).all())
        self.assertEqual(gap[0, 2].max().item(), 0)
        self.assertEqual(self.choose(s), 1)

    def test_both_phrasings_must_pass_on_the_same_two_anchors(self):
        # Each action phrase has 2 supporters in both cases. Only the first
        # clip has 2 positions where those supporters coincide.
        x = torch.zeros(2, 3, 8, 3)
        x[0, :, 2, :] = torch.tensor([[1., 1., 0.], [1., 1., 0.], [-1., -1., 0.]])
        x[1, :, 2, :] = torch.tensor([[1., 1., 0.], [1., -1., 0.], [-1., 1., 0.]])
        gap = torch.zeros(2, 3, 8)
        gap[:, :, 2] = 1.
        a, e = torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.long)
        terms = dict(first_real=np.array([[1.,0.,0.],[-1.,0.,0.]]),
                     second_real=np.array([[0.,1.,0.],[0.,-1.,0.]]),
                     first_blank=np.zeros((2,3)), second_blank=np.zeros((2,3)))
        check = lambda: consensus.confirm(x, gap, a, e, e.numpy(), a.numpy(), terms)
        np.testing.assert_array_equal(check(), [0, 1])
        # A positive setting margin vetoes the same anchor even if the action wins.
        terms["second_blank"] = terms["first_real"]
        np.testing.assert_array_equal(check(), [1, 1])
        terms["second_blank"] = np.zeros((2,3))
        terms["first_real"] = np.zeros((2,3))
        np.testing.assert_array_equal(check(), [1, 1])

    def test_confirmation_never_reopens_rejected_switches(self):
        # Identical decisions take the fast path and do not require a text lookup.
        a, e = torch.tensor([0, 0]), torch.tensor([1, 1])
        keep = np.array([0, 1])
        actual = consensus.confirm(torch.zeros(2,3,8,2), torch.zeros(2,3,8), a, e, keep, keep, {})
        np.testing.assert_array_equal(actual, keep)

    def test_missing_inputs_cannot_trigger_override(self):
        x = np.ones((3, 8, 768), dtype=np.float32)
        t = np.full((3, 8), -1)
        for key in ("mote8", "open8"):
            reader = RAC(key, "hmdb51")
            scores = x.mean(axis=(0, 1)) @ reader.words["base"].T
            actual = reader.predict(x, t, 32, t)
            np.testing.assert_array_equal(actual, np.full((1, 3), scores.argmax()))


if __name__ == "__main__":
    unittest.main()
