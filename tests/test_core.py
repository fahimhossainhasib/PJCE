import unittest
import numpy as np
from sklearn.metrics import f1_score
from sklearn.multioutput import ClassifierChain
from sklearn.tree import DecisionTreeClassifier
from pjce_thesis.models import Network, parameter_count
from pjce_thesis.fusion import constrain, marginal_estimates, weighted_fusion
from pjce_thesis.statistics import macro_f1, paired
from pjce_thesis.baselines.chains import CHADE, fusion, ORDER
from pjce_thesis.baselines.pairwise import fit, score, scalar
from pjce_thesis.baselines.meta import metafeatures
from pjce_thesis.baselines.geometry import build_boxes
from pjce_thesis.data import normalized


class TestCore(unittest.TestCase):
    def test_parameters(self):
        for width, outputs, members, total in [
            (250, 4, 6, 402024),
            (625, 3, 1, 401253),
            (625, 4, 1, 401879),
            (250, 2, 6, 399012),
            (623, 4, 1, 399347),
        ]:
            self.assertEqual(parameter_count(width, outputs, members=members), total)
            self.assertEqual(
                sum(p.numel() for p in Network(width, outputs).parameters()) * members,
                total,
            )

    def test_mask(self):
        p = np.full((1, 1, 4, 3), 0.1)
        p[..., 0] = 0.8
        q = np.ones((1, 1, 6, 4)) * 0.25
        masked = constrain(q, p)
        np.testing.assert_array_equal(masked[..., [1, 2]], 0)
        np.testing.assert_allclose(masked.sum(-1), 1)
        p[0, 0, 1] = [0.1, 0.8, 0.1]
        self.assertEqual(constrain(q, p)[0, 0, 0, 0], 0)
        np.testing.assert_allclose(constrain(np.zeros_like(q), p).sum(-1), 1)

    def test_average_not_max(self):
        q = np.zeros((1, 1, 6, 4))
        q[..., 3] = 1
        q[0, 0, 0] = [0, 1, 0, 0]
        scores = marginal_estimates(q).mean(-1)
        self.assertAlmostEqual(scores[0, 0, 0], 1 / 3)

    def test_fusion(self):
        p = np.array([[[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 1.0, 0]]]])
        np.testing.assert_allclose(
            weighted_fusion(np.zeros((1, 1, 4)), p), [[0.25, 0.5, 0.25]]
        )

    def test_chain_reference(self):
        r = np.random.default_rng(7)
        x = r.normal(size=(90, 12))
        y = r.integers(0, 2, (90, 4))
        q = r.normal(size=(20, 12))
        a = CHADE().fit(x, y)
        b = ClassifierChain(DecisionTreeClassifier(random_state=42), order=ORDER).fit(
            x, y
        )
        np.testing.assert_array_equal(a.select(q), b.predict(q).astype(bool))
        p = np.ones((1, 1, 4, 3)) / 3
        _, active = fusion(p, np.zeros((1, 1, 4), bool))
        self.assertTrue(active.all())

    def test_pairwise_scalar(self):
        import itertools

        h = np.array(list(itertools.product(range(3), repeat=4)))
        m = fit(h, np.arange(len(h)) % 3)
        for method in ["PA", "PP"]:
            np.testing.assert_array_equal(score(m, h, method), scalar(m, h, method))

    def test_statistics(self):
        cm = np.array([[2, 1, 0], [0, 1, 1], [0, 0, 2]])
        y = np.repeat(np.arange(3), cm.sum(1))
        p = np.concatenate([np.repeat(np.arange(3), row) for row in cm])
        self.assertAlmostEqual(macro_f1(cm), f1_score(y, p, average="macro"))
        r = paired(
            y,
            p,
            p,
            [str(i) for i in range(len(y))],
            randomizations=20,
            bootstrap_samples=20,
        )
        self.assertEqual(r["p"], 1)
        self.assertEqual(r["ci95_low_pp"], 0)
        self.assertEqual(r["ci95_high_pp"], 0)

    def test_meta_feature_shape(self):
        p = np.ones((10, 4, 3)) / 3
        ix = np.tile(np.arange(7), (2, 1))
        oi = np.tile(np.arange(5), (2, 1))
        self.assertEqual(
            metafeatures(p[:2], p, np.arange(10) % 3, ix, oi).shape, (2, 4, 21)
        )

    def test_boxes(self):
        x = np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.9]])
        a, b = build_boxes(x, 0.5)
        self.assertEqual(a.shape, (2, 2))
        np.testing.assert_allclose(a, [[0.1, 0.1], [0.9, 0.9]])
        np.testing.assert_allclose(b, [[0.2, 0.2], [0.9, 0.9]])

    def test_normalization(self):
        self.assertEqual(normalized("  Ａ\t b "), "A b")


if __name__ == "__main__":
    unittest.main()
