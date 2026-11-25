import unittest
import numpy as np
from zsconesep.audit_math import (paper_fidelity, upstream_fidelity, upstream_mask, paper_mask,
                                  transport_feasible, diagnostic_sinkhorn, mixed_labels)
from zsconesep.metrics import recall, subset_recall, retrieval_similarity
from zsconesep.contamination import BKTree, screen


class MathTests(unittest.TestCase):
    def test_fidelity_discrepancies(self):
        self.assertLess(paper_fidelity(.5, 0), 0)
        x = np.linspace(0, 1, 1001)
        f = upstream_fidelity(x, 0)
        self.assertTrue(np.all(f >= 0) and np.all(f <= .2500001))
        self.assertEqual(f[-1], 0)
        self.assertFalse(np.isfinite(upstream_fidelity([.1, .2], .3)).all())

    def test_transport_feasibility(self):
        u, v = np.full(4, .25), np.full(8, .125)
        self.assertFalse(transport_feasible(upstream_mask(4, []), u, v))
        for noisy in [[], [0], [0,1,2,3]]:
            self.assertTrue(transport_feasible(paper_mask(4, noisy), u, v))
        # All-noisy paper mask for B=1 blocks the sole positive column: impossible.
        self.assertFalse(transport_feasible(paper_mask(1, [0]), np.ones(1), np.full(2, .5)))

    def test_sinkhorn_labels(self):
        mask = paper_mask(4, [1, 3])
        plan = diagnostic_sinkhorn(np.zeros((4,8)), mask)
        self.assertEqual(plan.dtype, np.float32)
        self.assertEqual(plan.shape, (4,8))
        np.testing.assert_allclose(plan.sum(1), .25, atol=1e-6)
        np.testing.assert_allclose(plan.sum(0), .125, atol=1e-6)
        self.assertTrue(np.all(plan[~mask] == 0))
        labels = mixed_labels(plan, np.eye(4,8))
        np.testing.assert_allclose(labels.sum(1), 1, atol=1e-6)

    def test_sinkhorn_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            diagnostic_sinkhorn(np.zeros((4,8)), upstream_mask(4, []))
        with self.assertRaises(ValueError):
            diagnostic_sinkhorn(np.full((4,8), np.nan), paper_mask(4, []))
        with self.assertRaises(ValueError):
            mixed_labels(np.zeros((2,2)), np.eye(2))

    def test_fp32_sinkhorn_nonuniform_large_offset(self):
        cost = np.random.default_rng(42).uniform(0,1,(4,8)).astype(np.float32) + 1000
        mask = paper_mask(4, [1,3])
        plan = diagnostic_sinkhorn(cost, mask, epsilon=.1)
        self.assertTrue(np.isfinite(plan).all())
        np.testing.assert_allclose(plan.sum(1), .25, atol=1e-6)
        np.testing.assert_allclose(plan.sum(0), .125, atol=1e-6)

    def test_query_broadcast_problem(self):
        self.assertEqual(np.broadcast_shapes((4,1,1,256), (4,256)), (4,1,4,256))

    def test_similarity_dimensions(self):
        q, t = np.eye(3), np.eye(3)[:,:,None]
        np.testing.assert_equal(retrieval_similarity(q, t), np.eye(3))
        self.assertEqual(retrieval_similarity(q[:1], t).shape, (1,3))
        with self.assertRaises(ValueError):
            retrieval_similarity(np.ones((2,4)), t)

    def test_recall_and_reference_removal(self):
        s = [[10,9,8], [10,8,9]]
        result = recall(s, ["a","b","c"], ["b","b"], ["a","a"], ks=(1,2))
        self.assertEqual(result, {"R@1": 50., "R@2": 100.})
        self.assertEqual(subset_recall(s, ["a","b","c"], ["b","b"], ["a","a"], [["a","b"], ["a","b"]])["Rsub@1"], 100.)

    def test_invalid_metric_inputs(self):
        for ids, targets in [(["a","a"], ["a"]), (["a","b"], ["c"])]:
            with self.assertRaises(ValueError):
                recall([[1,2]], ids, targets)

    def test_hash_index(self):
        tree = BKTree()
        tree.add(0, "a")
        tree.add(3, "b")
        self.assertEqual(tree.query(1,1), [("a",1), ("b",1)])
        f = {"sha256": "s", "pixels": "p", "dhash": "0000000000000000"}
        r = screen({"source": f}, {"target": f})
        self.assertEqual({m["kind"] for m in r["matches"]}, {"exact_bytes", "exact_rgb_pixels", "near_candidate"})


if __name__ == "__main__":
    unittest.main()
