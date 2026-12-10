"""Protocol and manual backpropagation checks; run with unittest discovery."""
from pathlib import Path
import tempfile
import unittest
import json

import numpy as np

import benchmark as bench


class GraphExperimentTests(unittest.TestCase):
    def test_topologies(self):
        base = bench.lattice()
        bench.validate_graph(base)
        for seed in (7, 17, 2026):
            graph = bench.rewired(seed)
            bench.validate_graph(graph)
            self.assertFalse(np.array_equal(base, graph))
            np.testing.assert_array_equal(graph, bench.rewired(seed))
            self.assertTrue(any(set(graph[:, a]) & set(graph[:, b])
                                for a in range(16) for b in graph[:, a]))

    def test_no_cross_split_duplicates(self):
        rows, _ = bench.load_data(bench.DATA)
        rows[1]["test"][0] = "HELLO THERE!"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "repeated"):
                bench.load_data(path)

    def test_every_tensor_gradient(self):
        # Float64 finite differences on both graphs exercise neighbor indexing
        # and weight sharing across the two rounds independently of the optimizer.
        rng = np.random.default_rng(16)
        x = rng.normal(size=(4, 512)) / 16
        y = np.array([1, 3, 5, 7])
        p = {k: v.astype(np.float64) for k, v in bench.initialize(3).items()}
        self.assertEqual(sum(v.size for v in p.values()), 34506)
        for graph in [bench.lattice(), bench.rewired(13)]:
            grad = bench.gradients(x, y, p, graph)
            for name, values in p.items():
                direction = rng.normal(size=values.shape)
                direction /= np.linalg.norm(direction)
                losses = []
                original = values.copy()
                for sign in (1, -1):
                    values[:] = original + sign * 1e-5 * direction
                    prob = bench.forward(x, p, graph)[0]
                    losses.append(-np.log(prob[np.arange(4), y]).mean())
                values[:] = original
                self.assertAlmostEqual((losses[0]-losses[1])/2e-5,
                                       float(np.sum(grad[name]*direction)), places=7)

    def test_identical_graph_has_identical_results(self):
        _, splits = bench.load_data(bench.DATA)
        initial = bench.initialize(42)
        before = bench.fingerprint(initial.values())
        batches = np.random.default_rng(1).integers(80, size=(4, 8))
        first = bench.train(initial, batches, bench.lattice(), splits)
        self.assertEqual(first, bench.train(initial, batches, bench.lattice(), splits))
        self.assertEqual(before, bench.fingerprint(initial.values()))
