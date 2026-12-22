import unittest

import networkx as nx
import numpy as np
import torch

from experiment_utils.sdrf import rewiring_worker


class RewiringWorkerTest(unittest.TestCase):
    def test_undirected_gains_are_independent_of_target_order(self):
        # The middle edge of 0-1-2-3 has curvature zero. The candidates
        # create a triangle, a four-cycle, and a triangle, respectively.
        adjacency = torch.tensor(nx.to_numpy_array(nx.path_graph(4), dtype=int))
        candidates = [(0, 2), (0, 3), (1, 3)]

        for four_cycles in (False, True):
            expected = [5 / 6, 1 if four_cycles else 0, 5 / 6]
            for x, y in ((1, 2), (2, 1)):
                with self.subTest(four_cycles=four_cycles, target=(x, y)):
                    gains = rewiring_worker(candidates, 0.0, adjacency, x, y, four_cycles)
                    np.testing.assert_allclose(gains.numpy(), expected)
