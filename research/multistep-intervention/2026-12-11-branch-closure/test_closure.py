import unittest

import numpy as np

from closure import decompose, growth, pairs, score, typed_direction


class BranchClosureTest(unittest.TestCase):
    def test_each_source_in_isolation(self):
        open_cut, pooled_cut = np.log([6., 4.]), np.log([4., 6.])
        identical = np.tile(pooled_cut, (2, 1))
        sisters = np.log([[2., 8.], [6., 4.]])
        increments = np.log([[.9, 1.8], [1.7, .8]])
        common_rates = np.array([[.2, .2], [.5, .5]])
        zeros = np.zeros_like(common_rates)
        cases = {
            "readout_weight": (open_cut, identical, increments, increments, increments, increments),
            "cut_dependent_rates": (open_cut, identical, zeros, common_rates, common_rates, common_rates),
            "sister_cut_difference": (pooled_cut, sisters, increments, increments, increments, increments),
            "conditional_suffix": (pooled_cut, identical, zeros, zeros, zeros, common_rates),
        }
        for name, (predicted, own, u_open, u_pool, u_own, observed) in cases.items():
            with self.subTest(name=name):
                true_count_change = np.log((np.exp(own) * np.exp(observed)).sum(1) / np.exp(own).sum(1))
                assignment, conditional = decompose(predicted, pooled_cut, own, u_open, u_pool,
                                                      u_own, observed, true_count_change)
                expected = np.mean(pairs(growth(predicted, u_open) - true_count_change) ** 2)
                self.assertGreater(expected, 1e-4)
                for term, value in assignment.items():
                    self.assertAlmostEqual(value, expected if term == name else 0., places=12)
                self.assertAlmostEqual(conditional, expected if name == "conditional_suffix" else 0.)

    def test_two_channel_direction_and_tied_choice(self):
        start = np.zeros((2, 2))
        corrected = np.array([[1., 0.], [0., 0.]])
        needed = np.array([[0., 1.], [0., 0.]])
        direction = typed_direction(start, corrected, needed)
        self.assertEqual(direction["projected_mse"], 0.)
        self.assertEqual(direction["orthogonal_mse"], .5)
        np.testing.assert_allclose(growth(np.log([6., 4.]) + 11., corrected),
                                   growth(np.log([6., 4.]), corrected), atol=1e-12)
        result = score(np.zeros(2), np.array([.2, -.2]), np.array([-.5, .5]))
        self.assertAlmostEqual(result["regret_count"], .2)
        self.assertAlmostEqual(result["regret_area"], .5)


if __name__ == "__main__":
    unittest.main()
