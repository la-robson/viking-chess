"""
Tests for the ratings of self-play networks.

Run with:  python -m unittest
"""
import unittest

from experiments.ratings import ratings


class RatingsTest(unittest.TestCase):
    def test_recovers_known_ratings(self):
        true = {"S1@0": 0, "b": 150, "c": 320}
        expected = lambda x, y: 1 / (1 + 10 ** ((true[y] - true[x]) / 400))
        found = ratings([(x, y, expected(x, y), 100000) for x, y in (("b", "S1@0"), ("c", "b"), ("c", "S1@0"))])
        for name, value in true.items():
            self.assertAlmostEqual(found[name][0], value, delta=0.5)

    def test_who_is_listed_first_does_not_matter_and_level_scores_are_level(self):
        one, two = ratings([("b", "S1@0", 0.7, 100)]), ratings([("S1@0", "b", 0.3, 100)])
        self.assertAlmostEqual(one["b"][0], two["b"][0], places=6)
        self.assertAlmostEqual(ratings([("b", "S1@0", 0.5, 100)])["b"][0], 0, places=6)

    def test_a_clean_sweep_is_finite_and_unconnected_players_are_left_out(self):
        found = ratings([("b", "S1@0", 1.0, 100), ("x", "y", 0.6, 100)])
        self.assertTrue(400 < found["b"][0] < 1500)
        self.assertEqual(set(found), {"S1@0", "b"})
        self.assertEqual(ratings([]), {"S1@0": (0.0, 0.0)})


if __name__ == "__main__":
    unittest.main()
