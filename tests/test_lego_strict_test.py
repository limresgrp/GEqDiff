"""Selection and reservation invariants for the independently held-out masks."""
import unittest

from lego.analysis.strict_test import select_round_robin


class SelectionTests(unittest.TestCase):
    def test_empty_sources_and_exhaustion_keep_template_balance(self):
        pools = {0: [], 1: ["a0", "a1", "a2"], 2: ["b0"], 3: ["c0", "c1"]}
        self.assertEqual(select_round_robin(pools, 5), ["a0", "b0", "c0", "a1", "c1"])

    def test_reservation_is_disjoint_from_evaluated_prefix(self):
        pools = {i: [(i, j) for j in range(20)] for i in range(10)}
        selected = select_round_robin(pools, 200)
        test, reserve = selected[:100], selected[100:]
        self.assertEqual(len(set(test)), 100)
        self.assertEqual(len(set(reserve)), 100)
        self.assertFalse(set(test) & set(reserve))
        self.assertEqual({sum(item[0] == i for item in test) for i in pools}, {10})

    def test_insufficient_novel_cases_fails_instead_of_reusing_cases(self):
        with self.assertRaises(ValueError):
            select_round_robin({0: ["one"]}, 2)


if __name__ == "__main__":
    unittest.main()
