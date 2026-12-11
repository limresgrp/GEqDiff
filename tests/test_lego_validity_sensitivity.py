import unittest

from lego.analysis.validity_sensitivity import passes_validity


class ValiditySensitivityTests(unittest.TestCase):
    def test_relaxes_total_overlap_only(self):
        row = dict(V_eff=.05, N_severe=0, K_components=1)
        self.assertFalse(passes_validity(row))
        self.assertTrue(passes_validity(row, overlap_limit=.10))
        row["N_severe"] = 1
        self.assertFalse(passes_validity(row, overlap_limit=.10))
        row.update(N_severe=0, K_components=2)
        self.assertFalse(passes_validity(row, overlap_limit=.10))

    def test_boundaries_and_failed_geometry(self):
        self.assertTrue(passes_validity(dict(V_eff=.10, N_severe=0, K_components=1), overlap_limit=.10))
        self.assertFalse(passes_validity(dict(V_eff=0, N_severe=0, K_components=0)))
        self.assertFalse(passes_validity(dict(V_eff=float('nan'), N_severe=0, K_components=1)))

    def test_invalid_limits_raise(self):
        with self.assertRaises(ValueError):
            passes_validity(dict(V_eff=0, N_severe=0, K_components=1), overlap_limit=-1)


if __name__ == "__main__":
    unittest.main()
