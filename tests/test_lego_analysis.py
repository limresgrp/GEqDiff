"""Scientific invariants and failure semantics of the primitive analysis."""
import unittest
import numpy as np

from lego.analysis.metrics import field_metrics, primitive_rows, reference_digest, vector_cosines
from lego.analysis.statistics import cluster_draws, paired_comparison, summarize, wilson_interval
from lego.analysis.audit import condition_digest, source_digest, target_membership_split


def fixture():
    sample = {
        "brick_anchors": np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
        "brick_types": np.array(["1x1", "1x1"]),
        "brick_rotations": np.tile(np.eye(3), (2, 1, 1)).astype(np.float32),
        "brick_features": np.ones((2, 16), dtype=np.float32),
        "brick_dipoles": np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
        "sampled_brick_mask": np.array([True, False]),
    }
    for key in list(sample):
        if key.startswith("brick_"):
            sample["original_" + key] = sample[key].copy()
    sample["brick_anchors_raw"] = sample["brick_anchors"].copy()
    return sample


class PrimitiveMetricsTests(unittest.TestCase):
    def test_exact_reconstruction_and_geometry(self):
        for row in primitive_rows(fixture()):
            self.assertEqual(row["valid_like"], 1)
            self.assertEqual(row["K_components"], 1)
            self.assertEqual(row["V_eff"], 0)
            self.assertEqual(row["shape_rmse"], 0)
            self.assertEqual(row["dipole_angle_deg"], 0)
            self.assertEqual(row["dipole_energy_abs_error"], 0)

    def test_vector_rmse_block_partition_and_mask(self):
        s = fixture()
        s["brick_features"][0] += 1
        s["brick_features"][1] += 100  # fixed-context error excluded
        m = field_metrics(s)
        self.assertEqual(m["shape_rmse"], 4)
        self.assertEqual(m["shape_coefficient_rmse"], 1)
        self.assertAlmostEqual(sum(m[f"shape_l{i}_rmse"] ** 2 for i in range(4)), 16)

    def test_projection_repairs_small_overlap(self):
        s = fixture()
        s["brick_anchors_raw"][0, 0] = .04
        raw, vox = primitive_rows(s)
        self.assertAlmostEqual(raw["V_eff"], .03, places=6)
        self.assertEqual(raw["valid_like"], 0)
        self.assertEqual(raw["N_severe"], 0)
        self.assertEqual(vox["valid_like"], 1)
        self.assertEqual(vox["anchor_exact_lattice_fraction"], 1)

    def test_overlap_energy_failure_is_missing(self):
        s = fixture()
        s["brick_anchors_raw"][0, 0] = 1
        for row in primitive_rows(s):
            self.assertEqual(row["N_severe"], 1)
            self.assertEqual(row["valid_like"], 0)
            self.assertEqual(row["energy_available"], 0)
            self.assertIsNone(row["dipole_energy_abs_error"])

    def test_symmetry_equivalent_rotations(self):
        s = fixture()
        s["brick_rotations"][0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        row = field_metrics(s)
        self.assertEqual(row["orientation_matrix_angle_deg"], 90)
        self.assertEqual(row["decoded_footprint_accuracy"], 1)

    def test_zero_vector_conventions(self):
        p = np.array([[0., 0, 0], [0, 0, 0], [-1, 0, 0]])
        r = np.array([[0., 0, 0], [1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(vector_cosines(p, r)[0], [1, 0, -1])

    def test_no_silent_raw_fallback_or_empty_mask(self):
        s = fixture()
        del s["brick_anchors_raw"]
        with self.assertRaises(ValueError):
            primitive_rows(s)
        s = fixture()
        s["sampled_brick_mask"][:] = False
        with self.assertRaises(ValueError):
            field_metrics(s)

    def test_reference_digest_checks_conditioning_mask(self):
        s = fixture()
        h = reference_digest(s)
        s["sampled_brick_mask"] = ~s["sampled_brick_mask"]
        self.assertNotEqual(reference_digest(s), h)


class StatisticsTests(unittest.TestCase):
    def test_cluster_bootstrap_retains_repeated_source(self):
        # Only source A (values 0,0) or source B (10) can be resampled.
        draws = cluster_draws([0, 0, 10], ["a", "a", "b"], resamples=1000, seed=1)
        self.assertEqual(set(draws), {0, 10 / 3, 10})

    def test_missing_and_constant_values_are_explicit(self):
        summary = summarize([1, 1, None], [0, 1, 2])
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["missing"], 1)
        self.assertEqual(summary["ci_status"], "degenerate_observed_distribution")
        low, high = wilson_interval(100, 100)
        self.assertLess(low, .97)
        self.assertAlmostEqual(high, 1)

    def test_pairing_rejects_different_references(self):
        row = dict(source_assembly_id=0, conditional_example_id=0, reference_sha256="a", anchor_mean=1)
        with self.assertRaises(ValueError):
            paired_comparison([row], [dict(row, reference_sha256="b")], "anchor_mean")

    def test_zero_denominator_and_missing_energy_pairs(self):
        a = [dict(source_assembly_id=i, conditional_example_id=i, reference_sha256=str(i), error=1) for i in range(3)]
        b = [dict(r, error=0) for r in a]
        result = paired_comparison(a, b, "error")
        self.assertEqual(result["absolute_difference"], 1)
        self.assertIsNone(result["relative_change_percent"])
        a[0]["error"] = None
        result = paired_comparison(a, b, "error")
        self.assertEqual(result["n_conditions_total"], 3)
        self.assertEqual(result["n_complete_pairs"], 2)


class ProvenanceTests(unittest.TestCase):
    def test_training_duplicates_cannot_become_test_by_new_source_id(self):
        self.assertEqual(target_membership_split(True, False), "train")
        self.assertEqual(target_membership_split(True, True), "train")
        self.assertEqual(target_membership_split(False, True), "validation")
        self.assertEqual(target_membership_split(False, False), "test")

    def test_target_hash_ignores_translation_and_source_id_but_tracks_masks(self):
        sample = fixture()
        data = {"num_nodes": np.array([2]), "source_frame_id": np.array([0]),
                "pos": sample["brick_anchors"][None].copy(), "types": sample["brick_types"][None],
                "rotations": sample["brick_rotations"][None], "shape_features_raw": sample["brick_features"][None],
                "brick_dipoles_raw": sample["brick_dipoles"][None],
                "ligand_mask": sample["sampled_brick_mask"][None].copy()}
        source, condition = source_digest(data, 0), condition_digest(data, 0)
        data["source_frame_id"][0] = 999
        data["pos"] += 10
        self.assertEqual(source_digest(data, 0), source)
        self.assertEqual(condition_digest(data, 0), condition)
        data["ligand_mask"] = ~data["ligand_mask"]
        self.assertEqual(source_digest(data, 0), source)
        self.assertNotEqual(condition_digest(data, 0), condition)


if __name__ == "__main__":
    unittest.main()
