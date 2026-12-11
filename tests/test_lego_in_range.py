"""Guard the independent-condition protocol and paired comparison semantics."""
import unittest
from pathlib import Path

import numpy as np

from lego.analysis.in_range import FIELDS, interleave_mask_sizes, jobs, validate_part
from lego.analysis.in_range_report import paired_metric, summarize_conditions
from lego.analysis.mask_space import connected_masks


class InRangeProtocolTests(unittest.TestCase):
    def test_connected_mask_enumeration_on_a_path_and_cycle(self):
        path = [{1}, {0,2}, {1,3}, {2}]
        self.assertEqual(set(connected_masks(path,2,3)), {(0,1),(1,2),(2,3),(0,1,2),(1,2,3)})
        cycle = [{1,3}, {0,2}, {1,3}, {2,0}]
        masks = list(connected_masks(cycle,2,3))
        self.assertEqual(len(masks),8)
        self.assertEqual(len(set(masks)),8)
        self.assertNotIn((0,2),masks)

    def test_connected_mask_cap_prevents_an_unfinished_exhaustive_claim(self):
        with self.assertRaises(ValueError):
            list(connected_masks([{1,2,3},{0,2,3},{0,1,3},{0,1,2}],2,3,cap=2))

    def test_interleaving_retains_identities_and_balances_available_sizes(self):
        examples = [dict(ligand_size=size, identity=(size, j)) for size in (2, 3, 8) for j in range(5)]
        selected = interleave_mask_sizes(examples, np.random.default_rng(1))
        self.assertEqual({x["identity"] for x in selected}, {x["identity"] for x in examples})
        for start in range(0, len(selected), 3):
            self.assertEqual({x["ligand_size"] for x in selected[start:start+3]}, {2, 3, 8})

    def test_shards_cover_each_draw_exactly_including_partial_last_shard(self):
        protocol = dict(test_conditions=7, draws_per_condition=4, shard_generations=10, regimes=["joint", "pos", "shape", "dipole"])
        for regime in protocol["regimes"]:
            indices = [j for field, start, stop in jobs(protocol) if field == regime for j in range(start, stop)]
            self.assertEqual(indices, list(range(28)))

    def test_prediction_resume_rejects_wrong_seed_and_active_fields(self):
        root = Path("/tmp/lego_in_range_test")
        protocol = dict(draws_per_condition=4, sampling_seed=123, checkpoint="/tmp/checkpoint.pth")
        sample = dict(conditioning_example_index=np.array(1), sampling_seed=np.array(128),
                      sampling_model_path=np.array(protocol["checkpoint"]),
                      sampling_input_path=np.array(str(root / "conditions.npz")),
                      sampling_decode_input_path=np.array(str(root / "decoder.npz")),
                      sampling_active_diffused_fields=np.array(list(FIELDS["joint"])))
        validate_part([sample], protocol, root, "joint", 5, 6)
        for key, bad in (("sampling_seed", np.array(127)), ("sampling_active_diffused_fields", np.array(["pos"]))):
            with self.assertRaises(ValueError):
                validate_part([dict(sample, **{key: bad})], protocol, root, "joint", 5, 6)

    def test_relaxed_paired_rate_has_correct_direction_and_condition_weighting(self):
        base = dict(source_assembly_id=0, conditional_example_id=0, reference_sha256="same")
        joint = [dict(base, valid_like_relaxed=1), dict(base, valid_like_relaxed=0)]
        control = [dict(base, valid_like_relaxed=0), dict(base, valid_like_relaxed=0)]
        result = paired_metric(joint, control, "valid_like_relaxed", seed=1)
        self.assertEqual(result["n_complete_pairs"], 1)
        self.assertTrue(result["higher_is_better"])
        self.assertEqual(result["absolute_difference"], .5)
        self.assertEqual(result["degradation_difference"], -.5)
        self.assertIsNone(result["relative_change_percent"])

    def test_all_draw_summary_does_not_hide_partial_success(self):
        base = dict(regime="joint", mode="raw", conditional_example_id=0, source_assembly_id=0,
                    source_sha256="source", num_nodes=20, num_designable=3, anchor_mean=1., shape_rmse=2.,
                    dipole_angle_deg=3., dipole_task_magnitude_rmse=.1)
        rows = [dict(base, draw_id=i, valid_like=int(i==0), valid_like_relaxed=int(i<3)) for i in range(4)]
        result = summarize_conditions(rows, 4)[0]
        self.assertEqual(result["valid_like_relaxed_passes"], 3)
        self.assertEqual(result["valid_like_relaxed_all_draws"], 0)
        self.assertEqual(result["valid_like_relaxed_any_draw"], 1)
        with self.assertRaises(ValueError):
            summarize_conditions(rows[:-1], 4)


if __name__ == "__main__":
    unittest.main()
