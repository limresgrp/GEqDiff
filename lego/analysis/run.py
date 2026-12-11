"""Reproduce the audit and analysis with python -m lego.analysis."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import subprocess
import numpy as np

from lego.analysis.audit import audit_runs, condition_digest, read_dataset, sample_provenance, sha256, source_digest, target_membership_split
from lego.analysis.metrics import primitive_rows, reference_digest
from lego.analysis.statistics import summarize, paired_comparison, wilson_interval
from lego.utils import load_samples


METRICS = ["V_eff", "N_severe", "K_components", "valid_like", "any_severe", "disconnected",
           "anchor_mean", "anchor_median", "anchor_rms", "anchor_max", "fixed_anchor_max",
           "anchor_below_one_fraction", "anchor_exact_lattice_fraction", "shape_rmse", "shape_coefficient_rmse",
           "shape_relative_rmse", "shape_cosine", "shape_l0_rmse", "shape_l1_rmse", "shape_l2_rmse", "shape_l3_rmse",
           "brick_type_accuracy", "orientation_matrix_angle_deg", "orientation_matrix_similarity", "decoded_footprint_accuracy",
           "dipole_cosine", "dipole_cosine_median", "dipole_angle_deg", "dipole_magnitude_rmse",
           "dipole_relative_magnitude_mean", "dipole_relative_magnitude_median", "dipole_energy_abs_error",
           "dipole_task_vector_rmse", "dipole_task_magnitude_rmse", "energy_available", "reference_valid_like"]
COMPARISONS = {
    "pos": ["anchor_mean", "anchor_rms", "anchor_max", "V_eff", "valid_like", "any_severe", "disconnected"],
    "shape": ["shape_rmse", "shape_l0_rmse", "shape_l1_rmse", "shape_l2_rmse", "shape_l3_rmse",
              "brick_type_accuracy", "decoded_footprint_accuracy", "orientation_matrix_angle_deg"],
    "dipole": ["dipole_cosine", "dipole_angle_deg", "dipole_magnitude_rmse", "dipole_task_vector_rmse", "dipole_task_magnitude_rmse", "dipole_energy_abs_error"],
}
LEGACY = [
    ("alpha", "alpha", "joint", "train_100_alpha.npz", "__alpha_interaction__"),
    ("beta", "beta", "joint", "train_100_beta.npz", "__beta_interaction__"),
    ("mixed", "mixed", "joint", "train_2000_mixed.npz", "__mixed__"),
    ("mixed_pos_2000", "mixed", "pos", "train_2000_mixed.npz", "__mixed__"),
    ("mixed_shape_2000", "mixed", "shape", "train_2000_mixed.npz", "__mixed__"),
    ("mixed_dipole_2000", "mixed", "dipole", "train_2000_mixed.npz", "__mixed__"),
    ("mixed_shape", "mixed_small", "shape", "train_100_mixed.npz", "__mixed_interaction__"),
    ("mixed_dipole", "mixed_small", "dipole", "train_100_mixed.npz", "__mixed_interaction__"),
]


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=Path("/scratch/angiod/GEqDiff/lego"))
    parser.add_argument("--fresh-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("analyses/lego/legacy"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("Use at least 100 bootstrap resamples")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.root
    runs = audit_runs(root)
    write_json(args.output / "training_audit.json", runs)
    specs = [dict(name=n, motif=m, regime=r, dataset=root / "dataset" / d, run=root / "results" / t,
                  path=root / "samples" / (n + ".npz"), fresh=False) for n, m, r, d, t in LEGACY]
    if args.fresh_root:
        specs += [dict(name="fresh_" + regime, motif="mixed", regime=regime,
                       dataset=args.fresh_root / "conditions.npz", run=root / "results" / "__mixed__",
                       path=args.fresh_root / (regime + ".npz"), fresh=True)
                  for regime in ("joint", "pos", "shape", "dipole")]
    all_rows, audits, continuity = [], [], []
    datasets = {}
    fresh_duplicate_audit = None
    fresh_seen = {}
    if args.fresh_root:
        sampling_manifest = json.loads((args.fresh_root / "sampling_manifest.json").read_text())
        for path, expected_hash in sampling_manifest["sha256"].items():
            if sha256(path) != expected_hash:
                raise ValueError(f"Sampling input or code has changed since generation: {path}")
        training = read_dataset(root / "dataset/train_2000_mixed.npz")
        fresh = read_dataset(args.fresh_root / "conditions.npz")
        datasets[root / "dataset/train_2000_mixed.npz"] = training
        datasets[args.fresh_root / "conditions.npz"] = fresh
        train_idx = np.loadtxt(root / "results/__mixed__/train_idcs.txt", dtype=int, ndmin=1)
        val_idx = np.loadtxt(root / "results/__mixed__/val_idcs.txt", dtype=int, ndmin=1)
        training_sources = {source_digest(training, int(i)) for i in train_idx}
        training_conditions = {condition_digest(training, int(i)) for i in train_idx}
        validation_conditions = {condition_digest(training, int(i)) for i in val_idx}
        for i in range(len(fresh["num_nodes"])):
            digest = condition_digest(fresh, i)
            fresh_seen[i] = (source_digest(fresh, i) in training_sources, digest in training_conditions, digest in validation_conditions)
        fresh_duplicate_audit = {
            "definition": "Exact ordered coordinates (translation removed), types, rotations, shape and raw dipole targets; condition identity additionally includes designable mask. Not rotation/permutation-invariant.",
            "distinct_training_source_targets": len(training_sources),
            "distinct_training_condition_targets": len(training_conditions),
            "n_conditions": len(fresh_seen),
            "matching_training_source_conditions": sum(x[0] for x in fresh_seen.values()),
            "matching_training_masked_conditions": sum(x[1] for x in fresh_seen.values()),
            "matching_only_validation_masked_conditions": sum(not x[1] and x[2] for x in fresh_seen.values()),
            "heldout_masked_conditions": sum(not x[1] and not x[2] for x in fresh_seen.values()),
            "source_matching_condition_ids": [i for i, x in fresh_seen.items() if x[0]],
            "mask_matching_condition_ids": [i for i, x in fresh_seen.items() if x[1]],
            "interpretation": "Fresh random draws do not imply novel geometries or masks. All draws are retained; seen/unseen mask subgroups are secondary audit strata.",
        }
    for spec in specs:
        print(f"Analyzing {spec['name']}...", flush=True)
        samples = load_samples(spec["path"])
        if spec["dataset"] not in datasets:
            datasets[spec["dataset"]] = read_dataset(spec["dataset"])
        data = datasets[spec["dataset"]]
        train = set(np.loadtxt(spec["run"] / "train_idcs.txt", dtype=int, ndmin=1).tolist())
        val = set(np.loadtxt(spec["run"] / "val_idcs.txt", dtype=int, ndmin=1).tolist())
        old_path = spec["path"].with_name(spec["path"].stem + "_metrics.json")
        old = json.loads(old_path.read_text()) if old_path.exists() else None
        if old is not None and len(old["records"]) != len(samples):
            raise ValueError(f"Legacy report length differs: {old_path}")
        cohort_rows, legacy_deltas = [], []
        for sample_id, sample in enumerate(samples):
            if spec["fresh"] and str(sample.get("sampling_model_path", "")) != str(spec["run"] / "best_model.pth"):
                raise ValueError("Fresh checkpoint path does not match protocol")
            provenance = sample_provenance(sample, data, train, val, fresh=spec["fresh"])
            common = dict(provenance, cohort=spec["name"], motif=spec["motif"], model_variant=spec["regime"],
                          evaluation_set="fresh" if spec["fresh"] else "legacy",
                          source_assembly_id=int(sample["source_frame_id"]),
                          conditional_example_id=int(sample["conditioning_example_index"]),
                          mask_id=int(sample["split_id"]), generated_sample_id=sample_id,
                          reference_sha256=reference_digest(sample),
                          active_fields=";".join(np.asarray(sample["sampling_active_diffused_fields"]).tolist()))
            if spec["fresh"]:
                source_seen, condition_seen, validation_seen = fresh_seen[common["conditional_example_id"]]
                split = target_membership_split(condition_seen, validation_seen)
                common.update(training_source_target_seen=int(source_seen), training_condition_target_seen=int(condition_seen),
                              validation_condition_target_seen=int(validation_seen), split=split, candidate_split=split,
                              split_provenance="exact_target_and_mask_membership_explicit_checkpoint")
            expected_fields = {"joint": {"pos", "shape_features", "dipole_direction"}, "pos": {"pos"},
                               "shape": {"shape_features"}, "dipole": {"dipole_direction"}}[spec["regime"]]
            if set(common["active_fields"].split(";")) != expected_fields:
                raise ValueError(f"Active sampling fields do not match cohort {spec['name']}")
            for row in primitive_rows(sample):
                row.update(common)
                cohort_rows.append(row)
                if old is not None:
                    previous = old["records"][sample_id]["score_card_raw" if row["mode"] == "raw" else "score_card"]
                    pm = previous["sampled"]["metrics"]
                    for newkey, oldkey in (("V_eff", "effective_overlap_volume"), ("N_severe", "severe_overlapping_pairs"),
                                           ("K_components", "num_components"), ("shape_coefficient_rmse", "shape_rmse"),
                                           ("dipole_energy_delta", "dipole_energy_delta")):
                        if row[newkey] is not None:
                            legacy_deltas.append((newkey, abs(float(row[newkey]) - float(pm[oldkey]))))
            if (sample_id + 1) % 25 == 0:
                print(f"  {sample_id + 1}/{len(samples)}", flush=True)
        all_rows.extend(cohort_rows)
        metadata_keys = [k for k in samples[0] if k.startswith("sampling_")]
        audits.append(dict(
            cohort=spec["name"], path=str(spec["path"]), sha256=sha256(spec["path"]),
            reference_dataset=str(spec["dataset"]), reference_dataset_sha256=sha256(spec["dataset"]),
            checkpoint_run=str(spec["run"]), checkpoint_link="recorded" if spec["fresh"] else "inferred_not_recorded",
            num_generated=len(samples), num_conditions=len({int(s["conditioning_example_index"]) for s in samples}),
            num_sources=len({int(s["source_frame_id"]) for s in samples}),
            candidate_split_counts=dict(Counter(r["candidate_split"] for r in cohort_rows if r["mode"] == "raw")),
            reference_match="all paired tensors and masks exactly match dataset",
            metadata_variants={k: sorted({json.dumps(np.asarray(s[k]).tolist()) for s in samples}) for k in metadata_keys},
            legacy_metric_max_absolute_differences={k: max(d for m, d in legacy_deltas if m == k) for k in {m for m, d in legacy_deltas}},
        ))
        if old is not None:
            continuity.append(dict(cohort=spec["name"], **old["summary"]))
    write_csv(args.output / "per_sample.csv", all_rows)
    write_json(args.output / "prediction_audit.json", audits)
    write_json(args.output / "legacy_summaries.json", continuity)
    paper = {
        "alpha": [85.18, 100., 90.94, 99.44, 100.],
        "beta": [81.32, 100., 89.91, 97.84, 100.],
        "mixed_pos_2000": [86.89, 100., None, None, 100.],
        "mixed_shape_2000": [None, None, 92.30, None, None],
        "mixed_dipole_2000": [None, None, None, 98.45, None],
        "mixed": [83.25, 99., 91.87, 98.45, 99.],
    }
    score_keys = ["mean_validity_score_raw", "mean_validity_score", "mean_shape_score", "mean_dipole_score", "mean_pose_score"]
    continuity_rows = []
    for saved in continuity:
        if saved["cohort"] not in paper:
            continue
        for key, published in zip(score_keys, paper[saved["cohort"]]):
            if published is not None:
                continuity_rows.append(dict(cohort=saved["cohort"], metric=key, manuscript_value=published,
                                            saved_summary_value=saved[key], difference=saved[key] - published,
                                            saved_relative_validity_raw=saved["mean_validity_relative_score_raw"] if key.endswith("validity_score_raw") else None))
    write_csv(args.output / "manuscript_score_audit.csv", continuity_rows)
    aggregate = []
    for spec in specs:
        for mode in ("raw", "voxelized"):
            rows = [r for r in all_rows if r["cohort"] == spec["name"] and r["mode"] == mode]
            subsets = {"all": rows}
            if not spec["fresh"]:
                subsets.update({"candidate_" + split: [r for r in rows if r["candidate_split"] == split]
                                for split in ("train", "validation")})
            else:
                subsets.update({"training_condition_" + status: [r for r in rows if r["training_condition_target_seen"] == seen]
                                for status, seen in (("seen", 1), ("unseen", 0))})
                subsets.update({"heldout_condition": [r for r in rows if r["split"] == "test"],
                                "validation_only_condition": [r for r in rows if r["split"] == "validation"]})
            for subset, subset_rows in subsets.items():
                for metric in METRICS:
                    summary = summarize([r.get(metric) for r in subset_rows], [r["source_assembly_id"] for r in subset_rows],
                                        resamples=args.bootstrap, seed=args.seed)
                    if metric in {"valid_like", "any_severe", "disconnected"}:
                        successes = sum(r[metric] for r in subset_rows)
                        lo, hi = wilson_interval(successes, len(subset_rows))
                        summary.update(successes=successes, iid_wilson_low=lo, iid_wilson_high=hi)
                    aggregate.append(dict(cohort=spec["name"], subset=subset, mode=mode, metric=metric, **summary))
    write_csv(args.output / "aggregate.csv", aggregate)
    validation_comparison = []
    for a in aggregate:
        if a["cohort"] not in {"mixed", "fresh_joint"} or a["metric"] not in {"valid_like", "anchor_mean", "shape_rmse", "brick_type_accuracy", "dipole_angle_deg", "dipole_magnitude_rmse"}:
            continue
        if a["cohort"] == "mixed" and a["subset"] == "candidate_validation":
            validation_comparison.append(dict(a, interpretation="6 legacy candidate validation conditions; checkpoint link inferred; sources shared with training; input-derived decoder"))
        elif a["cohort"] == "fresh_joint" and a["subset"] in {"all", "heldout_condition", "validation_only_condition"}:
            validation_comparison.append(dict(a, interpretation="fresh sampling draws; exact training/validation target-and-mask duplicates audited; familiar source targets; training-only decoder differs from legacy"))
    write_csv(args.output / "validation_vs_fresh.csv", validation_comparison)
    comparisons = []
    for prefix, joint_name in (("legacy", "mixed"), ("fresh", "fresh_joint")):
        if prefix == "fresh" and not args.fresh_root:
            continue
        for field, metrics in COMPARISONS.items():
            control_name = "mixed_" + field + "_2000" if prefix == "legacy" else "fresh_" + field
            for mode in ("raw", "voxelized"):
                joint = [r for r in all_rows if r["cohort"] == joint_name and r["mode"] == mode]
                control = [r for r in all_rows if r["cohort"] == control_name and r["mode"] == mode]
                for metric in metrics:
                    comparison = paired_comparison(joint, control, metric, resamples=args.bootstrap, seed=args.seed)
                    if comparison is not None:
                        comparisons.append(dict(evaluation_set=prefix, control=control_name, joint=joint_name,
                                                field=field, mode=mode, metric=metric, **comparison))
    write_csv(args.output / "sampling_ablation_comparisons.csv", comparisons)
    transitions = []
    for spec in specs:
        raw = [r for r in all_rows if r["cohort"] == spec["name"] and r["mode"] == "raw"]
        vox = [r for r in all_rows if r["cohort"] == spec["name"] and r["mode"] == "voxelized"]
        counts = Counter((r["valid_like"], v["valid_like"]) for r, v in zip(raw, vox))
        invalid = sum(not r["valid_like"] for r in raw)
        transitions.append(dict(cohort=spec["name"], n=len(raw), raw_invalid=invalid,
                                invalid_to_valid=counts[0, 1], invalid_to_invalid=counts[0, 0],
                                valid_to_invalid=counts[1, 0], valid_to_valid=counts[1, 1],
                                repaired_fraction=counts[0, 1] / invalid if invalid else None))
    write_csv(args.output / "projection_transitions.csv", transitions)
    if fresh_duplicate_audit is not None:
        write_json(args.output / "fresh_duplicate_audit.json", fresh_duplicate_audit)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "command": __import__("sys").argv,
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "bootstrap_resamples": args.bootstrap, "bootstrap_seed": args.seed,
                "source_hashes": {str(p): sha256(p) for p in sorted(Path("lego/analysis").glob("*.py"))},
                "metric_source_hash": sha256("lego/score_utils.py"),
                "sampler_source_hash": sha256("geqdiff/scripts/sample_lego.py")}
    write_json(args.output / "manifest.json", manifest)
    from lego.analysis.report import render
    render(args.output, all_rows, aggregate, comparisons, transitions, audits)
    print(f"Wrote {len(all_rows)} metric rows to {args.output}", flush=True)
