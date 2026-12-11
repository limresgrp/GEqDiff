"""Primitive diagnostics and paper artifacts for the frozen within-range test."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from lego.analysis.audit import read_dataset, sample_provenance, sha256
from lego.analysis.metrics import field_metrics, primitive_rows, reference_digest
from lego.analysis.run import COMPARISONS, METRICS, write_csv, write_json
from lego.analysis.statistics import paired_comparison, summarize, wilson_interval
from lego.analysis.strict_test import validate_manifest
from lego.analysis.validity_sensitivity import passes_validity
from lego.utils import load_samples


LABELS = {"joint": "Joint", "pos": "Coordinate only", "shape": "Shape only", "dipole": "Dipole only"}
EXTRA_METRICS = ["valid_like_relaxed", "dipole_predicted_norm_mean", "dipole_reference_norm_mean",
                 "fixed_shape_max", "fixed_dipole_task_max", "projection_exact_reconstruction"]
PRIMARY = {"pos": ["anchor_mean", "anchor_rms", "anchor_max", "valid_like", "valid_like_relaxed", "V_eff", "any_severe", "disconnected"],
           "shape": COMPARISONS["shape"] + ["shape_relative_rmse", "shape_cosine"],
           "dipole": COMPARISONS["dipole"]}


def paired_metric(joint, control, metric, seed):
    """Reuse condition pairing while declaring the relaxed pass rate higher-better."""
    if metric not in ("valid_like_relaxed", "shape_cosine"):
        return paired_comparison(joint, control, metric, seed=seed)
    a = [dict(r, valid_like=r[metric]) for r in joint]
    b = [dict(r, valid_like=r[metric]) for r in control]
    return paired_comparison(a, b, "valid_like", seed=seed)


def analyze(protocol, root, output):
    validate_manifest(root)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "mask_space_audit.json").exists():
        mask_audit = json.loads((output / "mask_space_audit.json").read_text())
        if (mask_audit["input_manifest_sha256"] != sha256(root / "manifest.json")
                or mask_audit["code_sha256"] != sha256(Path(__file__).with_name("mask_space.py"))
                or mask_audit["selected_conditions"] != protocol["test_conditions"]):
            raise ValueError("Input-space audit is stale or belongs to another protocol")
    prediction_manifest = json.loads((root / "prediction_manifest.json").read_text())
    if prediction_manifest["dataset_manifest_sha256"] != sha256(root / "manifest.json"):
        raise ValueError("Prediction/input manifest mismatch")
    for artifact in prediction_manifest["artifacts"]:
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError("Prediction artifact changed")
    data = read_dataset(root / "conditions.npz")
    identities = {int(r["conditional_example_id"]): r for r in csv.DictReader((root / "conditions.csv").open())}
    from geqdiff.scripts.sample_lego import _decode_with_input_knn
    library = read_dataset(root / "decoder.npz")
    decoder = dict(features=library["shape_features_raw"][0], types=library["types"][0], rotations=library["rotations"][0])
    rows, oracle, coverage = [], [], {}
    for regime in protocol["regimes"]:
        samples = load_samples(root / f"{regime}.npz")
        counts = Counter(int(s["conditioning_example_index"]) for s in samples)
        if set(counts) != set(identities) or set(counts.values()) != {protocol["draws_per_condition"]}:
            raise ValueError("Incomplete or duplicate condition coverage")
        from lego.analysis.in_range import validate_part
        validate_part(samples, protocol, root, regime, 0, len(samples))
        for generated_id, sample in enumerate(samples):
            idx = int(sample["conditioning_example_index"])
            identity = identities[idx]
            provenance = sample_provenance(sample, data, set(), set(), fresh=True)
            for key, expected in (("sampling_sampler", protocol["sampler"]),
                                  ("sampling_steps", protocol["steps"]),
                                  ("sampling_late_refine_from_step", protocol["late_refine_from_step"]),
                                  ("sampling_late_refine_factor", protocol["late_refine_factor"]),
                                  ("sampling_clash_guidance", False), ("sampling_clash_guidance_auto_scale", False)):
                if np.asarray(sample[key]).item() != expected:
                    raise ValueError(f"Unexpected sampler parameter: {key}")
            n = int(data["num_nodes"][idx])
            mask = np.asarray(sample["sampled_brick_mask"], dtype=bool).reshape(-1)
            fixed = ~mask
            task = data["dipole_direction"][idx, :n]
            fixed_shape = float(np.max(np.abs(sample["brick_features"][fixed] - sample["original_brick_features"][fixed])))
            fixed_dipole = float(np.max(np.abs(sample["brick_dipoles"][fixed] - task[fixed])))
            if regime == "joint" and generated_id % protocol["draws_per_condition"] == 0:
                decoded = _decode_with_input_knn(sample["original_brick_features"], decoder)
                ideal = dict(sample, brick_features=sample["original_brick_features"],
                             brick_dipoles=sample["original_brick_dipoles"], brick_types=decoded["brick_types"],
                             brick_rotations=decoded["rotations"])
                fm = field_metrics(ideal)
                oracle.append(dict(conditional_example_id=idx, brick_type_accuracy=fm["brick_type_accuracy"],
                                   decoded_footprint_accuracy=fm["decoded_footprint_accuracy"],
                                   orientation_matrix_angle_deg=fm["orientation_matrix_angle_deg"],
                                   orientation_type_matched_nodes=fm["orientation_type_matched_nodes"]))
            for metrics in primitive_rows(sample):
                if bool(metrics["valid_like"]) != passes_validity(metrics):
                    raise ValueError("Stored strict validity inconsistent with primitive diagnostics")
                relaxed = int(passes_validity(metrics, overlap_limit=protocol["primary_validity"]["effective_overlap_limit"]))
                metrics.update(provenance)
                metrics.update(cohort="in_range", motif="mixed", regime=regime, split="test",
                               model_variant="frozen_joint_checkpoint", conditional_example_id=idx,
                               source_assembly_id=int(identity["source_assembly_id"]), source_sha256=identity["source_sha256"],
                               condition_sha256=identity["condition_sha256"], generated_sample_id=generated_id,
                               draw_id=generated_id % protocol["draws_per_condition"], sampling_seed=int(sample["sampling_seed"]),
                               reference_sha256=reference_digest(sample), training_source_seen=1,
                               valid_like_relaxed=relaxed, relaxed_effective_overlap_limit=protocol["primary_validity"]["effective_overlap_limit"],
                               fixed_shape_max=fixed_shape, fixed_dipole_task_max=fixed_dipole,
                               projection_exact_reconstruction=int(metrics["anchor_exact_lattice_fraction"] == 1
                                 and metrics["decoded_footprint_accuracy"] == 1) if metrics["mode"] == "voxelized" else None,
                               position_generated=int(regime in ("joint", "pos")),
                               shape_generated=int(regime in ("joint", "shape")), dipole_generated=int(regime in ("joint", "dipole")))
                rows.append(metrics)
            if (generated_id + 1) % 100 == 0:
                print(f"Analyzed {regime}: {generated_id + 1}/{len(samples)}", flush=True)
        coverage[regime] = dict(generations=len(samples), conditions=len(counts), draws_per_condition=protocol["draws_per_condition"])
    aggregate, comparisons, transitions, sensitivity, subgroups = summarize_rows(protocol, rows)
    condition_summary = summarize_conditions(rows, protocol["draws_per_condition"])
    write_csv(output / "per_sample.csv", rows)
    write_csv(output / "aggregate.csv", aggregate)
    write_csv(output / "joint_vs_controls.csv", comparisons)
    write_csv(output / "projection_transitions.csv", transitions)
    write_csv(output / "validity_sensitivity.csv", sensitivity)
    write_csv(output / "subgroups.csv", subgroups)
    write_csv(output / "per_condition.csv", condition_summary)
    write_csv(output / "decoder_oracle.csv", oracle)
    for name in ("conditions.csv", "dataset_audit.json", "manifest.json", "prediction_manifest.json"):
        shutil.copyfile(root / name, output / ("dataset_manifest.json" if name == "manifest.json" else name))
    if not all(r["brick_type_accuracy"] == 1 and r["decoded_footprint_accuracy"] == 1 for r in oracle):
        raise ValueError("Reference decoder oracle failed; inspect before reporting shape decoding accuracy")
    fixed_anchor_max = max(r["fixed_anchor_max"] for r in rows)
    # Adding the fixed-context centroid back in float32 can introduce sub-micro
    # lattice-unit roundoff. Retain its measured value instead of calling it zero.
    if fixed_anchor_max > 1e-6 or max(r["fixed_shape_max"] for r in rows) != 0 or max(r["fixed_dipole_task_max"] for r in rows) > 1e-6:
        raise ValueError("Fixed context drifted")
    for raw, vox in zip(rows[::2], rows[1::2]):
        if raw["mode"] != "raw" or vox["mode"] != "voxelized" or raw["reference_sha256"] != vox["reference_sha256"]:
            raise ValueError("Unpaired projection modes")
        if not np.isclose(sum(raw[f"shape_l{i}_rmse"]**2 for i in range(4)), raw["shape_rmse"]**2):
            raise ValueError("Irrep squared errors do not partition full shape error")
    checks = dict(generated_samples=len(rows)//2, metric_rows=len(rows), generation_coverage=coverage,
                  references_and_masks="Exact match for every generation",
                  input_prediction_hashes="All verified", identity_exclusions="Zero overlaps in all four forbidden registries",
                  maximum_sequence_position=39, generated_out_of_range_positions=0,
                  decoder_oracle_conditions=len(oracle), decoder_oracle="100% type and occupied-offset recovery",
                  fixed_anchor_max=fixed_anchor_max, fixed_shape_max=max(r["fixed_shape_max"] for r in rows),
                  fixed_context_numerical_tolerance=1e-6,
                  fixed_dipole_task_max=max(r["fixed_dipole_task_max"] for r in rows), reserved_conditions_generated=0,
                  primary_validity=protocol["primary_validity"], source_cluster_resamples=5000)
    write_json(output / "checks.json", checks)
    render(protocol, root, output, rows, aggregate, comparisons, transitions, sensitivity, condition_summary)
    paths = [p for p in output.iterdir() if p.is_file() and p.name != "analysis_manifest.json"]
    write_json(output / "analysis_manifest.json", dict(code_sha256={str(p): sha256(p) for p in
               (Path(__file__), Path(__file__).with_name("in_range_paper.py"))},
               dataset_manifest_sha256=sha256(root / "manifest.json"), prediction_manifest_sha256=sha256(root / "prediction_manifest.json"),
               artifacts={str(p): sha256(p) for p in paths}))
    print(f"Wrote complete within-range analysis to {output}", flush=True)


def summarize_rows(protocol, rows):
    aggregate, comparisons, transitions, sensitivity, subgroups = [], [], [], [], []
    seed = protocol["bootstrap_seed"]
    for regime in protocol["regimes"]:
        for mode in ("raw", "voxelized"):
            group = [r for r in rows if r["regime"] == regime and r["mode"] == mode]
            clusters = [r["source_sha256"] for r in group]
            for metric in METRICS + EXTRA_METRICS:
                stat = summarize([r.get(metric) for r in group], clusters, seed=seed)
                extra = {}
                if metric in ("valid_like", "valid_like_relaxed", "any_severe", "disconnected", "energy_available", "projection_exact_reconstruction"):
                    valid = [r[metric] for r in group if r.get(metric) is not None]
                    successes = int(sum(valid))
                    lo, hi = wilson_interval(successes, len(valid))
                    extra = dict(successes=successes, iid_wilson_low=lo, iid_wilson_high=hi,
                                 wilson_interpretation="Descriptive IID assumption; draws share conditions/templates")
                aggregate.append(dict(regime=regime, mode=mode, metric=metric, **stat, **extra))
            for threshold in protocol["validity_sensitivity_limits"]:
                values = [int(passes_validity(r, overlap_limit=threshold)) for r in group]
                sensitivity.append(dict(regime=regime, mode=mode, effective_overlap_limit=threshold,
                                        passing=sum(values), **summarize(values, clusters, seed=seed)))
            if regime != "joint":
                joint = [r for r in rows if r["regime"] == "joint" and r["mode"] == mode]
                for metric in PRIMARY[regime]:
                    comp = paired_metric(joint, group, metric, seed)
                    comparisons.append(dict(regime=regime, mode=mode, metric=metric, **comp))
            for grouping in ("num_nodes", "num_designable"):
                for value in sorted({r[grouping] for r in group}):
                    subset = [r for r in group if r[grouping] == value]
                    for metric in ("anchor_mean", "valid_like", "valid_like_relaxed", "V_eff", "any_severe", "disconnected",
                                   "shape_rmse", "brick_type_accuracy", "decoded_footprint_accuracy", "dipole_angle_deg", "dipole_task_magnitude_rmse"):
                        subgroups.append(dict(regime=regime, mode=mode, grouping=grouping, value=value, metric=metric,
                                              **summarize([r[metric] for r in subset], [r["source_sha256"] for r in subset], seed=seed)))
        raw = [r for r in rows if r["regime"] == regime and r["mode"] == "raw"]
        vox = [r for r in rows if r["regime"] == regime and r["mode"] == "voxelized"]
        for metric in ("valid_like", "valid_like_relaxed"):
            pairs = Counter((r[metric], v[metric]) for r, v in zip(raw, vox))
            transitions.append(dict(regime=regime, criterion=metric, n=len(raw), invalid_to_valid=pairs[0, 1],
                                    invalid_to_invalid=pairs[0, 0], valid_to_invalid=pairs[1, 0], valid_to_valid=pairs[1, 1]))
    return aggregate, comparisons, transitions, sensitivity, subgroups


def summarize_conditions(rows, draws):
    groups = defaultdict(list)
    for r in rows:
        groups[r["regime"], r["mode"], r["conditional_example_id"]].append(r)
    result = []
    for (regime, mode, index), group in groups.items():
        if len(group) != draws or len({r["draw_id"] for r in group}) != draws:
            raise ValueError("Condition does not have the declared number of distinct draws")
        out = dict(regime=regime, mode=mode, conditional_example_id=index,
                   source_assembly_id=group[0]["source_assembly_id"], source_sha256=group[0]["source_sha256"],
                   num_nodes=group[0]["num_nodes"], num_designable=group[0]["num_designable"], draws=draws)
        for metric in ("anchor_mean", "shape_rmse", "dipole_angle_deg", "dipole_task_magnitude_rmse"):
            out[metric+"_mean"] = float(np.mean([r[metric] for r in group]))
        for metric in ("valid_like", "valid_like_relaxed"):
            successes = sum(r[metric] for r in group)
            out.update({metric+"_passes": successes, metric+"_all_draws": int(successes == draws),
                        metric+"_any_draw": int(successes > 0)})
        result.append(out)
    return result


def render(protocol, root, output, rows, aggregate, comparisons, transitions, sensitivity, conditions):
    """Write all text and figures from computed values; never hand-copy results."""
    from lego.analysis.in_range_paper import write_paper_artifacts
    write_paper_artifacts(protocol, root, output, rows, aggregate, comparisons, transitions, sensitivity, conditions)
