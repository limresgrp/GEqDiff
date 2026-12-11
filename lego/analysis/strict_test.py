"""Prepare disjoint test conditions, sample a frozen checkpoint, and report results.

python -m lego.analysis.strict_test prepare
python -m lego.analysis.strict_test sample --devices cuda:0 cuda:1 cuda:2 cuda:3
python -m lego.analysis.strict_test analyze
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from geqdiff.scripts.build_diffusion_dataset import (
    _build_frame_record, _build_examples_for_frame, _normalize_scalar_fields,
    _pack_examples, LIGAND_UNKNOWN_TYPE_NAME,
)
from geqdiff.utils.feature_utils import build_type_vocab
from lego.lattice import LegoProceduralEngine
from lego.utils import load_samples, save_samples
from lego.analysis.audit import read_dataset, source_digest, condition_digest, sha256
from lego.analysis.metrics import primitive_rows, reference_digest
from lego.analysis.run import METRICS, write_csv, write_json
from lego.analysis.statistics import summarize, paired_comparison
from lego.score_utils import evaluate_structure_scores


def example_identity(example):
    keys = ["pos", "types", "rotations", "shape_features_raw", "brick_dipoles_raw", "ligand_mask", "num_nodes"]
    dense = {key: np.asarray(example[key])[None] for key in keys}
    return source_digest(dense, 0), condition_digest(dense, 0)


def select_round_robin(pools, count):
    """Select identities without scores, allocating one per nonempty source per round."""
    selected = []
    keys = sorted(pools)
    offsets = {key: 0 for key in keys}
    while len(selected) < count:
        progress = False
        for key in keys:
            if offsets[key] < len(pools[key]):
                selected.append(pools[key][offsets[key]])
                offsets[key] += 1
                progress = True
                if len(selected) == count:
                    break
        if not progress:
            raise ValueError(f"Only {len(selected)} unseen masks available, need {count}")
    return selected


def identity_registry(protocol, data):
    run = Path(protocol["checkpoint"]).parent
    train = np.loadtxt(run / "train_idcs.txt", dtype=int, ndmin=1)
    val = np.loadtxt(run / "val_idcs.txt", dtype=int, ndmin=1)
    registry = {
        "train_conditions": {condition_digest(data, int(i)) for i in train},
        "validation_conditions": {condition_digest(data, int(i)) for i in val},
        "train_sources": {source_digest(data, int(i)) for i in train},
        "validation_sources": {source_digest(data, int(i)) for i in val},
        "previous_conditions": set(),
    }
    report = Path(protocol["prior_report"])
    import csv
    audits = {a["cohort"]: a for a in json.loads((report / "prediction_audit.json").read_text())}
    cached = {}
    for row in csv.DictReader((report / "per_sample.csv").open()):
        if row["mode"] != "raw":
            continue
        dataset_path = audits[row["cohort"]]["reference_dataset"]
        if dataset_path not in cached:
            cached[dataset_path] = read_dataset(dataset_path)
        registry["previous_conditions"].add(condition_digest(cached[dataset_path], int(row["conditional_example_id"])))
    return registry


def _pack(examples, vocab, path):
    for i, example in enumerate(examples):
        example["split_id"] = np.int64(i)
    # Transported shape inputs use raw features and vectors use unit direction.
    # These unused legacy scalar channels are preserved without fitting test statistics.
    stats = _normalize_scalar_fields(examples, normalize_scalars=False, normalize_dipole_strength=False)
    _pack_examples(examples, vocab, path, "connected", stats)


def validate_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for path, expected in manifest["sha256"].items():
        if sha256(path) != expected:
            raise ValueError(f"Frozen test artifact changed: {path}")
    return manifest


def prepare(protocol, protocol_path, root):
    if (root / "manifest.json").exists():
        validate_manifest(root)
        print("Existing frozen test manifest verified; retaining datasets", flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    legacy = Path(protocol["legacy_root"])
    training_path = legacy / "dataset/train_2000_mixed.npz"
    training = read_dataset(training_path)
    registry = identity_registry(protocol, training)
    blocked = registry["train_conditions"] | registry["validation_conditions"] | registry["previous_conditions"]
    rng = np.random.default_rng(protocol["source_seed"])
    sources = [LegoProceduralEngine(min_nodes=n, max_nodes=n, scaffold_family="mixed").build_sample(rng=rng)
               for n in range(protocol["familiar_lengths"][0], protocol["familiar_lengths"][1] + 1)]
    lengths = protocol["extrapolation_lengths"]
    novel_sources = [LegoProceduralEngine(min_nodes=n, max_nodes=n, scaffold_family="mixed").build_sample(rng=rng) for n in lengths]
    vocab = list(build_type_vocab(sources + novel_sources))
    if LIGAND_UNKNOWN_TYPE_NAME not in vocab:
        vocab.append(LIGAND_UNKNOWN_TYPE_NAME)
    frames = [_build_frame_record(s, i, vocab, rng) for i, s in enumerate(sources)]
    novel_frames = [_build_frame_record(s, i, vocab, rng) for i, s in enumerate(novel_sources)]
    for sample in sources + novel_sources:
        if not evaluate_structure_scores(sample)["metrics"]["is_valid_like"]:
            raise ValueError("Generated source is intrinsically invalid; stop rather than select on model outcomes")
    mask_rng = np.random.default_rng(protocol["mask_seed"])
    pools = {}
    for frame in frames:
        candidates = _build_examples_for_frame(frame, "connected", protocol["candidate_masks_per_source"], mask_rng,
                                               None, *protocol["designable_range"], None)
        unseen = {}
        for ex in candidates:
            source, condition = example_identity(ex)
            if source not in registry["train_sources"]:
                raise ValueError("Familiar-source generator no longer reproduces training targets")
            if condition not in blocked:
                unseen.setdefault(condition, ex)
        values = list(unseen.values())
        mask_rng.shuffle(values)
        pools[int(frame["source_frame_id"])] = values
    count = protocol["mask_test_conditions"]
    selected = select_round_robin(pools, count + protocol["reserved_mask_conditions"])
    test, reserved = selected[:count], selected[count:]
    extrapolation = []
    for frame in novel_frames:
        for size in protocol["extrapolation_mask_sizes"]:
            ex = _build_examples_for_frame(frame, "connected", 1, mask_rng, size, 2, 8, None)[0]
            source, condition = example_identity(ex)
            if source in registry["train_sources"] | registry["validation_sources"] or condition in blocked:
                raise ValueError("Length extrapolation target overlaps original train/validation/evaluation")
            extrapolation.append(ex)
    cohorts = {"unseen_masks": test, "reserved_masks": reserved, "length_extrapolation": extrapolation}
    all_identities = [example_identity(ex)[1] for examples in cohorts.values() for ex in examples]
    if len(all_identities) != len(set(all_identities)):
        raise ValueError("Duplicate condition within or between new cohorts")
    metadata = []
    for name, examples in cohorts.items():
        _pack(examples, vocab, root / f"{name}.npz")
        for index, ex in enumerate(examples):
            source, condition = example_identity(ex)
            metadata.append(dict(cohort=name, conditional_example_id=index,
                                 source_assembly_id=int(ex["source_frame_id"]), source_sha256=source,
                                 condition_sha256=condition, num_nodes=int(ex["num_nodes"]),
                                 num_designable=int(ex["ligand_size"]), training_source_seen=int(source in registry["train_sources"]),
                                 train_condition_seen=int(condition in registry["train_conditions"]),
                                 validation_condition_seen=int(condition in registry["validation_conditions"]),
                                 previously_evaluated=int(condition in registry["previous_conditions"])))
    write_csv(root / "conditions.csv", metadata)
    save_samples(root / "familiar_sources.npz", sources)
    save_samples(root / "extrapolation_sources.npz", novel_sources)
    train_idx = np.loadtxt(Path(protocol["checkpoint"]).parent / "train_idcs.txt", dtype=int, ndmin=1)
    features, types, rotations = [], [], []
    for i in train_idx:
        n = int(training["num_nodes"][i])
        mask = training["ligand_mask"][i, :n].astype(bool)
        features.append(training["shape_features_raw"][i, :n][mask])
        types.append(training["types"][i, :n][mask])
        rotations.append(training["rotations"][i, :n][mask])
    feat, typ, rot = np.concatenate(features), np.concatenate(types), np.concatenate(rotations)
    keep = np.random.default_rng(protocol["decoder_seed"]).choice(len(feat), size=2048, replace=False)
    np.savez_compressed(root / "decoder.npz", num_nodes=np.array([2048]), shape_features_raw=feat[keep][None],
                        types=typ[keep][None], rotations=rot[keep][None], ligand_mask=np.ones((1, 2048), dtype=bool))
    summary = {name: {"conditions": len(examples), "sources": len({int(x["source_frame_id"]) for x in examples}),
                       "nodes": dict(Counter(int(x["num_nodes"]) for x in examples)),
                       "mask_sizes": dict(Counter(int(x["ligand_size"]) for x in examples))}
               for name, examples in cohorts.items()}
    summary["overlap_counts"] = {key: sum(r[key] for r in metadata) for key in ("train_condition_seen", "validation_condition_seen", "previously_evaluated")}
    summary["selection"] = "Identity exclusion before inference; no model errors used. Reserved masks not sampled."
    write_json(root / "dataset_audit.json", summary)
    paths = [protocol_path, training_path, Path(protocol["checkpoint"]), Path(protocol["checkpoint"]).parent / "trainer.pth",
             Path(protocol["checkpoint"]).parent / "train_idcs.txt", Path(protocol["checkpoint"]).parent / "val_idcs.txt",
             Path("geqdiff/scripts/sample_lego.py"), Path("lego/analysis/strict_test.py"), Path("lego/analysis/metrics.py"),
             Path("geqdiff/scripts/build_diffusion_dataset.py"), Path("lego/lattice.py")]
    paths += list(root.glob("*.npz")) + [root / "conditions.csv", root / "dataset_audit.json"]
    write_json(root / "manifest.json", {"protocol": protocol, "sha256": {str(p): sha256(p) for p in paths},
                                       "packages": {p: importlib.metadata.version(p) for p in ("torch", "e3nn", "numpy")}})
    print(json.dumps(summary, indent=2), flush=True)


def sample(protocol, root, devices):
    validate_manifest(root)
    jobs = [(cohort, regime) for cohort in ("unseen_masks", "length_extrapolation") for regime in protocol["regimes"]]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def worker(device, assigned):
        for cohort, regime in assigned:
            destination = root / f"{cohort}_{regime}.npz"
            if destination.exists():
                print(f"Retaining completed {destination}", flush=True)
                continue
            data = read_dataset(root / f"{cohort}.npz")
            indices = np.repeat(np.arange(len(data["num_nodes"])), protocol["draws_per_condition"])
            command = [sys.executable, "-u", "geqdiff/scripts/sample_lego.py", "--model", protocol["checkpoint"],
                       "--input", str(root / f"{cohort}.npz"), "--shape-decode-input", str(root / "decoder.npz"),
                       "--output", str(destination), "--indices", *map(str, indices), "--device", device,
                       "--seed", str(protocol["sampling_seed"]), "--steps", str(protocol["steps"]),
                       "--sampler", protocol["sampler"], "--late-refine-from-step", str(protocol["late_refine_from_step"]),
                       "--late-refine-factor", str(protocol["late_refine_factor"]), "--no-clash-guidance", "--no-clash-guidance-auto-scale", "--no-save-metrics"]
            if regime == "pos":
                command += ["--skip-diffusion-fields", "shape", "dipole"]
            print(f"Sampling {cohort}/{regime} on {device}: {len(indices)} draws", flush=True)
            with (root / f"{cohort}_{regime}.log").open("w") as stream:
                subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            print(f"Completed {cohort}/{regime}", flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        tasks = [pool.submit(worker, device, jobs[i::len(devices)]) for i, device in enumerate(devices)]
        for task in tasks:
            task.result()


def analyze(protocol, root, output):
    validate_manifest(root)
    import csv
    from geqdiff.scripts.sample_lego import _decode_with_input_knn
    from lego.analysis.metrics import field_metrics
    output.mkdir(parents=True, exist_ok=True)
    identities = {(r["cohort"], int(r["conditional_example_id"])): r for r in csv.DictReader((root / "conditions.csv").open())}
    datasets = {c: read_dataset(root / f"{c}.npz") for c in ("unseen_masks", "length_extrapolation")}
    rows, artifacts, oracle = [], [], []
    library = read_dataset(root / "decoder.npz")
    decoder = {"features": library["shape_features_raw"][0], "types": library["types"][0], "rotations": library["rotations"][0]}
    for cohort, data in datasets.items():
        for regime in protocol["regimes"]:
            path = root / f"{cohort}_{regime}.npz"
            samples = load_samples(path)
            counts = Counter(int(s["conditioning_example_index"]) for s in samples)
            if set(counts) != set(range(len(data["num_nodes"]))) or set(counts.values()) != {protocol["draws_per_condition"]}:
                raise ValueError("Incomplete condition/draw coverage")
            artifacts.append({"path": str(path), "sha256": sha256(path), "generations": len(samples)})
            for generated_id, s in enumerate(samples):
                idx = int(s["conditioning_example_index"])
                identity = identities[cohort, idx]
                if any(int(identity[k]) for k in ("train_condition_seen", "validation_condition_seen", "previously_evaluated")):
                    raise ValueError("Evaluated condition is not disjoint")
                if str(s["sampling_model_path"]) != protocol["checkpoint"]:
                    raise ValueError("Unexpected checkpoint")
                if regime == "joint" and generated_id % protocol["draws_per_condition"] == 0:
                    decoded = _decode_with_input_knn(s["original_brick_features"], decoder)
                    ideal = dict(s, brick_features=s["original_brick_features"], brick_dipoles=s["original_brick_dipoles"],
                                 brick_types=decoded["brick_types"], brick_rotations=decoded["rotations"])
                    fm = field_metrics(ideal)
                    oracle.append(dict(cohort=cohort, conditional_example_id=idx, brick_type_accuracy=fm["brick_type_accuracy"],
                                       decoded_footprint_accuracy=fm["decoded_footprint_accuracy"]))
                for metrics in primitive_rows(s):
                    mask = np.asarray(s["sampled_brick_mask"], dtype=bool)
                    task = data["dipole_direction"][idx, :int(data["num_nodes"][idx])][mask]
                    pred = np.asarray(s["brick_dipoles"])[mask]
                    metrics.update(dipole_task_magnitude_rmse=float(np.sqrt(np.mean((np.linalg.norm(pred, axis=-1)-np.linalg.norm(task, axis=-1))**2))),
                                   dipole_task_vector_rmse=float(np.sqrt(np.mean(np.sum((pred-task)**2, axis=-1)))))
                    metrics.update(cohort=cohort, regime=regime, split="test", conditional_example_id=idx,
                                   source_assembly_id=int(identity["source_assembly_id"]), source_sha256=identity["source_sha256"],
                                   generated_sample_id=generated_id, reference_sha256=reference_digest(s),
                                   training_source_seen=int(identity["training_source_seen"]))
                    rows.append(metrics)
                if (generated_id + 1) % 50 == 0:
                    print(f"Analyzed {cohort}/{regime}: {generated_id + 1}/{len(samples)}", flush=True)
    aggregate, comparisons, transitions = [], [], []
    for cohort in datasets:
        for regime in protocol["regimes"]:
            for mode in ("raw", "voxelized"):
                group = [r for r in rows if r["cohort"] == cohort and r["regime"] == regime and r["mode"] == mode]
                for metric in METRICS:
                    summary = summarize([r.get(metric) for r in group], [r["source_sha256"] for r in group], seed=protocol["source_seed"])
                    aggregate.append(dict(cohort=cohort, regime=regime, mode=mode, metric=metric, **summary))
                joint = [r for r in rows if r["cohort"] == cohort and r["regime"] == "joint" and r["mode"] == mode]
                if regime == "pos":
                    for metric in ("anchor_mean", "anchor_rms", "anchor_max", "valid_like", "V_eff", "any_severe", "disconnected"):
                        comp = paired_comparison(joint, group, metric, seed=protocol["source_seed"])
                        comparisons.append(dict(cohort=cohort, mode=mode, metric=metric, **comp))
            raw = [r for r in rows if r["cohort"] == cohort and r["regime"] == regime and r["mode"] == "raw"]
            vox = [r for r in rows if r["cohort"] == cohort and r["regime"] == regime and r["mode"] == "voxelized"]
            pairs = Counter((r["valid_like"], v["valid_like"]) for r, v in zip(raw, vox))
            transitions.append(dict(cohort=cohort, regime=regime, n=len(raw), invalid_to_valid=pairs[0, 1], invalid_to_invalid=pairs[0, 0],
                                    valid_to_invalid=pairs[1, 0], valid_to_valid=pairs[1, 1]))
    write_csv(output / "per_sample.csv", rows)
    write_csv(output / "aggregate.csv", aggregate)
    write_csv(output / "coordinate_sampling_comparison.csv", comparisons)
    write_csv(output / "projection_transitions.csv", transitions)
    write_csv(output / "decoder_oracle.csv", oracle)
    write_json(output / "prediction_manifest.json", {"artifacts": artifacts, "dataset_manifest_sha256": sha256(root / "manifest.json")})
    write_json(output / "dataset_audit.json", json.loads((root / "dataset_audit.json").read_text()))
    render(output, rows, aggregate, comparisons, transitions)


def render(output, rows, aggregate, comparisons, transitions):
    index = {(r["cohort"], r["regime"], r["mode"], r["metric"]): r for r in aggregate}
    lines = ["# Strict held-out-condition and length-extrapolation tests", "",
             "Frozen checkpoint; no fine-tuning or test-driven model selection. Exact training, validation and previous-evaluation condition overlaps are zero. Reserved masks were not sampled.", "",
             "| Cohort | Regime | Draws | Source templates | Anchor mean | Raw valid % | Projected valid % | Shape RMSE | Type % | Dipole angle ° |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cohort in ("unseen_masks", "length_extrapolation"):
        for regime in ("joint", "pos"):
            def val(metric, mode="raw"):
                return index[cohort, regime, mode, metric]["mean"]
            base = index[cohort, regime, "raw", "anchor_mean"]
            lines.append(f"| {cohort} | {regime} | {base['n']} | {base['n_sources']} | {val('anchor_mean'):.4f} | {100*val('valid_like'):.1f} | {100*val('valid_like','voxelized'):.1f} | " +
                         (f"{val('shape_rmse'):.4f} | {100*val('brick_type_accuracy'):.1f} | {val('dipole_angle_deg'):.3f} |" if regime == "joint" else "— | — | — |"))
    lines += ["", "Unseen masks test new conditional tasks on familiar 8–40-node assemblies, selected among remaining eligible cases. Length extrapolation uses eight new 41–48-node target assemblies in the same grammar; it does not test new motif compositions. Each condition has two noise draws. Source-template bootstrap intervals retain all masks and draws of a template together.", "",
              "| Cohort | Metric | Joint minus coordinate control | 95% source-template bootstrap CI |", "|---|---|---:|---:|"]
    for c in comparisons:
        if c["mode"] == "raw":
            lines.append(f"| {c['cohort']} | {c['metric']} | {c['absolute_difference']:.5f} | [{c['ci_low']:.5f}, {c['ci_high']:.5f}] |")
    lines += ["", "The coordinate-only regime keeps shape and vector directions fixed during sampling. It is not a separately trained coordinate model. Dipole magnitude error against raw vectors remains affected by the normalized training target; task-target errors are exported separately. Do not adapt to these evaluated tests and continue calling them untouched final tests."]
    (output / "REPORT.md").write_text("\n".join(lines)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, metric, title in zip(axes, ("anchor_mean", "dipole_angle_deg"), ("Mean anchor error (lattice units)", "Mean dipole angle (degrees)")):
        for cohort, color in (("unseen_masks", "#0072B2"), ("length_extrapolation", "#D55E00")):
            group = [r for r in rows if r["cohort"] == cohort and r["regime"] == "joint" and r["mode"] == "raw"]
            sizes = sorted({r["num_nodes"] for r in group})
            values = [np.mean([r[metric] for r in group if r["num_nodes"] == n]) for n in sizes]
            ax.plot(sizes, values, "o-", label=cohort.replace("_", " "), color=color)
        ax.set(xlabel="Assembly nodes", ylabel=title)
        ax.axvline(40.5, ls="--", color="gray", lw=1)
        ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(output / f"errors_by_length.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("prepare", "sample", "analyze"))
    parser.add_argument("--protocol", type=Path, default=Path("analyses/lego/strict_test/protocol.json"))
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--output", type=Path, default=Path("analyses/lego/strict_test"))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    root = Path(protocol["root"])
    if args.action == "prepare":
        prepare(protocol, args.protocol, root)
    elif args.action == "sample":
        sample(protocol, root, args.devices)
    else:
        analyze(protocol, root, args.output)


if __name__ == "__main__":
    main()
