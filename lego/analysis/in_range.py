"""Frozen, resumable within-training-range evaluation.

python -m lego.analysis.in_range prepare
python -m lego.analysis.in_range sample --devices cuda:0 cuda:1 cuda:2
python -m lego.analysis.in_range analyze

Previous experiments and their manifests are preserved. Reporting code lives in
in_range_report.py so inference provenance can be frozen before analysis.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from queue import Queue, Empty
import shutil
import subprocess
import sys

import numpy as np

from geqdiff.scripts.build_diffusion_dataset import (
    _build_frame_record, _build_examples_for_frame, LIGAND_UNKNOWN_TYPE_NAME,
)
from geqdiff.utils.feature_utils import build_type_vocab
from lego.lattice import LegoProceduralEngine
from lego.score_utils import evaluate_structure_scores
from lego.utils import load_samples, save_samples
from lego.analysis.audit import read_dataset, condition_digest, source_digest, sha256
from lego.analysis.run import write_csv, write_json
from lego.analysis.strict_test import (
    _pack, example_identity, identity_registry, select_round_robin, validate_manifest,
)


FIELDS = {"joint": {"pos", "shape_features", "dipole_direction"},
          "pos": {"pos"}, "shape": {"shape_features"}, "dipole": {"dipole_direction"}}
SKIPS = {"joint": [], "pos": ["shape", "dipole"],
         "shape": ["pos", "dipole"], "dipole": ["pos", "shape"]}


def interleave_mask_sizes(examples, rng):
    """Balance available sizes without replicating identities or inspecting errors."""
    groups = {}
    for example in examples:
        groups.setdefault(int(example["ligand_size"]), []).append(example)
    for values in groups.values():
        rng.shuffle(values)
    sizes = sorted(groups)
    rng.shuffle(sizes)
    queues = {size: deque(groups[size]) for size in sizes}
    ordered = []
    while any(queues.values()):
        for size in sizes:
            if queues[size]:
                ordered.append(queues[size].popleft())
    return ordered


def prepare(protocol, protocol_path, root):
    if (root / "manifest.json").exists():
        validate_manifest(root)
        print("Frozen within-range inputs verified; retaining datasets", flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    training_path = Path(protocol["legacy_root"]) / "dataset/train_2000_mixed.npz"
    training = read_dataset(training_path)
    registry = identity_registry(protocol, training)
    previous_root = Path(protocol["previous_test_root"])
    validate_manifest(previous_root)
    reserved = read_dataset(previous_root / "reserved_masks.npz")
    registry["reserved_conditions"] = {condition_digest(reserved, i) for i in range(len(reserved["num_nodes"]))}
    for cohort in ("unseen_masks", "length_extrapolation"):
        data = read_dataset(previous_root / f"{cohort}.npz")
        registry["previous_conditions"].update(condition_digest(data, i) for i in range(len(data["num_nodes"])))
    blocked = set().union(*(registry[key] for key in (
        "train_conditions", "validation_conditions", "previous_conditions", "reserved_conditions")))
    rng = np.random.default_rng(protocol["source_seed"])
    lo, hi = protocol["familiar_lengths"]
    sources = [LegoProceduralEngine(min_nodes=n, max_nodes=n, scaffold_family="mixed").build_sample(rng=rng)
               for n in range(lo, hi + 1)]
    vocab = list(build_type_vocab(sources))
    if LIGAND_UNKNOWN_TYPE_NAME not in vocab:
        vocab.append(LIGAND_UNKNOWN_TYPE_NAME)
    frames = [_build_frame_record(s, i, vocab, rng) for i, s in enumerate(sources)]
    if not all(evaluate_structure_scores(s)["metrics"]["is_valid_like"] for s in sources):
        raise ValueError("Invalid reference assembly")
    rng = np.random.default_rng(protocol["mask_seed"])
    pools, coverage = {}, []
    for frame in frames:
        candidates = _build_examples_for_frame(frame, "connected", protocol["candidate_masks_per_source"], rng,
                                               None, *protocol["designable_range"], None)
        source = example_identity(candidates[0])[0]
        if source not in registry["train_sources"]:
            raise ValueError("Target assembly is outside the training source library")
        unique = {}
        for ex in candidates:
            h = hashlib.sha256(source.encode())
            h.update(np.asarray(ex["ligand_mask"], dtype=bool).tobytes())
            digest = h.hexdigest()
            if digest not in blocked:
                unique.setdefault(digest, ex)
        ordered = interleave_mask_sizes(list(unique.values()), rng)
        # At most 200 selected in total. Trim unneeded candidates to limit RAM.
        pools[int(frame["source_frame_id"])] = ordered[:protocol["test_conditions"]]
        coverage.append(dict(num_nodes=int(frame["num_nodes"]), source_sha256=source,
                             eligible_candidate_conditions=len(unique),
                             eligible_mask_sizes=dict(Counter(int(x["ligand_size"]) for x in unique.values()))))
        print(f"Prepared N={frame['num_nodes']}: {len(unique)} unseen candidate masks", flush=True)
    selected = select_round_robin(pools, protocol["test_conditions"])
    _pack(selected, vocab, root / "conditions.npz")
    data = read_dataset(root / "conditions.npz")
    identities = []
    for i, ex in enumerate(selected):
        source, condition = example_identity(ex)
        if condition != condition_digest(data, i) or condition in blocked:
            raise ValueError("Packing changed identity, or forbidden condition selected")
        n, m = int(data["num_nodes"][i]), int(data["ligand_size"][i])
        valid_positions = np.asarray(data["sequence_position"][i, :n]).reshape(-1)
        if not (lo <= n <= hi and protocol["designable_range"][0] <= m <= protocol["designable_range"][1]
                and valid_positions.min() >= 0 and valid_positions.max() <= 39):
            raise ValueError("Condition outside observed training ranges")
        identities.append(dict(cohort="in_range", conditional_example_id=i,
                               source_assembly_id=int(ex["source_frame_id"]), source_sha256=source,
                               condition_sha256=condition, num_nodes=n, num_designable=m,
                               sequence_position_max=int(valid_positions.max()), training_source_seen=1,
                               train_condition_seen=0, validation_condition_seen=0,
                               previously_evaluated=0, reserved_condition_seen=0))
    if len({r["condition_sha256"] for r in identities}) != len(identities):
        raise ValueError("Duplicate selected conditions")
    for key in ("sequence_position", "branch_kind"):
        observed = np.unique(training[key][training["node_mask"].astype(bool)])
        selected_values = np.unique(data[key][data["node_mask"].astype(bool)])
        if not np.isin(selected_values, observed).all():
            raise ValueError(f"Untrained {key} values")
    shutil.copyfile(previous_root / "decoder.npz", root / "decoder.npz")
    write_csv(root / "conditions.csv", identities)
    write_json(root / "identity_registry.json", {key: sorted(value) for key, value in registry.items()})
    audit = dict(conditions=len(identities), source_templates=len({r["source_sha256"] for r in identities}),
                 node_counts=dict(Counter(r["num_nodes"] for r in identities)),
                 mask_sizes=dict(Counter(r["num_designable"] for r in identities)),
                 source_candidate_coverage=coverage,
                 excluded_registry_counts={key: len(value) for key, value in registry.items()},
                 overlap_counts={key: sum(r[key] for r in identities) for key in (
                     "train_condition_seen", "validation_condition_seen", "previously_evaluated", "reserved_condition_seen")},
                 maximum_sequence_position=max(r["sequence_position_max"] for r in identities),
                 sampling_generations=len(identities)*protocol["draws_per_condition"]*len(protocol["regimes"]),
                 selection="Balanced available source templates and mask sizes; all choices frozen before inference. Candidate search is finite, not an exhaustive enumeration.")
    write_json(root / "dataset_audit.json", audit)
    paths = [protocol_path, training_path, Path(protocol["checkpoint"]),
             Path(protocol["checkpoint"]).parent / "config.yaml",
             Path(protocol["checkpoint"]).parent / "train_idcs.txt",
             Path(protocol["checkpoint"]).parent / "val_idcs.txt",
             previous_root / "manifest.json", previous_root / "reserved_masks.npz",
             Path(protocol["prior_report"]) / "prediction_audit.json",
             Path(protocol["prior_report"]) / "per_sample.csv"]
    paths += [Path(p) for p in ("lego/analysis/in_range.py", "lego/analysis/strict_test.py", "lego/analysis/audit.py",
              "geqdiff/scripts/sample_lego.py", "geqdiff/scripts/build_diffusion_dataset.py", "lego/lattice.py",
              "lego/analysis/metrics.py", "lego/analysis/statistics.py", "lego/analysis/validity_sensitivity.py")]
    paths += [root / p for p in ("conditions.npz", "decoder.npz", "conditions.csv", "dataset_audit.json", "identity_registry.json")]
    write_json(root / "manifest.json", dict(protocol=protocol, sha256={str(p): sha256(p) for p in paths},
               packages={p: importlib.metadata.version(p) for p in ("torch", "e3nn", "numpy")}))
    print(json.dumps({k: v for k, v in audit.items() if k != "source_candidate_coverage"}, indent=2), flush=True)


def jobs(protocol):
    total = protocol["test_conditions"] * protocol["draws_per_condition"]
    return [(regime, start, min(start + protocol["shard_generations"], total))
            for start in range(0, total, protocol["shard_generations"])
            for regime in protocol["regimes"]]


def validate_part(samples, protocol, root, regime, start, stop):
    if len(samples) != stop - start:
        raise ValueError("Incomplete prediction shard")
    for j, s in enumerate(samples, start):
        expected = j // protocol["draws_per_condition"]
        if int(s["conditioning_example_index"]) != expected or int(s["sampling_seed"]) != protocol["sampling_seed"] + j:
            raise ValueError("Condition/draw/seed mismatch")
        for key, path in (("sampling_model_path", Path(protocol["checkpoint"])),
                          ("sampling_input_path", root / "conditions.npz"),
                          ("sampling_decode_input_path", root / "decoder.npz")):
            if str(s[key]) != str(path.resolve()):
                raise ValueError(f"Unexpected {key}")
        if set(s["sampling_active_diffused_fields"].tolist()) != FIELDS[regime]:
            raise ValueError("Wrong active sampling fields")


def sample(protocol, root, devices):
    validate_manifest(root)
    queue = Queue()
    for job in jobs(protocol):
        queue.put(job)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    (root / "predictions").mkdir(exist_ok=True)

    def worker(device):
        while True:
            try:
                regime, start, stop = queue.get_nowait()
            except Empty:
                return
            destination = root / "predictions" / f"{regime}_{start:04d}.npz"
            if destination.exists():
                validate_part(load_samples(destination), protocol, root, regime, start, stop)
                print(f"Verified completed {destination.name}", flush=True)
                continue
            indices = np.arange(start, stop) // protocol["draws_per_condition"]
            temporary = destination.with_name(destination.stem + ".partial.npz")
            command = [sys.executable, "-u", "geqdiff/scripts/sample_lego.py", "--model", protocol["checkpoint"],
                       "--input", str(root / "conditions.npz"), "--shape-decode-input", str(root / "decoder.npz"),
                       "--output", str(temporary), "--indices", *map(str, indices), "--device", device,
                       "--seed", str(protocol["sampling_seed"] + start), "--steps", str(protocol["steps"]),
                       "--sampler", protocol["sampler"], "--late-refine-from-step", str(protocol["late_refine_from_step"]),
                       "--late-refine-factor", str(protocol["late_refine_factor"]),
                       "--no-clash-guidance", "--no-clash-guidance-auto-scale", "--no-save-metrics"]
            if SKIPS[regime]:
                command += ["--skip-diffusion-fields", *SKIPS[regime]]
            write_json(destination.with_suffix(".command.json"), dict(command=command, device=device,
                       global_draw_start=start, global_draw_stop=stop))
            print(f"Sampling {regime} draws {start}:{stop} on {device}", flush=True)
            with destination.with_suffix(".log").open("w") as stream:
                subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            validate_part(load_samples(temporary), protocol, root, regime, start, stop)
            temporary.replace(destination)
            print(f"Completed {destination.name}", flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, device) for device in devices]
        for future in futures:
            future.result()
    artifacts = []
    for regime in protocol["regimes"]:
        combined = []
        for field, start, stop in jobs(protocol):
            if field != regime:
                continue
            path = root / "predictions" / f"{regime}_{start:04d}.npz"
            part = load_samples(path)
            validate_part(part, protocol, root, regime, start, stop)
            combined.extend(part)
            artifacts.append(dict(path=str(path), sha256=sha256(path), regime=regime, generations=len(part)))
        save_samples(root / f"{regime}.npz", combined)
        artifacts.append(dict(path=str(root / f"{regime}.npz"), sha256=sha256(root / f"{regime}.npz"),
                              regime=regime, generations=len(combined)))
    write_json(root / "prediction_manifest.json", dict(dataset_manifest_sha256=sha256(root / "manifest.json"), artifacts=artifacts))
    print("All four regimes complete, validated and merged", flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("prepare", "sample", "analyze"))
    parser.add_argument("--protocol", type=Path, default=Path("analyses/lego/in_range/protocol.json"))
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--output", type=Path, default=Path("analyses/lego/in_range"))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    root = Path(protocol["root"])
    if args.action == "prepare":
        prepare(protocol, args.protocol, root)
    elif args.action == "sample":
        sample(protocol, root, args.devices)
    else:
        from lego.analysis.in_range_report import analyze
        analyze(protocol, root, args.output)


if __name__ == "__main__":
    main()
