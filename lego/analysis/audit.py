"""Dataset, checkpoint, and prediction provenance; never infer split from a filename."""
from __future__ import annotations

import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import yaml


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_dataset(path):
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def source_digest(data, index):
    """Exact ordered target identity up to translation, without the conditional mask."""
    n = int(data["num_nodes"][index])
    h = hashlib.sha256()
    pos = np.asarray(data["pos"][index, :n], dtype=np.float32)
    h.update((pos - pos[:1]).tobytes())
    for field in ("types", "rotations", "shape_features_raw", "brick_dipoles_raw"):
        a = data[field][index, :n]
        if a.dtype.kind in "OUS":
            h.update("\0".join(a.astype(str).ravel()).encode())
        else:
            h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()


def condition_digest(data, index):
    """Target-assembly identity plus the exact designable-node mask."""
    n = int(data["num_nodes"][index])
    h = hashlib.sha256(source_digest(data, index).encode())
    h.update(np.asarray(data["ligand_mask"][index, :n], dtype=bool).tobytes())
    return h.hexdigest()


def target_membership_split(training_seen, validation_seen):
    """Prioritize training membership when validation contains duplicate targets."""
    return "train" if training_seen else "validation" if validation_seen else "test"


def audit_runs(root):
    import torch
    results = []
    for config_path in sorted((Path(root) / "results").glob("*/config.yaml")):
        run = config_path.parent
        config = yaml.safe_load(config_path.read_text())
        dataset_path = Path(config["train_dataset_list"][0]["dataset_input"])
        data = read_dataset(dataset_path)
        train = np.loadtxt(run / "train_idcs.txt", dtype=int, ndmin=1)
        val = np.loadtxt(run / "val_idcs.txt", dtype=int, ndmin=1)
        src = data["source_frame_id"]
        stack = config["model"]["stack"]
        interaction = next(x for x in stack if x.get("_target_", "").endswith("InteractionModule"))
        state = torch.load(run / "trainer.pth", map_location="cpu", weights_only=False)
        valid = data["node_mask"].astype(bool)
        task_norm = np.linalg.norm(data["dipole_direction"][valid], axis=-1)
        raw_norm = np.linalg.norm(data["brick_dipoles_raw"][valid], axis=-1)
        source_hashes = [source_digest(data, i) for i in range(len(src))]
        condition_hashes = [condition_digest(data, i) for i in range(len(src))]
        train_conditions = {condition_hashes[i] for i in train}
        results.append({
            "run": run.name, "path": str(run), "dataset": str(dataset_path),
            "dataset_sha256": sha256(dataset_path), "config_sha256": sha256(config_path),
            "best_model_sha256": sha256(run / "best_model.pth"),
            "num_sources": int(len(np.unique(src))), "num_conditions": len(src),
            "num_distinct_source_targets": len(set(source_hashes)),
            "num_distinct_training_condition_targets": len(train_conditions),
            "num_validation_conditions_with_training_target_and_mask": sum(condition_hashes[i] in train_conditions for i in val),
            "conditions_per_source": dict(Counter(Counter(src.tolist()).values())),
            "num_train_conditions": len(train), "num_validation_conditions": len(val),
            "num_train_sources": len(set(src[train])), "num_validation_sources": len(set(src[val])),
            "train_validation_shared_sources": len(set(src[train]) & set(src[val])),
            "selection_metric": config.get("metrics_key"), "selection_criterion": config.get("metric_criteria"),
            "best_epoch": int(state["best_epoch"]), "best_validation_loss": float(state["best_metrics"]),
            "last_epoch_completed": int(state["iepoch"]) + 1, "max_epochs": config.get("max_epochs"),
            "batch_size": config.get("batch_size"), "learning_rate": config.get("learning_rate"),
            "interaction_layers": interaction["num_layers"], "latent_dim": interaction["latent_dim"],
            "training_fields": [x["field"] for x in stack[0]["corrupt_fields"]],
            "validation_prediction_kind": "velocity targets at corrupted states, not integrated generations",
            "node_range": [int(data["num_nodes"].min()), int(data["num_nodes"].max())],
            "ligand_range": [int(data["ligand_size"].min()), int(data["ligand_size"].max())],
            "task_dipole_norm_range": [float(task_norm.min()), float(task_norm.max())],
            "raw_dipole_norm_range": [float(raw_norm.min()), float(raw_norm.max())],
        })
    return results


def sample_provenance(sample, data, train_indices, val_indices, *, fresh=False):
    index = int(sample["conditioning_example_index"])
    n = int(data["num_nodes"][index])
    for saved, dense in (("brick_anchors", "pos"), ("brick_types", "types"),
                         ("brick_rotations", "rotations"), ("brick_features", "shape_features_raw"),
                         ("brick_dipoles", "brick_dipoles_raw")):
        if not np.array_equal(sample["original_" + saved], data[dense][index, :n]):
            raise ValueError(f"Prediction reference does not match candidate dataset: {saved}, index {index}")
    if not np.array_equal(np.asarray(sample["sampled_brick_mask"]).reshape(-1), data["ligand_mask"][index, :n].reshape(-1)):
        raise ValueError("Conditioning mask does not match candidate dataset")
    if int(sample["source_frame_id"]) != int(data["source_frame_id"][index]):
        raise ValueError("Source IDs disagree")
    # New source IDs do not prove an unseen target or mask. The caller assigns
    # fresh records by exact membership in the checkpoint's train/val targets.
    split = "unassigned" if fresh else "unverified"
    candidate = "unassigned" if fresh else ("train" if index in train_indices else "validation" if index in val_indices else "unassigned")
    mask = np.asarray(sample["sampled_brick_mask"], dtype=bool).reshape(-1)
    pred = np.asarray(sample["brick_dipoles"], dtype=float)[mask]
    task = np.asarray(data["dipole_direction"][index, :n], dtype=float)[mask]
    return {
        "split": split, "candidate_split": candidate,
        "split_provenance": "new_draw_explicit_checkpoint" if fresh else "candidate_run_exact_reference_match_checkpoint_path_absent",
        "dipole_task_vector_rmse": float(np.sqrt(np.mean(np.sum((pred - task) ** 2, axis=-1)))),
        "dipole_task_magnitude_rmse": float(np.sqrt(np.mean((np.linalg.norm(pred, axis=-1) - np.linalg.norm(task, axis=-1)) ** 2))),
    }
