"""Primitive metrics. Geometry thresholds and contact rules come from score_utils.

Errors are reduced over designable nodes within each generation. Shape RMSE is
sqrt(mean_node(sum_coefficient(error**2))), NOT the legacy coefficient RMSE.
Missing/undefined quantities are None; failed energy evaluation is never zero.
"""
from __future__ import annotations

import hashlib
import numpy as np

from lego.lego_blocks import LEGO_LIBRARY, rotated_offsets
from lego.score_utils import evaluate_structure_scores
from lego.utils import voxelize_anchors


def reference_digest(sample):
    digest = hashlib.sha256()
    for field in ("brick_anchors", "brick_types", "brick_rotations", "brick_features", "brick_dipoles"):
        a = np.asarray(sample["original_" + field])
        # Unicode width and array memory order should not affect identity.
        if a.dtype.kind in "OUS":
            digest.update("\0".join(a.astype(str).ravel()).encode())
        else:
            digest.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    digest.update(np.asarray(sample["sampled_brick_mask"], dtype=bool).tobytes())
    return digest.hexdigest()


def vector_cosines(pred, ref):
    pn, rn = np.linalg.norm(pred, axis=-1), np.linalg.norm(ref, axis=-1)
    cosine = np.sum(pred * ref, axis=-1) / np.maximum(pn * rn, 1e-16)
    both_zero = (pn <= 1e-8) & (rn <= 1e-8)
    one_zero = (pn <= 1e-8) ^ (rn <= 1e-8)
    cosine[both_zero], cosine[one_zero] = 1.0, 0.0
    return np.clip(cosine, -1, 1), pn, rn


def field_metrics(sample):
    mask = np.asarray(sample["sampled_brick_mask"], dtype=bool).reshape(-1)
    n = len(mask)
    if not mask.any():
        raise ValueError("No designable nodes: do not report a perfect empty reconstruction")
    for prefix in ("", "original_"):
        for key, shape in (("brick_anchors", (n, 3)), ("brick_features", (n, 16)),
                           ("brick_dipoles", (n, 3)), ("brick_rotations", (n, 3, 3))):
            a = np.asarray(sample[prefix + key])
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid {prefix + key}: expected finite {shape}, got {a.shape}")
        if np.asarray(sample[prefix + "brick_types"]).shape != (n,):
            raise ValueError("Brick types do not match node count")
    s = np.asarray(sample["brick_features"], dtype=float)[mask]
    r = np.asarray(sample["original_brick_features"], dtype=float)[mask]
    error = s - r
    cosine, _, _ = vector_cosines(s, r)
    ref_rms = np.sqrt(np.mean(np.sum(r * r, axis=-1)))
    rmse = float(np.sqrt(np.mean(np.sum(error * error, axis=-1))))
    types = np.asarray(sample["brick_types"]).astype(str)
    ref_types = np.asarray(sample["original_brick_types"]).astype(str)
    matched = (types == ref_types) & mask
    result = {
        "num_nodes": n, "num_designable": int(mask.sum()),
        "shape_rmse": rmse,
        "shape_coefficient_rmse": rmse / 4.0,
        "shape_relative_rmse": rmse / ref_rms if ref_rms > 0 else None,
        "shape_cosine": float(cosine.mean()),
        "brick_type_accuracy": float(matched.sum() / mask.sum()),
        "orientation_type_matched_nodes": int(matched.sum()),
    }
    for ell, block in enumerate((slice(0, 1), slice(1, 4), slice(4, 9), slice(9, 16))):
        result[f"shape_l{ell}_rmse"] = float(np.sqrt(np.mean(np.sum(error[:, block] ** 2, axis=-1))))
    if matched.any():
        rot = np.asarray(sample["brick_rotations"], dtype=float)[matched]
        ref_rot = np.asarray(sample["original_brick_rotations"], dtype=float)[matched]
        relative = rot @ np.swapaxes(ref_rot, 1, 2)
        rc = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
        result["orientation_matrix_angle_deg"] = float(np.degrees(np.arccos(rc)).mean())
        result["orientation_matrix_similarity"] = float(((rc + 1) / 2).mean())
    else:
        result["orientation_matrix_angle_deg"] = None
        result["orientation_matrix_similarity"] = None
    # The decoder's occupied offsets are unambiguous even when rotation labels
    # differ by a brick symmetry (e.g. any orientation of a 1x1 brick).
    equivalent = []
    for i in np.flatnonzero(mask):
        p = rotated_offsets(LEGO_LIBRARY[types[i]]["offsets"], sample["brick_rotations"][i])
        q = rotated_offsets(LEGO_LIBRARY[ref_types[i]]["offsets"], sample["original_brick_rotations"][i])
        equivalent.append(types[i] == ref_types[i] and np.array_equal(p, q))
    result["decoded_footprint_accuracy"] = float(np.mean(equivalent))
    p = np.asarray(sample["brick_dipoles"], dtype=float)[mask]
    q = np.asarray(sample["original_brick_dipoles"], dtype=float)[mask]
    dc, pn, qn = vector_cosines(p, q)
    relative_mag = np.abs(pn[qn > 1e-8] - qn[qn > 1e-8]) / qn[qn > 1e-8]
    result.update({
        "dipole_cosine": float(dc.mean()), "dipole_cosine_median": float(np.median(dc)),
        "dipole_angle_deg": float(np.degrees(np.arccos(dc)).mean()),
        "dipole_magnitude_rmse": float(np.sqrt(np.mean((pn - qn) ** 2))),
        "dipole_relative_magnitude_mean": float(relative_mag.mean()) if len(relative_mag) else None,
        "dipole_relative_magnitude_median": float(np.median(relative_mag)) if len(relative_mag) else None,
        "dipole_nonzero_reference_fraction": float(np.mean(qn > 1e-8)),
        "dipole_predicted_norm_mean": float(pn.mean()),
        "dipole_reference_norm_mean": float(qn.mean()),
    })
    return result


def primitive_rows(sample):
    """Return raw/voxelized records without silently repairing invalid inputs."""
    common = field_metrics(sample)
    mask = np.asarray(sample["sampled_brick_mask"], dtype=bool).reshape(-1)
    reference = np.asarray(sample["original_brick_anchors"], dtype=np.float32)
    if "brick_anchors_raw" not in sample:
        raise ValueError("Raw anchors absent; cannot reconstruct continuous geometry from snapped anchors")
    raw = np.asarray(sample["brick_anchors_raw"], dtype=np.float32)
    if raw.shape != reference.shape or not np.isfinite(raw).all():
        raise ValueError("Invalid raw anchors")
    vox = voxelize_anchors(raw)
    if "brick_anchors_voxelized" in sample and not np.array_equal(vox, sample["brick_anchors_voxelized"]):
        raise ValueError("Saved voxelized anchors disagree with the existing lattice projection")
    ref_eval = evaluate_structure_scores(sample, prefix="original_")
    ref_metrics = ref_eval["metrics"]
    result = []
    for mode, anchors in (("raw", raw), ("voxelized", vox)):
        updated = dict(sample, brick_anchors=anchors)
        scored = evaluate_structure_scores(updated)
        metrics = scored["metrics"]
        shifts = np.linalg.norm(anchors.astype(float) - reference, axis=-1)
        design = shifts[mask]
        energy_ok = not metrics["dipole_eval_error"] and not ref_metrics["dipole_eval_error"]
        energy_delta = (metrics["dipole_total_energy"] - ref_metrics["dipole_total_energy"]) if energy_ok else None
        result.append(dict(common, mode=mode,
            V_eff=metrics["effective_overlap_volume"], N_severe=metrics["severe_overlapping_pairs"],
            K_components=metrics["num_components"], valid_like=int(metrics["is_valid_like"]),
            any_severe=int(metrics["severe_overlapping_pairs"] > 0),
            disconnected=int(metrics["num_components"] != 1),
            reference_valid_like=int(ref_metrics["is_valid_like"]),
            anchor_mean=float(design.mean()), anchor_median=float(np.median(design)),
            anchor_rms=float(np.sqrt(np.mean(design ** 2))), anchor_max=float(design.max()),
            fixed_anchor_max=float(shifts[~mask].max()) if (~mask).any() else None,
            anchor_below_one_fraction=float(np.mean(design < 1.0)),
            anchor_exact_lattice_fraction=float(np.mean(design == 0)) if mode == "voxelized" else None,
            dipole_energy_delta=energy_delta,
            dipole_energy_abs_error=abs(energy_delta) if energy_ok else None,
            energy_available=int(energy_ok), energy_error=metrics["dipole_eval_error"] or ref_metrics["dipole_eval_error"],
            legacy_absolute_validity_score=scored["scores"]["validity"],
        ))
    return result
