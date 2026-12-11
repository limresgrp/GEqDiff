"""Sample-weighted estimates with source-assembly cluster resampling."""
from __future__ import annotations

import numpy as np


def cluster_draws(values, clusters, *, resamples=5000, seed=20261105):
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    keep = np.isfinite(values)
    values, clusters = values[keep], clusters[keep]
    unique, inverse = np.unique(clusters, return_inverse=True)
    if len(unique) < 2:
        return np.asarray([])
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    choices = rng.integers(len(unique), size=(resamples, len(unique)))
    return sums[choices].sum(axis=1) / counts[choices].sum(axis=1)


def summarize(values, clusters, *, resamples=5000, seed=20261105):
    values = np.asarray([np.nan if x is None else x for x in values], dtype=float)
    keep = np.isfinite(values)
    v, c = values[keep], np.asarray(clusters)[keep]
    out = {"n": len(v), "missing": int((~keep).sum()), "n_sources": len(np.unique(c))}
    if not len(v):
        return dict(out, mean=None, median=None, sd=None, q25=None, q75=None, maximum=None,
                    ci_low=None, ci_high=None, ci_status="no_values")
    draws = cluster_draws(v, c, resamples=resamples, seed=seed)
    lo, hi = np.quantile(draws, [0.025, 0.975]) if len(draws) else (None, None)
    out.update(mean=float(v.mean()), median=float(np.median(v)),
               sd=float(v.std(ddof=1)) if len(v) > 1 else None,
               q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)), maximum=float(v.max()),
               ci_low=float(lo) if lo is not None else None, ci_high=float(hi) if hi is not None else None,
               ci_status="insufficient_sources" if not len(draws) else
               ("degenerate_observed_distribution" if np.ptp(draws) == 0 else "source_cluster_percentile"))
    return out


def wilson_interval(successes, total):
    """Descriptive IID binomial interval; not a cluster-adjusted interval."""
    if not total:
        return None, None
    z = 1.959963984540054
    p = successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return float(max(0, center - half)), float(min(1, center + half))


def paired_comparison(joint, control, metric, *, resamples=5000, seed=20261105):
    """Pair reference-identical conditional examples, averaging repeated draws first."""
    def by_condition(rows):
        out = {}
        for row in rows:
            key = (row["source_assembly_id"], row["conditional_example_id"], row["reference_sha256"])
            out.setdefault(key, [])
            if row.get(metric) is not None:
                out[key].append(float(row[metric]))
        return {key: np.mean(v) if v else None for key, v in out.items()}
    a, b = by_condition(joint), by_condition(control)
    if set(a) != set(b):
        raise ValueError(f"Cannot pair {metric}: reference/condition sets differ")
    keys = sorted(k for k in a if a[k] is not None and b[k] is not None)
    av, bv = np.asarray([a[k] for k in keys]), np.asarray([b[k] for k in keys])
    if not len(keys):
        return None
    summary = summarize(av - bv, [k[0] for k in keys], resamples=resamples, seed=seed)
    base, delta = float(bv.mean()), float((av - bv).mean())
    higher = metric in {"valid_like", "brick_type_accuracy", "decoded_footprint_accuracy", "dipole_cosine"}
    return dict(summary, n_conditions_total=len(a), n_complete_pairs=len(keys),
                joint_mean=float(av.mean()), control_mean=base, absolute_difference=delta,
                relative_change_percent=100 * delta / base if base != 0 else None,
                relative_change_status="defined" if base != 0 else "zero_control_mean",
                higher_is_better=higher, degradation_difference=-delta if higher else delta)
