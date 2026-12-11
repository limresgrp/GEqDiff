"""Explore geometric tolerances on saved primitive metrics, without resampling models.

The original valid_like column is preserved. The proposed relaxed column is
explicitly named, with its threshold exported. This is a post-hoc sensitivity
analysis, not a new independently selected primary endpoint.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from lego.analysis.audit import sha256
from lego.analysis.run import write_csv, write_json
from lego.analysis.statistics import summarize


def passes_validity(row, *, overlap_limit=.02, severe_pairs_limit=0, components_limit=1):
    if overlap_limit < 0 or severe_pairs_limit < 0 or components_limit < 1:
        raise ValueError("Validity limits must be nonnegative, with at least one component")
    overlap, severe, components = float(row["V_eff"]), int(row["N_severe"]), int(row["K_components"])
    return bool(np.isfinite(overlap) and overlap >= 0 and severe >= 0 and components >= 1
                and overlap <= overlap_limit and severe <= severe_pairs_limit and components <= components_limit)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--input", type=Path, default=Path("analyses/lego/strict_test/per_sample.csv"))
    parser.add_argument("--output", type=Path, default=Path("analyses/lego/validity_sensitivity"))
    parser.add_argument("--overlap-limits", type=float, nargs="+", default=[.02, .04, .06, .08, .10, .15, .20])
    parser.add_argument("--relaxed-overlap-limit", type=float, default=.10)
    parser.add_argument("--severe-pairs-limit", type=int, default=0)
    parser.add_argument("--components-limit", type=int, default=1)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open()))
    args.output.mkdir(parents=True, exist_ok=True)
    thresholds = sorted(set([.02, args.relaxed_overlap_limit, *args.overlap_limits]))
    groups = sorted({(r["cohort"], r["regime"], r["mode"]) for r in rows})
    summaries, annotated = [], []
    for row in rows:
        original = passes_validity(row)
        if original != bool(int(row["valid_like"])):
            raise ValueError("Stored default validity disagrees with original thresholds")
        relaxed = passes_validity(row, overlap_limit=args.relaxed_overlap_limit,
                                  severe_pairs_limit=args.severe_pairs_limit, components_limit=args.components_limit)
        annotated.append(dict(row, valid_like_relaxed=int(relaxed), relaxed_effective_overlap_limit=args.relaxed_overlap_limit,
                              relaxed_severe_pairs_limit=args.severe_pairs_limit, relaxed_components_limit=args.components_limit,
                              newly_passing=int(relaxed and not original)))
    for cohort, regime, mode in groups:
        group = [r for r in rows if (r["cohort"], r["regime"], r["mode"]) == (cohort, regime, mode)]
        clusters = [r.get("source_sha256", r["source_assembly_id"]) for r in group]
        for threshold in thresholds:
            outcomes = [int(passes_validity(r, overlap_limit=threshold, severe_pairs_limit=args.severe_pairs_limit,
                                           components_limit=args.components_limit)) for r in group]
            stat = summarize(outcomes, clusters, seed=20261110)
            summaries.append(dict(cohort=cohort, regime=regime, mode=mode, effective_overlap_limit=threshold,
                                  severe_pairs_limit=args.severe_pairs_limit, components_limit=args.components_limit,
                                  passing=sum(outcomes), **stat))
    write_csv(args.output / "sensitivity.csv", summaries)
    write_csv(args.output / "per_sample.csv", annotated)
    write_json(args.output / "manifest.json", {
        "input": str(args.input), "input_sha256": sha256(args.input), "code_sha256": sha256(__file__),
        "classification": "post-hoc exploratory sensitivity; original valid_like preserved",
        "overlap_limits": thresholds, "proposed_relaxed_overlap_limit": args.relaxed_overlap_limit,
        "severe_pairs_limit": args.severe_pairs_limit, "components_limit": args.components_limit,
        "unchanged_pair_severity_cutoff": .08, "unchanged_overlap_tolerance_per_pair": .01,
        "warning": "Observed test outcomes must not be used to select an undisclosed new primary threshold",
    })
    text = ["# Validity tolerance sensitivity", "",
            f"Exploratory reclassification of existing predictions. The proposed relaxed effective-overlap limit is {args.relaxed_overlap_limit:g}; the original limit remains 0.02. The severe-overlap pair cutoff remains 0.08. Maximum severe pairs: {args.severe_pairs_limit}; maximum components: {args.components_limit}.", "",
            "| Cohort | Regime | Mode | Effective-overlap limit | Passes | Rate % |", "|---|---|---|---:|---:|---:|"]
    for r in summaries:
        text.append(f"| {r['cohort']} | {r['regime']} | {r['mode']} | {r['effective_overlap_limit']:.2f} | {r['passing']}/{r['n']} | {100*r['mean']:.1f} |")
    text += ["", "The raw criterion tolerates more cumulative micro-overlap, while still rejecting every severe clash and every disconnection under the default settings. Lattice-projected failures usually have integer-scale overlaps or disconnected geometry and need not improve. The limit is an assembly total, so its severity also depends on assembly size.",
             "", "The 0.10 setting is a proposed sensitivity setting, not a threshold justified by this test set. Report strict and relaxed results together. Select any future primary tolerance using a declared numerical/geometric tolerance and independent development cases; retain the threshold and failure components in the paper."]
    (args.output / "REPORT.md").write_text("\n".join(text)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, cohort in zip(axes, ("unseen_masks", "length_extrapolation")):
        for regime, color in (("joint", "#D55E00"), ("pos", "#0072B2")):
            for mode, style in (("raw", "-"), ("voxelized", "--")):
                selected = [r for r in summaries if r['cohort']==cohort and r['regime']==regime and r['mode']==mode]
                ax.plot([r['effective_overlap_limit'] for r in selected], [100*r['mean'] for r in selected],
                        style, marker="o" if mode=="raw" else None, color=color,
                        label=f"{'Joint' if regime=='joint' else 'Coordinate-only'}, {mode}")
        ax.axvline(.02,color="gray",ls=":",lw=1)
        ax.set(title=cohort.replace("_", " "), xlabel="Allowed total effective overlap", ylim=(0, 103))
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("Passing generations (%)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(args.output/f"validity_tolerance.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote sensitivity results and {len(annotated)} annotated rows to {args.output}")


if __name__ == "__main__":
    main()
