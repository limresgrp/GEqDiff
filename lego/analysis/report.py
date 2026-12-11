"""Paper-ready tables and figures derived only from the exported metric rows."""
from __future__ import annotations

import json
import numpy as np


def render(output, rows, aggregate, comparisons, transitions, audits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = {(r["cohort"], r["mode"], r["metric"]): r for r in aggregate if r["subset"] == "all"}
    cohorts = [a["cohort"] for a in audits]
    fresh = "fresh_joint" in cohorts
    chosen = ["fresh_pos", "fresh_shape", "fresh_dipole", "fresh_joint"] if fresh else [
        "mixed_pos_2000", "mixed_shape_2000", "mixed_dipole_2000", "mixed"]
    labels = ["Coordinates sampled", "Shape sampled", "Dipoles sampled", "Joint sampling"]

    def value(cohort, metric, mode="raw"):
        return index[cohort, mode, metric]["mean"]

    def fmt(v, digits=3):
        return "--" if v is None else f"{v:.{digits}f}"

    table_rows = []
    for cohort, label in zip(chosen, labels):
        regime = next(r["model_variant"] for r in rows if r["cohort"] == cohort)
        vals = [fmt(value(cohort, "anchor_mean")) if regime in {"joint", "pos"} else "--",
                fmt(100 * value(cohort, "valid_like"), 1) if regime in {"joint", "pos"} else "--",
                fmt(100 * value(cohort, "valid_like", "voxelized"), 1) if regime in {"joint", "pos"} else "--",
                fmt(value(cohort, "shape_rmse")) if regime in {"joint", "shape"} else "--",
                fmt(100 * value(cohort, "brick_type_accuracy"), 1) if regime in {"joint", "shape"} else "--",
                fmt(value(cohort, "dipole_angle_deg"), 2) if regime in {"joint", "dipole"} else "--",
                fmt(value(cohort, "dipole_magnitude_rmse")) if regime in {"joint", "dipole"} else "--"]
        table_rows.append((label, vals))
    cohort_description = (
        "100 fresh procedural source assemblies, with one connected mask and one generation per source and regime. "
        "The checkpoint was selected before generation, and decoder exemplars came only from training examples."
        if fresh else
        "100 saved conditional examples per regime (99 source assemblies), with one generation per condition. "
        "References match the training dataset; these are not established held-out test results."
    )
    if fresh:
        duplicate = json.loads((output / "fresh_duplicate_audit.json").read_text())
        cohort_description += (
            f" Of these, {duplicate['matching_training_source_conditions']} match training target assemblies "
            f"and {duplicate['matching_training_masked_conditions']} also match a training mask. "
            f"{duplicate['matching_only_validation_masked_conditions']} additional conditions match validation only; "
            f"{duplicate['heldout_masked_conditions']} match neither training nor validation conditions. "
            f"Training contains {duplicate['distinct_training_source_targets']} distinct source targets; "
            "this evaluates new sampling draws, not generalization to unseen structures."
        )
    caption = (
        "Primitive LEGO reconstruction diagnostics on " + cohort_description +
        " Rows are sampling ablations of a joint-field checkpoint, not separately trained models. "
        "Untransported fields are supplied as conditioning. Anchor error is in lattice units. "
        "Valid-like is the explicit binary overlap/connectivity criterion; its entries are percentages. "
        "Shape RMSE is the root mean squared 16D vector error per designable node. "
        "Dipole angle is in degrees; magnitude error uses the stored raw reference even though training targets have unit norm."
    )
    tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + caption + "}",
           r"\label{tab:lego_primitive_results}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
           r"Sampling regime & Anchor error & Raw valid (\%) & Vox valid (\%) & Shape RMSE & Type (\%) & Angle ($^\circ$) & Mag. RMSE \\", r"\midrule"]
    tex += [label + " & " + " & ".join(vals) + r" \\" for label, vals in table_rows]
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (output / "main_table.tex").write_text("\n".join(tex) + "\n")
    joint = chosen[-1]
    tr = next(t for t in transitions if t["cohort"] == joint)
    text = (
        "We separate intrinsic decoded-geometry validity from paired-reference reconstruction. "
        f"In joint sampling, {100 * value(joint, 'valid_like'):.1f}\\% of generations satisfy the valid-like criterion before "
        f"projection and {100 * value(joint, 'valid_like', 'voxelized'):.1f}\\% after projection. "
        f"Projection repairs {tr['invalid_to_valid']} of {tr['raw_invalid']} raw failures and introduces {tr['valid_to_invalid']} new failures. "
        f"Mean designable-anchor error is {value(joint, 'anchor_mean'):.3f} lattice units, "
        f"shape descriptor RMSE is {value(joint, 'shape_rmse'):.3f}, and mean dipole angular error is {value(joint, 'dipole_angle_deg'):.2f}$^\\circ$. "
    )
    diffs = []
    for metric, field in (("anchor_mean", "coordinate"), ("shape_rmse", "shape"), ("dipole_angle_deg", "dipole angle")):
        c = next(c for c in comparisons if c["joint"] == joint and c["mode"] == "raw" and c["metric"] == metric)
        diffs.append(f"{field}: {c['absolute_difference']:+.4f} ({c['relative_change_percent']:+.1f}\\%)")
    text += "Changes relative to the corresponding field-clamped sampling controls are " + "; ".join(diffs) + ". "
    text += (
        "These controls measure sensitivity to simultaneous sampling when other target fields are unavailable as exact conditioning; "
        "they do not isolate interference caused by joint training. Dipole magnitudes and contact energies require separate "
        "interpretation because the saved training targets are normalized directions, whereas the raw reference vectors have varying norms. "
        "The experiment demonstrates mixed-field conditional reconstruction in this synthetic setting, without establishing physical realism."
    )
    if fresh:
        text = cohort_description + " " + text
    if not fresh:
        text = "The following reanalysis is descriptive: saved predictions are not verified held-out test generations. " + text
    (output / "results_paragraph.tex").write_text(text + "\n")
    discussion = (
        "GEqDiff supports joint transport of Cartesian coordinates, higher-order shape descriptors and vector directions in one flow-matching model. "
        "Primitive metrics quantify reconstruction errors, and raw-to-lattice transitions distinguish continuous placement failures from residual decoded-geometry failures. "
        "Field-clamped sampling ablations provide conditional reconstruction controls; independently trained single-field models and repeated training seeds "
        "would be needed to attribute differences to training interference. The repeated deterministic source targets also limit claims about structural generalization. "
        "The current dipole experiment does not establish joint learning of vector magnitude, "
        "because its training targets are normalized. These conclusions concern a procedural synthetic benchmark and do not establish chemical or thermodynamic validity.\n"
    )
    (output / "discussion_paragraph.tex").write_text(discussion)
    # Compact supplementary tables, one per field; full distributions remain in CSV.
    groups = {
        "Geometry (raw)": ["V_eff", "N_severe", "K_components", "anchor_median", "anchor_rms", "anchor_max", "fixed_anchor_max"],
        "Shape": ["shape_l0_rmse", "shape_l1_rmse", "shape_l2_rmse", "shape_l3_rmse", "orientation_matrix_angle_deg", "decoded_footprint_accuracy"],
        "Dipoles": ["dipole_cosine", "dipole_angle_deg", "dipole_magnitude_rmse", "dipole_task_magnitude_rmse", "dipole_energy_abs_error", "energy_available"],
    }
    supplemental = []
    for heading, metrics in groups.items():
        supplemental += [r"\begin{table}[t]", r"\centering\small", r"\caption{" + heading +
                         ": joint sampling. Mean, median, SD and 95\\% source-cluster percentile intervals; "
                         "intervals are conditional on this checkpoint. Degenerate intervals reflect constant observed values, not certainty.}",
                         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrr}", r"\toprule", r"Metric & Mean & Median & SD & 95\% CI & $n$ \\", r"\midrule"]
        for metric in metrics:
            a = index[joint, "raw", metric]
            supplemental.append(metric.replace("_", r"\_") + " & " + " & ".join([
                fmt(a['mean']), fmt(a['median']), fmt(a['sd']),
                f"[{fmt(a['ci_low'])}, {fmt(a['ci_high'])}]", str(a['n'])]) + r" \\")
        supplemental += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (output / "supplementary_tables.tex").write_text("\n".join(supplemental) + "\n")
    motif = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Descriptive reanalysis of saved motif-specific generations. These are not controlled cross-motif experiments: alpha/beta candidate runs use 100 source assemblies and two interaction layers; mixed uses 2,000 sources and three layers. Checkpoint paths were not recorded in the saved predictions. There are 100 generations per row (67 sources for alpha/beta, 99 for mixed).}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Motif & Anchor error & Raw valid (\%) & Vox valid (\%) & Shape RMSE & Dipole angle ($^\circ$) \\", r"\midrule"]
    for c in ("alpha", "beta", "mixed"):
        motif.append(c.capitalize() + " & " + " & ".join([
            fmt(value(c, "anchor_mean")), fmt(100 * value(c, "valid_like"), 1),
            fmt(100 * value(c, "valid_like", "voxelized"), 1), fmt(value(c, "shape_rmse")), fmt(value(c, "dipole_angle_deg"), 2)]) + r" \\")
    motif += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (output / "motif_table.tex").write_text("\n".join(motif) + "\n")
    if fresh:
        sub_index = {(a["subset"], a["mode"], a["metric"]): a for a in aggregate if a["cohort"] == joint}
        sub_tex = [r"\begin{table}[t]", r"\centering\small",
                   r"\caption{Fresh joint generations grouped by exact target-plus-mask membership. All underlying target assemblies occur in training. The test-condition row contains masks absent from both training and validation and is exploratory because its sample size is small. Wilson intervals for projected validity use the independent-draw Bernoulli assumption.}",
                   r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
                   r"Condition membership & $n$ & Anchor error & Raw valid (\%) & Vox valid (\%, 95\% CI) & Shape RMSE & Dipole angle ($^\circ$) \\", r"\midrule"]
        for subset, label in (("all", "All fresh draws"), ("training_condition_seen", "Training target and mask"),
                              ("validation_only_condition", "Validation only"), ("heldout_condition", "Unseen target--mask combination")):
            raw = sub_index[subset, "raw", "valid_like"]
            vox = sub_index[subset, "voxelized", "valid_like"]
            if not raw["n"]:
                continue
            values = [str(raw["n"]), fmt(sub_index[subset, "raw", "anchor_mean"]["mean"]),
                      fmt(100 * raw["mean"], 1),
                      f"{100 * vox['mean']:.1f} [{100 * vox['iid_wilson_low']:.1f}, {100 * vox['iid_wilson_high']:.1f}]",
                      fmt(sub_index[subset, "raw", "shape_rmse"]["mean"]),
                      fmt(sub_index[subset, "raw", "dipole_angle_deg"]["mean"], 2)]
            sub_tex.append(label + " & " + " & ".join(values) + r" \\")
        sub_tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        (output / "condition_subgroups.tex").write_text("\n".join(sub_tex) + "\n")
    md = ["# LEGO primitive analysis", "", cohort_description, "",
          "Rows below are sampling regimes, not separate training ablations.", "",
          "| Sampling regime | Anchor mean | Raw valid % | Voxel valid % | Shape vector RMSE | Type % | Dipole angle ° | Magnitude RMSE |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    md += ["| " + label + " | " + " | ".join(vals) + " |" for label, vals in table_rows]
    md += ["", text.replace(r"\%", "%").replace(r"$^\circ$", "°"), "", "## Paired comparisons", "",
           "Differences are joint minus control. Positive error differences mean degradation. Relative changes are undefined at zero control error.", "",
           "| Metric | Control | Joint | Difference [95% cluster CI] | Change % |", "|---|---:|---:|---:|---:|"]
    for c in comparisons:
        if c["joint"] == joint and c["mode"] == "raw":
            md.append(f"| {c['metric']} | {fmt(c['control_mean'],4)} | {fmt(c['joint_mean'],4)} | {fmt(c['absolute_difference'],4)} [{fmt(c['ci_low'],4)}, {fmt(c['ci_high'],4)}] | {fmt(c['relative_change_percent'],1)} |")
    md += ["", "## Interpretation limits", "",
           "- Confidence intervals resample source assemblies and describe this checkpoint and generator, not training-seed variation.",
           "- Each generation is weighted equally; node errors are first averaged within that generation. Medians/IQRs in aggregate.csv describe the distribution of per-generation metrics.",
           "- Unchanged binary outcomes have degenerate bootstrap intervals. IID Wilson intervals are provided separately; they do not account for repeated source assemblies in legacy data.",
           "- Raw matrix orientation error is sensitive to symmetry-equivalent rotation labels. Exact decoded footprint agreement is also reported.",
           "- Shape vector RMSE is four times the old coefficient RMSE. Per-irrep vector errors have block dimensions 1, 3, 5, 7.",
           "- Energy is the existing rounded-contact calculation over the full assembly. It depends on geometry, fixed fields, and the dipole norm mismatch. Evaluation failures are missing, with denominators reported.",
           "- Legacy split assignments are inferred against compatible runs, because checkpoint paths were not saved. Candidate validation rows share source assemblies with training and are not an independent test set.",
           "", "See training_audit.json, prediction_audit.json, legacy_summaries.json, per_sample.csv and manifest.json for provenance."]
    (output / "REPORT.md").write_text("\n".join(md) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, control, metric, title in zip(axes, chosen[:3], ["anchor_mean", "shape_rmse", "dipole_angle_deg"],
                                        ["Anchor displacement (lattice units)", "Shape vector RMSE", "Dipole angular error (degrees)"]):
        for x, cohort in enumerate((control, joint)):
            a = index[cohort, "raw", metric]
            ax.errorbar(x, a["mean"], yerr=[[max(0, a["mean"] - a["ci_low"])], [max(0, a["ci_high"] - a["mean"])]],
                        fmt="o", color=("#0072B2" if x == 0 else "#D55E00"), capsize=4)
        ax.set(xticks=[0, 1], xticklabels=["Field clamped\ncontrol", "Joint"], title=title, xlim=(-.5, 1.5))
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"sampling_comparison.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    geometry_cohorts = [chosen[0], joint]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    overlap_max = max(r["V_eff"] for r in rows if r["cohort"] in geometry_cohorts) * 1.15
    overlap_max = max(overlap_max, .02)
    for c, label, color in zip(geometry_cohorts, ["Coordinate sampling", "Joint sampling"], ["#0072B2", "#D55E00"]):
        axes[0].plot([0, 1], [100 * value(c, "valid_like", m) for m in ("raw", "voxelized")], "o-", label=label, color=color)
        for mode, style in (("raw", "-"), ("voxelized", "--")):
            v = [r["V_eff"] for r in rows if r["cohort"] == c and r["mode"] == mode]
            unique, counts = np.unique(v, return_counts=True)
            xs = np.r_[-.001, unique, overlap_max]
            ys = np.r_[0., np.cumsum(counts) / len(v), 1.]
            axes[1].step(xs, ys, where="post", ls=style, color=color, label=f"{label}, {mode}")
    axes[0].set(xticks=[0, 1], xticklabels=["Raw", "Voxelized"], ylabel="Valid-like generations (%)", ylim=(0, 103))
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Effective overlap (voxel volume)", ylabel="Empirical cumulative fraction", ylim=(0, 1.03))
    axes[1].set_xscale("symlog", linthresh=.02)
    axes[1].set_xlim(-.001, overlap_max)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"projection_validity.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (output / "figure_captions.tex").write_text(
        r"\paragraph{Sampling comparison.} Mean primitive errors for joint sampling and the corresponding field-clamped controls. Error bars are 95\% source-cluster percentile intervals. Controls retain exact nontransported fields and do not represent independently trained single-field models."
        "\n\n" +
        r"\paragraph{Lattice projection.} Left: the observed fraction satisfying the fixed valid-like criterion before and after projection. Right: empirical distributions of effective overlap. Raw and voxelized measurements are paired on identical predictions; descriptors and decoded brick types/orientations are unchanged. The overlap axis uses a symmetric-log scale to retain zero."
        "\n")
