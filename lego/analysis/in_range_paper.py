"""Render the within-range results without embedding manually copied numbers."""
from __future__ import annotations

from collections import Counter
import json

import numpy as np

from lego.analysis.run import write_csv


LABELS = {"joint": "Joint", "pos": "Coordinate only", "shape": "Shape only", "dipole": "Dipole only"}


def write_paper_artifacts(protocol, root, output, rows, aggregate, comparisons, transitions, sensitivity, conditions):
    audit = json.loads((root / "dataset_audit.json").read_text())
    mask_space = json.loads((output / "mask_space_audit.json").read_text()) if (output / "mask_space_audit.json").exists() else None
    index = {(r["regime"], r["mode"], r["metric"]): r for r in aggregate}
    cmp = {(r["regime"], r["mode"], r["metric"]): r for r in comparisons}
    trans = {(r["regime"], r["criterion"]): r for r in transitions}
    n = protocol["test_conditions"] * protocol["draws_per_condition"]
    def stat(metric, regime="joint", mode="raw"):
        return index[regime, mode, metric]
    def mean(metric, regime="joint", mode="raw"):
        return stat(metric, regime, mode)["mean"]
    def interval(metric, regime="joint", mode="raw", scale=1, digits=4):
        s = stat(metric, regime, mode)
        return f"{scale*s['mean']:.{digits}f} [{scale*s['ci_low']:.{digits}f}, {scale*s['ci_high']:.{digits}f}]"
    def percent(metric, regime="joint", mode="raw"):
        return 100*mean(metric, regime, mode)
    def signed(value, digits=2):
        return f"{value:+.{digits}f}"

    main_rows, main_csv = [], []
    for regime in ("pos", "shape", "dipole", "joint"):
        pos, shape, dipole = regime in ("joint", "pos"), regime in ("joint", "shape"), regime in ("joint", "dipole")
        values = [f"{mean('anchor_mean',regime):.4f}" if pos else "--",
                  f"{percent('valid_like_relaxed',regime):.1f}" if pos else "--",
                  f"{percent('valid_like_relaxed',regime,'voxelized'):.1f}" if pos else "--",
                  f"{mean('shape_rmse',regime):.4f}" if shape else "--",
                  f"{percent('brick_type_accuracy',regime):.1f}" if shape else "--",
                  f"{mean('dipole_angle_deg',regime):.3f}" if dipole else "--",
                  f"{mean('dipole_task_magnitude_rmse',regime):.4f}" if dipole else "--"]
        main_rows.append(LABELS[regime]+" & "+" & ".join(values)+r" \\")
        main_csv.append(dict(regime=regime, anchor_mean=mean('anchor_mean',regime) if pos else None,
                             raw_valid_percent=percent('valid_like_relaxed',regime) if pos else None,
                             projected_valid_percent=percent('valid_like_relaxed',regime,'voxelized') if pos else None,
                             shape_vector_rmse=mean('shape_rmse',regime) if shape else None,
                             type_accuracy_percent=percent('brick_type_accuracy',regime) if shape else None,
                             dipole_angle_degrees=mean('dipole_angle_deg',regime) if dipole else None,
                             dipole_task_norm_rmse=mean('dipole_task_magnitude_rmse',regime) if dipole else None))
    write_csv(output / "main_table.csv", main_csv)
    (output / "main_table.tex").write_text(r"""% Generated from the frozen within-range test. No historical composite scores.
\begin{table}[t]
\centering
\caption{Conditional LEGO reconstruction within training ranges. Each regime uses
the same 200 previously unevaluated connected masks, four draws per condition,
and the selected joint checkpoint (800 generations per regime; 3,200 total).
Single-field rows clamp the other fields during sampling and are not separately
trained models. Valid-like percentages use $V_{\rm eff}\leq0.10$, no severe
overlap pairs and one connected component; the original $0.02$ criterion is
reported separately in the Supplementary Information. Anchor error is in lattice
units; shape uses 16D vector RMSE; vector norm error is against the unit-direction
training target. Dashes denote fields not generated in that regime.}
\label{tab:lego_results}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Sampling regime & Mean anchor error & Raw valid (\%) & Projected valid (\%) & Shape RMSE & Type (\%) & Vector angle ($^\circ$) & Vector norm RMSE \\
\midrule
""" + "\n".join(main_rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

    joint_raw = [r for r in rows if r["regime"] == "joint" and r["mode"] == "raw"]
    joint_vox = [r for r in rows if r["regime"] == "joint" and r["mode"] == "voxelized"]
    failures = [r for r in joint_raw if not r["valid_like_relaxed"]]
    overlap_only = sum(r["V_eff"] > .10 and not r["any_severe"] and not r["disconnected"] for r in joint_raw)
    failure_counts = Counter((int(r["V_eff"] > .10), int(r["any_severe"]), int(r["disconnected"])) for r in failures)
    failure_rows = [dict(effective_overlap_above_limit=k[0], severe_overlap=k[1], disconnected=k[2], generations=v)
                    for k, v in sorted(failure_counts.items())]
    write_csv(output / "joint_failure_components.csv", failure_rows)
    write_csv(output / "joint_raw_failures.csv", sorted(failures, key=lambda r: r["anchor_mean"], reverse=True))
    failure_nodes = projection_failure_nodes(root, rows)
    write_csv(output / "projection_failure_nodes.csv", failure_nodes)
    joint_failure_nodes = [r for r in failure_nodes if r["regime"] == "joint"]
    failure_explanation = "Exact coordinates, node indices, seeds and failure components are exported in `projection_failure_nodes.csv`."
    if len(joint_failure_nodes) == 1:
        f = joint_failure_nodes[0]
        def point(prefix, digits):
            return "("+", ".join(f"{f[prefix+'_'+axis]:.{digits}f}" for axis in "xyz")+")"
        failure_explanation = (
            f"The single joint projected failure is condition {f['conditional_example_id']}, draw {f['draw_id']} (zero-based), "
            f"with {f['num_nodes']} assembly nodes and {f['num_designable']} generated nodes. Node {f['node_index']} has "
            f"reference anchor {point('reference',0)}, raw anchor approximately {point('raw',3)}, and projected anchor "
            f"{point('projected',0)}. Crossing a half-lattice rounding boundary moves the anchor away from its reference "
            f"and changes the component count from {f['raw_components']} to {f['projected_components']}. "
            f"The raw assembly {'passes' if f['raw_valid_like'] else 'fails'} the strict rule and "
            f"{'passes' if f['raw_valid_like_relaxed'] else 'fails'} the relaxed rule. "
            "All positions are within training support. "+failure_explanation)
    t = trans["joint", "valid_like_relaxed"]
    repair = 100*t["invalid_to_valid"] / len(failures) if failures else 0
    cpos, cshape, cdipole = [cmp[r, "raw", m] for r, m in (
        ("pos", "anchor_mean"), ("shape", "shape_rmse"), ("dipole", "dipole_angle_deg"))]
    cvalid = cmp["pos", "raw", "valid_like_relaxed"]
    def change(c):
        return f"{c['relative_change_percent']:+.1f}\\%" if c["relative_change_percent"] is not None else "undefined"
    results = (
        f"On 200 unseen conditioning masks within the trained size and position-index ranges, "
        f"the joint model obtains a mean anchor displacement of ${mean('anchor_mean'):.4f}$ lattice units, "
        f"a 16-dimensional shape-vector RMSE of ${mean('shape_rmse'):.4f}$, and a mean vector angular error "
        f"of ${mean('dipole_angle_deg'):.3f}^\\circ$ (Table~\\ref{{tab:lego_results}}). "
        f"Decoded brick-type and occupied-footprint accuracies are ${percent('brick_type_accuracy'):.1f}\\%$ and "
        f"${percent('decoded_footprint_accuracy'):.1f}\\%$, respectively. "
        f"The declared relaxed valid-like criterion is satisfied by ${stat('valid_like_relaxed')['successes']}/{n}$ "
        f"raw generations (${percent('valid_like_relaxed'):.1f}\\%$) and "
        f"${stat('valid_like_relaxed',mode='voxelized')['successes']}/{n}$ projected generations "
        f"(${percent('valid_like_relaxed',mode='voxelized'):.1f}\\%$); the original strict criterion yields "
        f"${percent('valid_like'):.1f}\\%$ and ${percent('valid_like',mode='voxelized'):.1f}\\%$, respectively.\n\n"
        f"Relative to the corresponding field-clamped sampling controls, joint sampling changes anchor error by "
        f"${change(cpos)}$, shape-vector RMSE by ${change(cshape)}$, and vector angular error by ${change(cdipole)}$. "
        f"The raw relaxed valid-like rate changes by ${100*cvalid['absolute_difference']:+.1f}$ percentage points "
        f"(95\\% source-template interval $[{100*cvalid['ci_low']:+.1f},{100*cvalid['ci_high']:+.1f}]$). "
        "Absolute paired differences and source-template bootstrap intervals are reported in the Supplementary Information. "
        "These comparisons measure the effect of jointly sampling the fields for the selected checkpoint; "
        "they do not compare separately trained single-field models.\n\n"
        f"Projection converts ${t['invalid_to_valid']}$ of the ${len(failures)}$ raw invalid-like generations "
        f"to valid-like geometry (${repair:.1f}\\%$), while ${t['invalid_to_invalid']}$ remain invalid-like. "
        f"It also converts ${t['valid_to_invalid']}$ previously valid-like generation to disconnected geometry. "
        f"The raw severe-overlap and disconnection rates are ${percent('any_severe'):.1f}\\%$ and "
        f"${percent('disconnected'):.1f}\\%$; after projection these are ${percent('any_severe',mode='voxelized'):.1f}\\%$ "
        f"and ${percent('disconnected',mode='voxelized'):.1f}\\%$. "
        "Reporting these components separates continuous placement errors from residual discrete geometry errors. "
        "The experiment supports conditional mixed-field reconstruction on familiar deterministic templates.\n"
    )
    (output / "results_paragraph.tex").write_text(results)
    dataset = (
        "The evaluated mixed-field checkpoint was trained using 8,000 conditional examples derived from 2,000 procedural "
        "source records (four masks per record), with 7,600/400 training/validation indices. The generator is deterministic "
        "at fixed length, yielding 33 distinct ordered target assemblies across 8--40 nodes. "
        "The new evaluation therefore tests unseen conditioning masks on familiar assemblies. "
        "Before inference, we selected 200 distinct connected masks with 2--8 designable nodes, excluding exact "
        "target-plus-mask matches to training, validation, all prior evaluation and 100 separately reserved conditions. "
        "The eligible selected targets span 22 templates ($N=15$ and $N=20,\\ldots,40$); the finite candidate search "
        "found no additional eligible masks at the other sizes. All sequence-position indices remain within the observed "
        "training support $0,\\ldots,39$. Available source templates and mask sizes are balanced before generation, "
        "rather than drawing from the duplicate-heavy original source-record distribution.\n"
    )
    (output / "dataset_paragraph.tex").write_text(dataset)
    if mask_space:
        dataset += (f"A separate input-only enumeration of {mask_space['connected_masks']:,} allowed connected masks "
                    f"confirmed that {mask_space['eligible_masks']:,} remain eligible after these exclusions, "
                    "and none remain at the other trained sizes. This audit does not alter the frozen test selection.\n")
        (output / "dataset_paragraph.tex").write_text(dataset)
    discussion = (
        "The LEGO experiment demonstrates joint transport of coordinates, higher-order shape coefficients and vector "
        "directions in a single flow-matching model. Primitive errors and field-clamped sampling comparisons quantify "
        "reconstruction fidelity, while separate raw and lattice-projected validity diagnostics expose the role of "
        "continuous placement errors. The evidence concerns new masks of familiar deterministic assemblies within "
        "trained size and position-index ranges. It does not establish novel-topology generation or the absence of "
        "training interference. Because vector training targets are normalized, the present results support direction "
        "reconstruction rather than learned variation in raw dipole magnitude.\n"
    )
    (output / "discussion_paragraph.tex").write_text(discussion)
    (output / "generation_parameters.tex").write_text(r"""\begin{table}[t]
\centering
\caption{Audited data and inference setup for the selected mixed-field checkpoint and the new within-range test. Source records can share the same deterministic assembly; counts of records, templates, masks and generations are distinguished.}
\label{tab:supp_lego_generation_params}
\begin{tabular}{lr}
\toprule
Parameter & Value \\
\midrule
Training-pool source records / conditional examples & 2,000 / 8,000 \\
Distinct training-pool assembly templates & 33 \\
Training / validation condition indices & 7,600 / 400 \\
Training assembly size / mask size & 8--40 / 2--8 \\
New test templates / conditions & 22 / 200 \\
New test template sizes & 15 and 20--40 \\
New test mask sizes / maximum sequence index & 2--8 / 39 \\
Noise draws per condition per regime & 4 \\
Sampling regimes / generations per regime & 4 / 800 \\
Total new generations & 3,200 \\
Reserved distinct masks (not sampled) & 100 \\
Frozen decoder training exemplars & 2,048 \\
\bottomrule
\end{tabular}
\end{table}
""")

    supp = [r"% Generated primitive summaries. Brackets are source-template bootstrap 95% intervals.",
            r"\begin{table}[t]\centering\small",
            r"\caption{Primary primitive errors and 95\% source-template bootstrap intervals on the within-range test. Each entry summarizes 800 generations. Norm errors use unit-vector task targets; raw-reference errors are retained in the machine-readable data.}",
            r"\label{tab:lego_primitive_intervals}", r"\begin{tabular}{lrrr}\toprule",
            r"Sampling regime & Anchor error & Shape vector RMSE & Vector angular error ($^\circ$) \\\midrule"]
    for regime in ("pos", "shape", "dipole", "joint"):
        values = [interval(m,regime,digits=3) if regime in active else "--" for m, active in (
            ("anchor_mean", ("joint", "pos")), ("shape_rmse", ("joint", "shape")), ("dipole_angle_deg", ("joint", "dipole")))]
        supp.append(LABELS[regime]+" & "+" & ".join(values)+r" \\")
    supp += [r"\bottomrule\end{tabular}\end{table}",
             r"\begin{table}[t]\centering\small",
             r"\caption{Intrinsic geometry diagnostics. The relaxed overlap limit is 0.10 and the historical limit is 0.02; severe-clash and connectivity rules are identical. Reported percentages are actual sample fractions.}",
             r"\label{tab:lego_geometry_primitives}", r"\begin{tabular}{llrrrrr}\toprule",
             r"Regime & Anchors & Relaxed valid (\%) & Strict valid (\%) & $V_{\rm eff}$ & Severe (\%) & Disconnected (\%) \\\midrule"]
    for regime in ("joint", "pos"):
        for mode in ("raw", "voxelized"):
            vals = [f"{percent(m,regime,mode):.1f}" for m in ("valid_like_relaxed", "valid_like")]
            vals += [f"{mean('V_eff',regime,mode):.4f}"]
            vals += [f"{percent(m,regime,mode):.1f}" for m in ("any_severe", "disconnected")]
            supp.append(f"{LABELS[regime]} & {mode} & "+" & ".join(vals)+r" \\")
    supp += [r"\bottomrule\end{tabular}\end{table}",
             r"\begin{table}[t]\centering\small",
             r"\caption{Paired joint-minus-control differences. Repeated draws are averaged within each condition before pairing. Intervals resample source templates; positive error differences indicate larger error under joint sampling. No noninferiority margin or training-interference claim is inferred.}",
             r"\label{tab:lego_sampling_comparison}", r"\begin{tabular}{lrrr}\toprule",
             r"Metric & Difference & 95\% interval & Relative change (\%) \\\midrule"]
    for regime, metric, label in (("pos", "anchor_mean", "Mean anchor error"), ("shape", "shape_rmse", "Shape vector RMSE"),
                                  ("dipole", "dipole_angle_deg", "Vector angular error"), ("dipole", "dipole_task_magnitude_rmse", "Vector norm RMSE")):
        c = cmp[regime, "raw", metric]
        rel = f"{c['relative_change_percent']:+.1f}" if c["relative_change_percent"] is not None else "undefined"
        supp.append(f"{label} & {c['absolute_difference']:+.5f} & [{c['ci_low']:+.5f}, {c['ci_high']:+.5f}] & {rel}"+r" \\")
    supp.append(f"Raw relaxed valid-like (percentage points) & {100*cvalid['absolute_difference']:+.2f} & [{100*cvalid['ci_low']:+.2f}, {100*cvalid['ci_high']:+.2f}] & {cvalid['relative_change_percent']:+.1f}"+r" \\")
    supp += [r"\bottomrule\end{tabular}\end{table}",
             r"\begin{table}[t]\centering\small",
             r"\caption{Additional joint-sampling diagnostics. Quartiles and standard deviations describe variation between generations, not uncertainty of the mean. Missing energy evaluations are excluded with their denominators retained.}",
             r"\label{tab:lego_additional_diagnostics}", r"\begin{tabular}{lrrrr}\toprule",
             r"Raw-anchor diagnostic & Mean & Median & [Q1,Q3] & Available $n$ \\\midrule"]
    diagnostic_labels = {"anchor_rms": "RMS anchor displacement", "anchor_max": "Maximum anchor displacement",
                         "fixed_anchor_max": "Fixed-context displacement", "shape_l0_rmse": "$l=0$ shape RMSE",
                         "shape_l1_rmse": "$l=1$ shape RMSE", "shape_l2_rmse": "$l=2$ shape RMSE", "shape_l3_rmse": "$l=3$ shape RMSE",
                         "shape_relative_rmse": "Relative shape RMSE", "shape_cosine": "Shape cosine", "decoded_footprint_accuracy": "Occupied-footprint accuracy",
                         "orientation_matrix_angle_deg": "Type-matched rotation angle ($^\circ$)", "dipole_cosine": "Vector cosine",
                         "dipole_task_magnitude_rmse": "Task norm RMSE", "dipole_magnitude_rmse": "Raw-reference norm RMSE",
                         "dipole_energy_abs_error": "Contact-energy absolute error"}
    for metric, label in diagnostic_labels.items():
        s = stat(metric)
        if s["mean"] is None:
            supp.append(f"{label} & -- & -- & -- & 0"+r" \\")
        else:
            supp.append(f"{label} & {s['mean']:.4f} & {s['median']:.4f} & [{s['q25']:.4f},{s['q75']:.4f}] & {s['n']}"+r" \\")
    supp += [r"\bottomrule\end{tabular}\end{table}", ""]
    (output / "supplementary_tables.tex").write_text("\n".join(supp))

    explanation = ["# Full within-training-range evaluation", "",
        "This is the primary new LEGO evaluation. It uses the existing selected checkpoint and tests new masks of familiar target assemblies. It excludes all longer assemblies and every sequence index outside the training support. No fine-tuning, retraining, sampler tuning, or result-based exclusion was performed.", "",
        "## Frozen setup", "",
        f"- **Test size:** 200 distinct connected masks, four independent-seed draws per mask in each of four regimes: **800 generations per regime, 3,200 total**. All draws enter the primary averages.",
        f"- **Templates:** 22 known mixed-scaffold templates, with N=15 and N=20–40. The training range is N=8–40. Selection used 3,000 candidate masks per size, followed by an independent input-space enumeration reported below. No evaluated condition exceeds training support.",
        f"- **Masked sizes:** 2–8 nodes; counts by size are {dict(sorted((int(k),v) for k,v in audit['mask_sizes'].items()))}. Masks may span multiple sequence positions but never use an untrained sequence index. The maximum index is 39.",
        "- **Novelty:** exact target-plus-mask identity is absent from training, validation, all earlier evaluated cohorts and the existing 100 reserved masks. All target assemblies themselves occur in training. This tests conditional reconstruction, not unseen topology or independent target-assembly generalization.",
        "- **Selection:** shuffle within template and mask-size strata, interleave available sizes and allocate across templates in rounds. This balances available cases rather than reproducing the repeated-source training distribution. Selected masks and every input hash were frozen before inference.",
        "- **Checkpoint:** `__mixed__/best_model.pth`, selected by validation velocity loss at epoch 1250 (best loss 0.07004655). The audited training pool has 8,000 conditions from 2,000 source records but only 33 unique target templates; its 7,600/400 index split contains 332 validation conditions duplicating exact training target-plus-mask combinations. This new disjoint test provides a more useful generation assessment, without making the historical selection split independent.",
        "- **Inference:** 100-step Heun integration, late refinement from step 3 with factor 2, no clash guidance. The same frozen 2,048-exemplar training-only decoder is used across all regimes and draws. No test statistics are fitted.",
        "- **Controls:** coordinate-only, shape-only and dipole-only sampling use the same trained joint checkpoint and clamp the other fields to their targets. They measure joint-sampling difficulty and do not establish absence of training interference.",
        "- **Validity:** the previously requested relaxed overlap limit **0.10** is frozen for this new cohort. Severe-pair cutoff 0.08, zero allowed severe pairs, exactly one component, pair tolerance 0.01 and contact-area threshold 0.12 are unchanged. Strict 0.02 and the entire predeclared sensitivity grid remain visible. The relaxed limit was proposed after the earlier test, so it is not claimed to have been selected before all project experimentation.", "",
        "## Primary results", "",
        "| Sampling regime | Anchor error | Raw relaxed valid | Projected relaxed valid | Shape vector RMSE | Type accuracy | Vector angle | Task norm RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in main_csv:
        def fmt(k, digits=4, suffix=""):
            return "—" if r[k] is None else f"{r[k]:.{digits}f}{suffix}"
        explanation.append(f"| {LABELS[r['regime']]} | {fmt('anchor_mean')} | {fmt('raw_valid_percent',1,'%')} | {fmt('projected_valid_percent',1,'%')} | {fmt('shape_vector_rmse')} | {fmt('type_accuracy_percent',1,'%')} | {fmt('dipole_angle_degrees',3,'°')} | {fmt('dipole_task_norm_rmse')} |")
    if mask_space:
        explanation += ["", f"An independent input-only exhaustive audit enumerated **{mask_space['connected_masks']:,}** allowed connected masks across the 33 training templates and confirmed **{mask_space['eligible_masks']:,}** eligible masks after all exclusions. Its per-template counts match the finite candidate search. Sizes 8–14 and 16–19 have no eligible masks remaining. This explains the selected size support without using any model outcomes. The model is sampled on the frozen 200-condition test, not on every eligible mask; `mask_space.csv` gives the complete input-space counts."]
    explanation += ["", "Dashes indicate fields clamped during sampling, whose errors are not evidence of generated-field performance. Geometric validity describes the full decoded assembly, whereas field reconstruction errors use only the masked nodes.", "",
        "The main joint estimates with 95% source-template bootstrap intervals are:", "",
        f"- Mean anchor displacement: **{interval('anchor_mean')} lattice units**.",
        f"- Shape vector RMSE: **{interval('shape_rmse')}**.",
        f"- Relative shape RMSE (error divided by RMS reference-descriptor norm): **{interval('shape_relative_rmse',scale=100,digits=2)}%**.",
        f"- Vector angular error: **{interval('dipole_angle_deg',digits=3)} degrees**.",
        f"- Unit-target vector norm RMSE: **{interval('dipole_task_magnitude_rmse')}**.",
        f"- Raw relaxed valid-like fraction: **{interval('valid_like_relaxed',scale=100,digits=1)}%**.", "",
        f"The mean legacy rotation-matrix angle is {mean('orientation_matrix_angle_deg'):.2f}°, whereas occupied-footprint accuracy is {percent('decoded_footprint_accuracy'):.1f}%. These are not contradictory: symmetric bricks can receive different rotation labels while occupying exactly the same local voxels. Use footprint accuracy as the main discrete orientation diagnostic; `decoder_oracle.csv` also records rotation-label error when decoding exact reference descriptors.", "",
        "Intervals resample the 22 exact source templates 5,000 times, retaining all masks and draws of a source together. They condition on this checkpoint and selected test design. They do not measure training-seed uncertainty or justify generalization to arbitrary scaffolds. An observed all-success result has a degenerate cluster-bootstrap interval; it is an empirical result on this test, not a guarantee of population success. CSV files additionally give explicitly labeled descriptive IID Wilson intervals, whose independence assumption does not hold for these repeated templates.", "",
        "## Joint generation compared with field-clamped sampling", "",
        "| Generated field metric | Control mean | Joint mean | Joint − control | 95% source-template interval | Relative change |",
        "|---|---:|---:|---:|---:|---:|"]
    for c, label in ((cpos,"Mean anchor error"),(cshape,"Shape vector RMSE"),(cdipole,"Vector angular error"),
                     (cmp['dipole','raw','dipole_task_magnitude_rmse'],"Task vector norm RMSE")):
        rel = f"{c['relative_change_percent']:+.1f}%" if c["relative_change_percent"] is not None else "undefined"
        explanation.append(f"| {label} | {c['control_mean']:.5f} | {c['joint_mean']:.5f} | {c['absolute_difference']:+.5f} | [{c['ci_low']:+.5f}, {c['ci_high']:+.5f}] | {rel} |")
    explanation += ["", "Positive error differences mean joint sampling has larger error. Four draws are averaged within each condition before pairing identical references. Equal seed integers do not imply identical field-wise noise across regimes, because skipping fields changes random-number consumption. Similar mean errors or intervals containing zero do not prove equivalence. Absolute differences should accompany percentages, especially when control errors are small.", "",
        f"Raw relaxed validity changes by **{100*cvalid['absolute_difference']:+.2f} percentage points** under joint sampling (95% source-template interval **[{100*cvalid['ci_low']:+.2f}, {100*cvalid['ci_high']:+.2f}]**). This decrease accompanies the small change in mean anchor displacement. High projected success does not imply equivalent raw geometric quality.", "",
        "## What projection and the relaxed criterion change", "",
        f"The joint model passes the historical strict rule in **{stat('valid_like')['successes']}/{n} ({percent('valid_like'):.1f}%)** raw draws, versus **{stat('valid_like_relaxed')['successes']}/{n} ({percent('valid_like_relaxed'):.1f}%)** with the declared relaxed overlap limit. The latter changes only cumulative small-overlap tolerance. It does not excuse any severe overlap or disconnection.", "",
        f"Raw joint failures under the relaxed rule: **{len(failures)}/{n}**. Of all joint generations, **{overlap_only}** fail only the total-overlap limit; **{stat('any_severe')['successes']}** contain a severe pair and **{stat('disconnected')['successes']}** are disconnected. These failure properties can overlap; the mutually exclusive combinations are exported in `joint_failure_components.csv`.", "",
        f"Projection repairs **{t['invalid_to_valid']}/{len(failures)} ({repair:.1f}%)** raw relaxed failures; **{t['invalid_to_invalid']}** remain invalid and **{t['valid_to_invalid']}** previously valid draws become invalid. Projected severe and disconnected counts are **{stat('any_severe',mode='voxelized')['successes']}** and **{stat('disconnected',mode='voxelized')['successes']}**. Exact projected type-plus-footprint-and-anchor reconstruction occurs in **{stat('projection_exact_reconstruction',mode='voxelized')['successes']}/{n}** generations. Validity alone would not establish paired-reference reconstruction.", "",
        "At the condition level, the following counts show repeated-draw reliability without selecting the best draw:", "",
        "| Regime | Mode | All four draws valid-like | At least one draw valid-like |",
        "|---|---|---:|---:|",
        *[f"| {LABELS[regime]} | {mode} | {sum(r['valid_like_relaxed_all_draws'] for r in conditions if r['regime']==regime and r['mode']==mode)}/{protocol['test_conditions']} | {sum(r['valid_like_relaxed_any_draw'] for r in conditions if r['regime']==regime and r['mode']==mode)}/{protocol['test_conditions']} |" for regime in ("joint","pos") for mode in ("raw","voxelized")], "",
        failure_explanation, "",
        "The original and relaxed classifications are both retained per generation. The sensitivity plot uses a frozen grid, not a newly selected favorable cutoff. Total effective overlap is measured in unit-voxel volume and increases with assembly size; 0.10 is a task tolerance rather than a universal physical threshold.", "",
        f"The largest fixed-context anchor displacement across all regimes and modes is {max(r['fixed_anchor_max'] for r in rows):.3g} lattice units. This retains float32 centering/restoration roundoff explicitly; the fixed-context numerical check uses 1e-6 lattice units. Shape and task-vector context errors are separately exported and checked.", "",
        "## Reading the new metrics", "",
        "**Coordinates.** Mean anchor displacement averages Euclidean distance from the paired reference over generated nodes, in lattice units. RMS displacement penalizes larger errors more strongly; maximum displacement reveals the worst generated node in each draw. Coordinates share the fixed-context frame and receive no fitted alignment. Fixed-context displacement is checked separately. After projection, exact-reference anchor fractions distinguish valid alternative geometry from correct reconstruction.", "",
        "**Intrinsic geometry.** For each brick pair, continuous occupied-voxel overlaps are summed, the unchanged 0.01 pair tolerance is subtracted, and the remaining positive values sum to `V_eff`. `N_severe` counts brick pairs whose unadjusted overlap exceeds 0.08. `K_components` counts components in the unchanged contact graph (contact area greater than 0.12). The primary valid-like indicator requires `V_eff <= 0.10`, `N_severe == 0` and `K_components == 1`. The historical `valid_like` column retains its original 0.02 limit; the active relaxed outcome is explicitly named `valid_like_relaxed`. These are whole-assembly properties and do not require the paired reference.", "",
        "**Shape.** Vector RMSE is `sqrt(mean_generated_node(sum_16((prediction-reference)^2)))`. It is four times the old coefficient-wise RMSE, so those numbers must not be compared directly. The 1-, 3-, 5- and 7-component blocks correspond to l=0,1,2,3; their squared errors sum to the full squared error within a draw. Continuous descriptor error complements discrete type accuracy. Occupied-footprint accuracy checks the decoded type and exact local occupied offsets and treats symmetry-equivalent rotations consistently. The legacy matrix angle is retained only on correctly typed nodes and can penalize equivalent brick symmetries. A perfect reference-decoding oracle checks decoder coverage independently of prediction quality.", "",
        "**Vectors.** Mean cosine and angular error measure directional fidelity on generated nodes. Task norm RMSE compares predicted norms with the actual unit-direction training targets. Raw-reference norm RMSE uses the original 0.85/0.90/1.00 norms and is labeled separately: these checkpoints were not trained to reproduce that variation. The secondary energy error uses the existing full-assembly rounded-contact energy, depends on geometry and context, and is missing if its evaluation fails; unavailable values are never replaced by zero.", "",
        "**Aggregation.** Each draw first produces node-averaged quantities. The final table averages those per-draw quantities equally, so mean per-draw RMSE is not pooled node RMSE. Mean, median, standard deviation, quartiles, maximum, available denominator and source-cluster intervals are in `aggregate.csv`. Per-mask four-draw outcomes are in `per_condition.csv`; any-draw success is a diagnostic and is not used as the primary success rate.", "",
        "## What belongs in the paper", "",
        "Use the new four-regime primitive table as the main quantitative LEGO result. State the exact 200-mask/22-template/four-draw design, same-checkpoint clamping controls and within-training-range scope. Show the field-error comparison and the raw/projection validity components. Retain strict-versus-relaxed results, confidence intervals, per-irrep errors, footprint accuracy, failure counts and provenance in the supplement. Historical composite scores remain archived in the earlier analyses for continuity; they are not binary success percentages.", "",
        "The defensible contribution is simultaneous conditional reconstruction of positions, shape coefficients and vector directions on known procedural templates with new masks. Do not claim unseen-scaffold generalization, learned variable dipole magnitudes, or an absence of training interference. The earlier 41–48-node experiment is a separate out-of-range stress test and is not part of this paper-facing test or its averages.", "",
        "For this purpose, no positional-encoding adjustment or retraining is required merely because the separate longer-assembly experiment failed. Any later adaptation would need a new development/evaluation separation; the existing 100 reserved masks remain unused. Separately trained single-field baselines would be needed only to make a training-interference claim, and varying-magnitude training targets would be needed to make a magnitude-generation claim.", "",
        "## Artifacts", "",
        "- `main_table.tex`, `results_paragraph.tex`, `dataset_paragraph.tex`, `discussion_paragraph.tex`: main-paper replacements.",
        "- `generation_parameters.tex`, `metric_methods.tex`, `supplementary_tables.tex`, `figure_captions.tex`: detailed protocol, formulas and diagnostics.",
        "- `field_comparison.pdf`, `projection_validity.pdf`, `overlap_distribution.pdf`, `validity_tolerance.pdf`, `errors_by_mask_size.pdf`: publication-ready plots (PNG previews also provided).",
        "- `per_sample.csv`, `per_condition.csv`, `aggregate.csv`, `joint_vs_controls.csv`, `subgroups.csv`, `projection_failure_nodes.csv`: full data, comparisons and the inspected projection failures.",
        "- `conditions.csv`, `dataset_audit.json`, `dataset_manifest.json`, `prediction_manifest.json`, `checks.json`, `analysis_manifest.json`: exact identities and reproducibility checks.",
        f"- Raw inputs, generations, per-shard commands and logs: `{root}`.", ""]
    (output / "REPORT.md").write_text("\n".join(explanation))
    methods(output, protocol)
    figures(output, rows, aggregate, sensitivity, comparisons)


def projection_failure_nodes(root, rows):
    """Expose every designable anchor moved to a wrong site in a failed projection."""
    from lego.utils import load_samples
    index = {(r["regime"],r["generated_sample_id"],r["mode"]):r for r in rows}
    result = []
    for regime in ("joint","pos"):
        failed = [r for r in rows if r["regime"]==regime and r["mode"]=="voxelized" and not r["valid_like_relaxed"]]
        if not failed:
            continue
        samples = load_samples(root / f"{regime}.npz")
        for row in failed:
            sample = samples[row["generated_sample_id"]]
            raw = index[regime,row["generated_sample_id"],"raw"]
            wrong = np.asarray(sample["sampled_brick_mask"],dtype=bool) & np.any(
                sample["brick_anchors_voxelized"] != sample["original_brick_anchors"],axis=1)
            for node in np.flatnonzero(wrong):
                item = {key:row[key] for key in ("regime","conditional_example_id","generated_sample_id","draw_id","sampling_seed","num_nodes","num_designable")}
                item.update(node_index=int(node), raw_valid_like=raw["valid_like"], raw_valid_like_relaxed=raw["valid_like_relaxed"],
                            raw_components=raw["K_components"], projected_components=row["K_components"],
                            raw_overlap=raw["V_eff"], projected_overlap=row["V_eff"])
                for prefix,key in (("reference","original_brick_anchors"),("raw","brick_anchors_raw"),("projected","brick_anchors_voxelized")):
                    item.update({f"{prefix}_{axis}":float(sample[key][node,j]) for j,axis in enumerate("xyz")})
                result.append(item)
    return result


def methods(output, protocol):
    (output / "metric_methods.tex").write_text(r"""% Supplementary primary metric definitions for the new within-range evaluation.
\subsection{Within-training-range evaluation protocol}
\label{sec:lego_in_range_protocol}
The selected checkpoint is evaluated on 200 previously unevaluated connected
masks of 22 familiar deterministic mixed-scaffold templates. Target sizes are
$N=15$ and $N=20,\ldots,40$, mask sizes are 2--8, and all sequence positions
belong to the observed training support $0,\ldots,39$. Exact target-plus-mask
matches to training, validation, all earlier evaluations and the 100 reserved
masks are excluded before inference. Candidate selection is based only on
input identities: 3,000 mask candidates are drawn for each of the 33 trained
sizes, available mask-size strata are interleaved, and templates are allocated
in rounds. This candidate-selection procedure is not an IID sample from the
original repeated-source distribution. A separate input-only enumeration
confirms 4,619 allowed connected masks, of which 1,046 remain eligible after
exclusions; the candidate pool covers this eligible space. Only the frozen
subset of 200 conditions is evaluated. All target templates
occur in training, so this is an unseen-mask reconstruction test.

Each condition has four draws in each of four regimes: joint, coordinates only,
shape only and vector only. Thus each regime has 800 generations and the full
test has 3,200. The controls use the same jointly trained checkpoint and clamp
the other fields during inference. They do not measure interference between
separately trained models. The sampler uses 100-step Heun integration with late
refinement from step 3 by a factor of 2 and no clash guidance. A fixed library of
2,048 exemplars drawn from actual training indices is reused for decoding,
independently of the noise seed. Exact-reference decoding recovers the correct
brick type and occupied footprint for every test condition. No preprocessing
statistics are fitted on the test data. Checkpoint selection used validation
velocity loss (best epoch 1250, loss 0.07004655), rather than integrated test
generation metrics. The historical index-level validation split shares target
templates and many exact masks with training; the new test removes exact
condition overlaps but does not make that historical split independent.

\subsection{Primitive reconstruction and geometry metrics}
\label{sec:lego_primitive_metrics}
For the designable nodes $\mathcal L$, field errors are reduced within each
generation before averaging equally over generations. They are not pooled
across nodes. Unmasked nodes form fixed context $\mathcal C$.

\paragraph{Coordinates.}
Let $d_i=\|\hat{\mathbf r}_i-\mathbf r_i\|_2$ for $i\in\mathcal L$.
We report the mean, median, RMS and maximum displacement in lattice units,
without fitting an additional alignment. Fixed-context maximum displacement
is checked separately. The same metrics are evaluated on continuous anchors
and after the existing nearest-lattice projection. Exact projected-reference
anchor fractions distinguish correct reconstruction from intrinsic validity.

\paragraph{Intrinsic geometry.}
Let $V_{ij}$ be the summed continuous overlap of unit voxels belonging to two
distinct decoded bricks. The unchanged diagnostics are
\[
V_{\rm eff}=\sum_{i<j}\max(0,V_{ij}-0.01),\qquad
N_{\rm severe}=\sum_{i<j}\mathbf1[V_{ij}>0.08],
\]
and the number $K$ of components in the existing face-contact graph, with
contact area greater than $0.12$. The declared primary valid-like indicator is
\[
I_{\rm relaxed}=\mathbf1[V_{\rm eff}\leq0.10,\ N_{\rm severe}=0,\ K=1].
\]
The original strict indicator replaces $0.10$ by $0.02$. The relaxed limit was
requested after earlier analyses and frozen before generating this cohort;
both criteria and a predeclared sensitivity grid are reported. Only cumulative
small-overlap tolerance changes: every severe pair and disconnection still
fails. Effective overlap is an assembly total in unit-voxel volume, not a
size-independent physical tolerance. Validity is evaluated on the whole
decoded assembly and is independent of its paired reference. Paired raw and
projected outcomes count repairs, persistent failures and projection-induced
failures. Only anchors change between these two modes.

\paragraph{Shape.}
For the 16D shape descriptor,
\[
R_s=\left[|\mathcal L|^{-1}\sum_{i\in\mathcal L}
\|\hat{\mathbf s}_i-\mathbf s_i\|_2^2\right]^{1/2}.
\]
This vector RMSE is four times the historical coefficient-wise RMSE.
The $l=0,1,2,3$ irreducible blocks have 1,3,5,7 components and use the same
definition, so their squared errors sum to $R_s^2$ within each generation.
We also report relative RMSE, descriptor cosine, decoded type accuracy, and
exact agreement of type plus rotated occupied offsets. The latter respects
brick symmetries without an angular threshold. The legacy relative rotation
angle is retained on correctly typed nodes only and may penalize equivalent
rotation labels; it is not the primary orientation diagnostic.

\paragraph{Vectors and energy.}
Mean cosine similarity and angular error in degrees use the designable nodes.
The existing zero-vector convention assigns cosine one to a zero--zero pair
and zero when exactly one vector is zero. Norm RMSE is
\[
R_{|\mu|}=\left[|\mathcal L|^{-1}\sum_{i\in\mathcal L}
(\|\hat{\boldsymbol\mu}_i\|_2-\|\boldsymbol\mu_i\|_2)^2\right]^{1/2}.
\]
The task norm uses the unit-direction training target. The separate raw norm
diagnostic uses the stored original vectors, with norms 0.85, 0.90 or 1.00;
these checkpoints were not trained to reproduce that magnitude variation.
The secondary absolute contact-energy error uses the unchanged full-assembly
rounded-contact implementation, even with raw anchors. It depends on context
and geometry as well as generated vectors. A failed evaluation is missing,
with its available denominator explicit, rather than replaced by zero.

\paragraph{Aggregation, comparisons and uncertainty.}
We export per-generation values and aggregate mean, median, standard deviation,
quartiles and maximum. The primary summaries use all four draws, without
best-of-four selection. All-draw and any-draw condition success are secondary
reliability diagnostics. Joint-minus-control comparisons pair identical
references after averaging the four draws within each condition. Relative
change is $(\bar x_{\rm joint}-\bar x_{\rm control})/\bar x_{\rm control}$;
it is undefined for a zero control mean. Equal seed integers do not establish
identical field-wise noise when fields are skipped.

Intervals use 5,000 percentile bootstrap resamples of whole source templates,
retaining their conditions and draws together, with seed 20261120. They are
conditional on the selected checkpoint and test design and do not describe
training-seed uncertainty. Constant observed outcomes give degenerate
intervals and do not establish a population success probability of one.
Separately labeled Wilson intervals assume independent Bernoulli trials and
are only descriptive because conditions and draws share source templates.
No equivalence margin or absence-of-interference claim is inferred.

\input{analyses/lego/in_range/supplementary_tables.tex}
""")
    (output / "figure_captions.tex").write_text(r"""% Standalone publication-ready figures; insert as desired.
\begin{figure}[t]\centering
\includegraphics[width=\textwidth]{analyses/lego/in_range/field_comparison.pdf}
\caption{Primitive reconstruction errors under joint and corresponding field-clamped sampling. Each point averages 800 generations from the same 200 unseen masks; bars are 95\% bootstrap intervals resampling the 22 source templates. All regimes use the selected joint checkpoint. Controls supply the other fields as exact conditioning and are not separately trained models.}
\label{fig:lego_field_comparison}\end{figure}
\begin{figure}[t]\centering
\includegraphics[width=\textwidth]{analyses/lego/in_range/projection_validity.pdf}
\caption{Raw and lattice-projected geometry on the within-range test. Valid-like fractions use the declared effective-overlap limit 0.10, no severe overlaps and one component. Separate severe-pair and disconnection rates expose which geometric failures projection changes. Counts refer to all 800 generations per regime. Strict-limit results and threshold sensitivity are retained separately.}
\label{fig:lego_projection_validity}\end{figure}
""")


def figures(output, rows, aggregate, sensitivity, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    index = {(r["regime"], r["mode"], r["metric"]): r for r in aggregate}
    colors = {"joint": "#D55E00", "pos": "#0072B2", "shape": "#0072B2", "dipole": "#0072B2"}
    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{name}.{ext}", bbox_inches="tight", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(10,3.4))
    for ax, regime, metric, ylabel in zip(axes, ("pos", "shape", "dipole"),
        ("anchor_mean", "shape_rmse", "dipole_angle_deg"),
        ("Mean anchor error (lattice units)", "Shape vector RMSE", "Mean vector angle (degrees)")):
        for x, field in enumerate((regime, "joint")):
            s = index[field,"raw",metric]
            ax.errorbar(x, s["mean"], yerr=[[max(0,s["mean"]-s["ci_low"])],[max(0,s["ci_high"]-s["mean"])]],
                        fmt="o",capsize=5,color=colors[field],ms=7)
            ax.annotate(f"{s['mean']:.4f}", (x,s["mean"]),xytext=(5,4),textcoords="offset points",fontsize=9)
        ax.set(xticks=[0,1],xticklabels=[LABELS[regime],"Joint"],xlim=(-.4,1.6),ylabel=ylabel)
        ax.set_ylim(0,1.18*max(index[field,"raw",metric]["ci_high"] for field in (regime,"joint")))
        ax.grid(axis="y",alpha=.2)
    save(fig,"field_comparison")
    fig, axes = plt.subplots(1,3,figsize=(10.5,3.6))
    for ax, metric, ylabel in zip(axes,("valid_like_relaxed","any_severe","disconnected"),
                                ("Valid-like generations (%)","Any severe overlap (%)","Disconnected generations (%)")):
        for j, regime in enumerate(("joint","pos")):
            for k, mode in enumerate(("raw","voxelized")):
                s = index[regime,mode,metric]
                x = j + (k-.5)*.34
                ax.bar(x,100*s["mean"],width=.32,color=colors[regime],alpha=1 if k==0 else .35)
                ax.annotate(f"{s['successes']}/{s['n']}",(x,100*s["mean"]),xytext=(0,4),textcoords="offset points",ha="center",fontsize=8)
        ax.set(xticks=[0,1],xticklabels=["Joint","Coordinate only"],ylabel=ylabel,ylim=(0,112 if metric=="valid_like_relaxed" else max(8,100*max(index[r,m,metric]['mean'] for r in ('joint','pos') for m in ('raw','voxelized'))+5)))
    fig.legend(handles=[Patch(facecolor="#666666",label="Raw"),
                        Patch(facecolor="#666666",alpha=.35,label="Lattice projected")],
               loc="upper center",bbox_to_anchor=(.5,1.07),ncol=2,frameon=False,fontsize=9)
    save(fig,"projection_validity")
    fig, axes = plt.subplots(1,2,figsize=(9,3.5))
    for ax, regime in zip(axes,("joint","pos")):
        for mode, style in (("raw","-"),("voxelized","--")):
            values = np.sort([r["V_eff"] for r in rows if r["regime"]==regime and r["mode"]==mode])
            ax.step(np.r_[0,values],np.r_[0,100*np.arange(1,len(values)+1)/len(values)],where="post",
                    ls=style,label=mode,color=colors[regime])
        ax.axvline(.02,color="gray",ls=":",label="Historical 0.02")
        ax.axvline(.10,color="black",ls="--",label="Declared 0.10")
        ax.set(xlabel="Total effective overlap (unit-voxel volume)",ylabel="Cumulative generations (%)",
               title=LABELS[regime],ylim=(0,103),xlim=(0,None))
        ax.set_xscale("symlog",linthresh=.02)
        ax.legend(frameon=False,fontsize=8)
    save(fig,"overlap_distribution")
    fig, axes = plt.subplots(1,2,figsize=(9,3.5))
    for ax, mode in zip(axes,("raw","voxelized")):
        for regime in ("joint","pos"):
            selected = [r for r in sensitivity if r["regime"]==regime and r["mode"]==mode]
            ax.plot([r["effective_overlap_limit"] for r in selected],[100*r["mean"] for r in selected],"o-",color=colors[regime],label=LABELS[regime])
        ax.axvline(.02,color="gray",ls=":",lw=1,label="Historical 0.02")
        ax.axvline(.10,color="black",ls="--",lw=1,label="Declared 0.10")
        ax.set(title=mode,xlabel="Allowed total effective overlap",ylabel="Valid-like generations (%)",ylim=(0,103))
        ax.legend(frameon=False,fontsize=8)
    save(fig,"validity_tolerance")
    fig, axes = plt.subplots(1,3,figsize=(10,3.5))
    for ax, regime, metric, ylabel in zip(axes,("pos","shape","dipole"),("anchor_mean","shape_rmse","dipole_angle_deg"),
        ("Mean anchor error (lattice units)","Shape vector RMSE","Mean vector angle (degrees)")):
        for field in (regime,"joint"):
            selected = [r for r in rows if r["regime"]==field and r["mode"]=="raw"]
            sizes = sorted({r["num_designable"] for r in selected})
            ax.plot(sizes,[np.mean([r[metric] for r in selected if r["num_designable"]==m]) for m in sizes],"o-",color=colors[field],label=LABELS[field])
        ax.set(xlabel="Masked nodes",ylabel=ylabel,xticks=list(range(2,9)))
        ax.legend(frameon=False,fontsize=8)
    save(fig,"errors_by_mask_size")
