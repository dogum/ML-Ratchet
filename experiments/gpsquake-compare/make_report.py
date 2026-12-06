"""Format and cross-check all markdown tables from results/exam_results.json."""
from __future__ import annotations

import json
import cmp_paths as P


def main() -> None:
    d = json.loads(P.results("exam_results.json").read_text(encoding="utf-8"))
    em = d["exam_metrics"]
    pb = d["paired_vs_gp_v1"]
    ms = d["ms_per_station"]
    pre = d["preexam_summary"]

    order = [
        ("gp_v1", "Physics-GP + Sparse GP (v1.0 control)", "0 (sim)"),
        ("gp_pure", "Physics-GP alone (r5_utc_qp)", "0 (sim)"),
        ("gp_plus_gbdt", "Physics-GP + GBDT (3-seed)", "0 (sim)"),
        ("gp_plus_mlp", "Physics-GP + Residual MLP (3-seed)", "0 (sim)"),
        ("gbdt_classical", "GP-free GBDT on 38 classical feat", "0 (sim)"),
        ("cnn1d_raw", "GP-free 1-D Dilated ResNet CNN", "0 (sim)"),
        ("dial_real_only_classical", "Dial Stop 6: Real-only classical", "71 dev"),
        ("dial_sim_pretrain_dev_ft", "Dial Stop 5: Sim-GP + dev fine-tune", "71 dev"),
        ("bevis_brown_wls", "Bevis & Brown (2014) WLS + BIC", "classical"),
        ("pre_post_median", "15-day pre/post median detector", "classical"),
        ("dumb_zero", "Always seasonal / zero slip", "dumb"),
    ]

    print("## Headline Exam Leaderboard (N = 258 real stations)\n")
    print("| Arm | Labels | Macro-F1 (vs v1.0) | Brier | All-EQ H MAE (vs v1.0) | All-EQ Med | Noto MAE | Kam MAE | ETS Recall | EQ Recall | Quiet FAR | ms/sta |")
    print("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, label, lbl_src in order:
        r = em[k]
        if k == "gp_v1":
            f1_s = f"**{r['macro_f1']:.3f}** (ref)"
            eq_s = f"**{r['eq_horiz_vec_mae_mm']:.2f}** (ref)"
        else:
            pf1 = pb[k]["macro_f1"]
            peq = pb[k]["eq_horiz_vec_mae_mm"]
            f1_s = f"{r['macro_f1']:.3f} ({pf1['diff']:+.3f} {pf1['verdict']})"
            eq_s = f"{r['eq_horiz_vec_mae_mm']:.2f} ({peq['diff']:+.2f} {peq['verdict']})"
        print(
            f"| {label} | {lbl_src} | {f1_s} | {r['brier']:.4f} | {eq_s} | {r['eq_horiz_vec_med_mm']:.2f} | "
            f"{r['strata']['noto_2024']['horiz_vec_mae_mm']:.2f} | {r['strata']['kamchatka_2025']['horiz_vec_mae_mm']:.2f} | "
            f"{r['sse_recall']:.3f} | {r['eq_recall']:.3f} | {r['seas_far']:.3f} | {ms[k]:.1f} |"
        )

    print("\n## Paired 95% Bootstrap CIs (arm - gp_v1, 10,000 station resamples)\n")
    print("| Arm | Δ Macro-F1 [95% CI] | Δ Brier [95% CI] | Δ All-EQ H MAE (mm) | Δ Noto MAE | Δ ETS Recall | Δ EQ Recall | Δ Quiet FAR |")
    print("|---|---|---|---|---|---|---|---|")
    for k, label, _ in order:
        if k == "gp_v1":
            continue
        p = pb[k]
        def _fmt(key, dec=3):
            x = p[key]
            return f"{x['diff']:+.{dec}f} [{x['ci95'][0]:+.{dec}f}, {x['ci95'][1]:+.{dec}f}] **{x['verdict']}**"
        print(
            f"| {label} | {_fmt('macro_f1', 3)} | {_fmt('brier', 4)} | {_fmt('eq_horiz_vec_mae_mm', 2)} | "
            f"{_fmt('noto_horiz_mae_mm', 2)} | {_fmt('sse_recall', 3)} | {_fmt('eq_recall', 3)} | {_fmt('seas_far', 3)} |"
        )

    print("\n## Mondrian Conformal Coverage on Exam Earthquakes (nominal 68.3%)\n")
    print("| Method | Pooled Cov | Noto Cov (hw mm) | Kamchatka Cov (hw mm) | Worst Under-Cov Gap | Mean HW (mm) |")
    print("|---|---:|---|---|---:|---:|")
    for mname, mres in d["conformal_exam"]["methods"].items():
        be = mres["by_event"]
        pn = mres["per_event_enu"]["noto_2024"]
        pk = mres["per_event_enu"]["kamchatka_2025"]
        print(
            f"| {mname} | {be['pooled_coverage']*100:.1f}% | {pn['cov_pooled']*100:.1f}% ({pn['mean_hw_mm']:.2f}) | "
            f"{pk['cov_pooled']*100:.1f}% ({pk['mean_hw_mm']:.2f}) | {be['worst_under_gap']*100:.1f} pp | {be['mean_halfwidth']:.2f} |"
        )

    print("\n## Pre-Exam TreeSHAP Top Feature Groups (Dev Real vs Val2 Sim)\n")
    for model_key in ("gp_plus_gbdt", "gbdt_classical"):
        ts = pre["treeshap_dev"][model_key]
        print(f"### {model_key} (max Shapley efficiency error: {ts['max_efficiency_error']:.2e})\n")
        for cls_name in ("earthquake", "slow_slip", "seasonal"):
            print(f"**Class: {cls_name}**")
            for row in ts["by_class"][cls_name]["grouped"][:5]:
                print(f"- {row['group']}: dev |SHAP|={row['dev_mean_abs_shap']:.3f} ({row['dev_share']*100:.1f}%), val2={row['val2_mean_abs_shap']:.3f}")
        print()


if __name__ == "__main__":
    main()
