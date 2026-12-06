"""Build the site page for the GPSQuake bake-off from its one exam run.

Every number on the page comes from results/exam_results.json (and, for the twice-opened exam note, from
models/gpsquake/training/logs/exam.json). Writes site/public/experiments/gpsquake-compare/index.html.

    python experiments/gpsquake-compare/build_page.py
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "site" / "public" / "experiments" / "gpsquake-compare" / "index.html"
R = json.loads((HERE / "results" / "exam_results.json").read_text(encoding="utf-8"))

ARMS = [  # id, short name, family note, real labels
    ("gp_v1", "GPSQuake v1.0", "physics GP + 48-point sparse-GP readout", 0),
    ("gp_plus_mlp", "GP + MLP readout", "same GP statistics, residual MLP", 0),
    ("gp_pure", "GP alone", "63 kernel parameters, no learned readout", 0),
    ("gp_plus_gbdt", "GP + trees", "same GP statistics, gradient-boosted trees", 0),
    ("gbdt_classical", "Trees, no GP", "38 classical features (trajectory fits, medians)", 0),
    ("cnn1d_raw", "1-D CNN, no GP", "dilated ResNet on the raw 426-day record", 0),
    ("dial_sim_pretrain_dev_ft", "GPSQuake + dev fine-tune", "linear residual fitted on 71 dev labels", 71),
    ("dial_real_only_classical", "Real labels only", "trees on 71 dev labels, no simulation", 71),
]
BASE = [("bevis_brown_wls", "Trajectory fit (Bevis & Brown)"), ("pre_post_median", "15-day median step"),
        ("dumb_zero", "Always quiet")]
COLORS = {"gp_v1": "var(--accent)", "gp_plus_mlp": "#3b82a6", "gp_pure": "#8a6d3b", "gp_plus_gbdt": "#7a5cc4",
          "gbdt_classical": "#2f8f5b", "cnn1d_raw": "#c2453a", "dial_sim_pretrain_dev_ft": "#5e6b78",
          "dial_real_only_classical": "#b0679a"}
E = R["exam_metrics"]
P = R["paired_vs_gp_v1"]
PRE = R["preexam_summary"]
esc = html.escape


def f(v, d=3):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def tag(verdict):
    if verdict is None:
        return ""
    cls = {"win": "w", "loss": "l"}.get(verdict, "t")
    return f' <span class="tag {cls}">{verdict}</span>'


def cell(arm, key, d, unit=""):
    p = P.get(arm, {}).get(key) if arm != "gp_v1" else None
    return f"{f(E[arm][key], d)}{unit}{tag(p['verdict']) if p else ''}"


def noto(arm):
    v = E[arm]["strata"]["noto_2024"]["horiz_vec_mae_mm"]
    p = P.get(arm, {}).get("noto_horiz_mae_mm") if arm != "gp_v1" else None
    return f"{v:.2f} mm{tag(p['verdict']) if p else ''}"


# ---------- 1. leaderboard ----------
rows = []
for arm, name, note, labels in ARMS + [(b, n, "classical baseline", "—") for b, n in BASE]:
    m = E[arm]
    cls = ' class="me"' if arm == "gp_v1" else (' class="base"' if labels == "—" else "")
    rows.append(
        f"<tr{cls}><td><b>{esc(name)}</b><small>{esc(note)}</small></td><td>{labels}</td>"
        f"<td>{cell(arm, 'macro_f1', 3)}</td><td>{cell(arm, 'brier', 4)}</td>"
        f"<td>{cell(arm, 'eq_horiz_vec_mae_mm', 2, ' mm')}</td><td>{noto(arm)}</td>"
        f"<td>{cell(arm, 'sse_recall', 3)}</td><td>{cell(arm, 'eq_recall', 3)}</td><td>{cell(arm, 'seas_far', 3)}</td>"
        f"<td>{f(R['ms_per_station'][arm], 1)}</td></tr>")
LEADER = "\n".join(rows)

# ---------- 2. paired differences ----------
KEYS = [("macro_f1", "Macro-F1", 3), ("brier", "Brier", 4), ("eq_horiz_vec_mae_mm", "Quake error (mm)", 2),
        ("sse_recall", "Slow-slip recall", 3), ("eq_recall", "Quake recall", 3), ("seas_far", "Quiet false alarms", 3)]
prow = []
for arm, name, _, _ in ARMS[1:]:
    cells = []
    for k, _, d in KEYS:
        p = P[arm][k]
        lo, hi = p["ci95"]
        cells.append(f"<td>{p['diff']:+.{d}f}<small>[{lo:+.{d}f}, {hi:+.{d}f}]</small>{tag(p['verdict'])}</td>")
    prow.append(f"<tr><td><b>{esc(name)}</b></td>{''.join(cells)}</tr>")
PAIRED_HEAD = "".join(f"<th>{esc(n)}</th>" for _, n, _ in KEYS)
PAIRED = "\n".join(prow)

# ---------- 3. slope chart: macro-F1 on simulations -> real dev -> real exam ----------
W, H, L, Rr, T, B = 720, 330, 70, 210, 22, 34
xs = [L, L + (W - L - Rr) / 2, W - Rr]
lo, hi = 0.60, 1.00
ys = lambda v: T + (H - T - B) * (1 - (min(hi, max(lo, v)) - lo) / (hi - lo))
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Macro-F1 on simulated validation, real dev and the real exam for each arm">']
for t in (0.6, 0.7, 0.8, 0.9, 1.0):
    svg.append(f'<line class="g" x1="{L}" x2="{W - Rr}" y1="{ys(t):.1f}" y2="{ys(t):.1f}"/><text class="ax" x="{L - 8}" y="{ys(t) + 3:.1f}" text-anchor="end">{t:.1f}</text>')
for x, lab in zip(xs, ["simulated val2", "real dev (71)", "real exam (258)"]):
    svg.append(f'<text class="ax" x="{x}" y="{H - 10}" text-anchor="middle">{lab}</text>')
labels_y = []
for arm, name, _, labels in ARMS:
    v = [PRE["arms"][arm]["val2"]["macro_f1"], PRE["arms"][arm]["dev"]["macro_f1"], E[arm]["macro_f1"]]
    c = COLORS[arm]
    w = 3 if arm in ("gp_v1", "gp_plus_gbdt", "cnn1d_raw") else 1.4
    op = 1 if arm in ("gp_v1", "gp_plus_gbdt", "cnn1d_raw") else 0.55
    dash = ' stroke-dasharray="4 3"' if labels else ""
    pts = " ".join(f"{x:.1f},{ys(y):.1f}" for x, y in zip(xs, v))
    svg.append(f'<polyline fill="none" stroke="{c}" stroke-width="{w}" opacity="{op}"{dash} points="{pts}"><title>{esc(name)}: {v[0]:.3f} → {v[1]:.3f} → {v[2]:.3f}</title></polyline>')
    for x, y in zip(xs, v):
        svg.append(f'<circle cx="{x:.1f}" cy="{ys(y):.1f}" r="{3.2 if w > 2 else 2.4}" fill="{c}" opacity="{op}"/>')
    labels_y.append([ys(v[2]), name, c, op, v[2]])
labels_y.sort()
for i in range(1, len(labels_y)):  # keep end labels from overlapping
    labels_y[i][0] = max(labels_y[i][0], labels_y[i - 1][0] + 12)
for y, name, c, op, v in labels_y:
    svg.append(f'<text class="lab" x="{W - Rr + 10}" y="{y + 3:.1f}" fill="{c}" opacity="{max(op, .8)}">{esc(name)} {v:.3f}</text>')
svg.append("</svg>")
SLOPE = "".join(svg)

# ---------- 4. quake error dot plot (log scale) ----------
W2, H2, L2 = 720, 30 + 26 * (len(ARMS) + len(BASE) - 1), 230
order = [(a, n) for a, n, _, _ in ARMS] + [(b, n) for b, n in BASE[:2]]
lx = lambda v: L2 + (W2 - L2 - 30) * (math.log10(v) - 0) / (math.log10(40) - 0)
svg = [f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="All-earthquake horizontal error per arm, log scale">']
for t in (1, 2, 5, 10, 20, 40):
    svg.append(f'<line class="g" x1="{lx(t):.1f}" x2="{lx(t):.1f}" y1="10" y2="{H2 - 22}"/><text class="ax" x="{lx(t):.1f}" y="{H2 - 6}" text-anchor="middle">{t} mm</text>')
for i, (arm, name) in enumerate(order):
    y = 22 + 26 * i
    v = E[arm]["eq_horiz_vec_mae_mm"]
    med = E[arm]["eq_horiz_vec_med_mm"]
    c = COLORS.get(arm, "var(--ink-3)")
    svg.append(f'<text class="lab" x="{L2 - 10}" y="{y + 4}" text-anchor="end">{esc(name)}</text>')
    svg.append(f'<line x1="{lx(max(med, 1)):.1f}" x2="{lx(min(v, 40)):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="1.4" opacity=".6"/>')
    svg.append(f'<circle cx="{lx(max(med, 1)):.1f}" cy="{y}" r="3" fill="none" stroke="{c}"><title>median {med:.2f} mm</title></circle>')
    svg.append(f'<circle cx="{lx(min(v, 40)):.1f}" cy="{y}" r="4.5" fill="{c}"><title>mean {v:.2f} mm</title></circle>')
    svg.append(f'<text class="ax" x="{min(lx(min(v, 40)) + 9, W2 - 4):.1f}" y="{y + 4}">{v:.2f}{"+" if v > 40 else ""}</text>')
svg.append("</svg>")
DOTS = "".join(svg)

# ---------- 5. calibration ----------
CAL_NAMES = {"raw_gp": "Raw GP bars", "global_dev_widen": "One widening per component (v1.0)",
             "mondrian_scale": "Mondrian by offset size (pre-registered)", "mondrian_noise": "Mondrian by station noise"}
crow = []
for k, name in CAL_NAMES.items():
    m = R["conformal_exam"]["methods"][k]
    ev, sz = m["by_event"], m["by_size"]
    dev_loo = {"raw_gp": None, "global_dev_widen": 0.7143}.get(k)
    if k.startswith("mondrian"):
        dev_loo = PRE["conformal_dev"][k]["loo_dev_eq_cov_pooled"]
    crow.append(
        f"<tr{' class=\"me\"' if k == 'global_dev_widen' else ''}><td><b>{esc(name)}</b></td><td>{'—' if dev_loo is None else f'{dev_loo * 100:.1f}%'}</td>"
        f"<td>{ev['pooled_coverage'] * 100:.1f}%</td><td>{ev['strata']['noto_2024']['coverage'] * 100:.1f}%</td>"
        f"<td>{ev['strata']['kamchatka_2025']['coverage'] * 100:.1f}%</td><td>{sz['strata']['small_lt20mm']['coverage'] * 100:.1f}%</td>"
        f"<td>{sz['strata']['large_ge20mm']['coverage'] * 100:.1f}%</td><td>{ev['worst_under_gap'] * 100:.1f} pp</td><td>{ev['mean_halfwidth']:.2f} mm</td></tr>")
CAL = "\n".join(crow)

# ---------- 6. six stations ----------
srow = []
for ex in R["shipped_six_examples"]:
    truth = ex["truth_label"]
    cells = []
    for arm in ("gp_v1", "gp_plus_gbdt", "gbdt_classical", "cnn1d_raw"):
        a = ex["arms"].get(arm)
        if not a:
            cells.append("<td>—</td>")
            continue
        ok = {"seasonal": 0, "earthquake": 1, "slow_slip": 2}[a["label"]] == ex["class_id"]
        cells.append(f'<td class="{"ok" if ok else "bad"}">{a["label"].replace("_", " ")}<small>{a["horiz_mm"]:.1f} mm</small></td>')
    srow.append(f"<tr><td><b>{esc(ex['station'])}</b><small>{esc(ex['event'])}</small></td><td>{esc(truth)}</td>{''.join(cells)}</tr>")
SIX = "\n".join(srow)

# ---------- 7. disagreement ----------
D = R["disagreement_exam"]
drow = []
for k, name in (("gp_v1_vs_gbdt_classical", "GPSQuake vs trees, no GP"), ("gp_v1_vs_gp_plus_gbdt", "GPSQuake vs GP + trees"),
                ("gp_v1_vs_cnn1d_raw", "GPSQuake vs 1-D CNN")):
    d = D[k]
    p = d["prob_tv_vs_gp_misclassification"]
    top = ", ".join(f"{t['station']} ({t['disp_disagreement_mm']:,.0f} mm)" for t in d["top5_disp_disagreements_all_exam"][:2])
    drow.append(f"<tr><td><b>{esc(name)}</b></td><td>{p['auroc']:.3f}</td><td>{p['top20pct_error_rate'] * 100:.1f}% vs {p['bottom80pct_error_rate'] * 100:.1f}% ({p['enrichment_ratio']:.2f}×)</td>"
                f"<td>{d['disp_disagreement_eq']['spearman_r']:+.3f}</td><td>{esc(top)}</td></tr>")
DIS = "\n".join(drow)

# ---------- 8. TreeSHAP ----------
shrow = []
for arm, name in (("gp_plus_gbdt", "GP + trees"), ("gbdt_classical", "Trees, no GP")):
    by = PRE["treeshap_dev"][arm]["by_class"]
    for cls in ("earthquake", "slow_slip"):
        g = by[cls]["grouped"][0]
        shrow.append(f"<tr><td><b>{esc(name)}</b></td><td>{cls.replace('_', ' ')}</td><td>{esc(g['group'])}</td>"
                     f"<td>{g['val2_mean_abs_shap']:.3f}</td><td>{g['dev_mean_abs_shap']:.3f}</td><td>{g['dev_share'] * 100:.1f}%</td></tr>")
SHAP = "\n".join(shrow)

exam_log = json.loads((REPO / "models" / "gpsquake" / "training" / "logs" / "exam.json").read_text(encoding="utf-8"))
assert abs(exam_log["results"]["gpsquake"]["macro_f1"] - E["gp_v1"]["macro_f1"]) < 1e-6

page = (HERE / "page_template.html").read_text(encoding="utf-8")
for key, val in {"LEADER": LEADER, "PAIRED_HEAD": PAIRED_HEAD, "PAIRED": PAIRED, "SLOPE": SLOPE, "DOTS": DOTS, "CAL": CAL,
                 "SIX": SIX, "DIS": DIS, "SHAP": SHAP, "NBOOT": f"{R['n_boot']:,}", "PREREG": R["prereg_sha256"][:12],
                 "DATE": R["date_utc"]}.items():
    page = page.replace("@@" + key + "@@", val)
assert "@@" not in page, "unfilled placeholder"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(page, encoding="utf-8", newline="\n")
print(f"wrote {OUT.relative_to(REPO)} ({len(page.encode()):,} bytes)")
