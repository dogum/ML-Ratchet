"""GPSQuake v1.0, reviewer B: weights, splits, ladder, exam arithmetic, epoch and input guardrails, parity.

Read-only on models/gpsquake. Needs NumPy, SciPy and PyYAML. Optional: PyTorch (Torch parity and trainer
seeding), Node 22+ (TypeScript parity), and a folder holding NGL DataHoldings.txt and the Kamchatka
coseismic CSV (--catalogs DIR) for the coordinate-join replay. Simulations are written to a temporary
ML_RATCHET_WORK folder and use synthetic backdrops only, because the real NGL noise pool is not committed.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / "models/gpsquake"
scratch = tempfile.TemporaryDirectory()
os.environ["ML_RATCHET_WORK"] = scratch.name
sys.path[:0] = [str(MODEL), str(MODEL / "training")]
import gpsquake as G  # noqa: E402

CLS = G.CLASSES


def vec(r):
    return np.r_[[r["probs"][k] for k in CLS], r["displacement_mm"], r["displacement_sigma_mm"],
                 r["log_bf"]["earthquake"], r["log_bf"]["slow_slip"]]


def herr(r, truth):
    if not truth or truth[0] is None:
        return float("nan")
    return float(np.hypot(r["displacement_mm"][0] - truth[0], r["displacement_mm"][1] - truth[1]))


def examples():
    z = np.load(MODEL / "examples/examples.npz")
    meta = json.loads((MODEL / "examples/examples.json").read_text(encoding="utf-8"))["examples"]
    return [(e["station"], *(z[f"e{i}_{k}"].astype(np.float64) for k in ("t", "y", "sig")), e)
            for i, e in enumerate(meta)]


def shifted(t, y, s, sh):
    """Analyst epoch = true epoch + sh days. Points outside [-365, +60] are dropped (not available)."""
    tt = t - sh
    k = (tt >= -365) & (tt <= 60)
    return tt[k], y[k], s[k]


def weights_and_splits(P):
    print("== 1. Weights, normalization, splits")
    w = np.load(MODEL / "gpsquake_weights.npz")
    floats = [w[k] for k in w.files if w[k].dtype.kind == "f"]
    print("stored floats", sum(a.size for a in floats), "all finite", all(np.isfinite(a).all() for a in floats))
    print("widen_mm (dimensionless multiplier)", P["widen_mm"], "all >= 1:", bool((P["widen_mm"] >= 1).all()))
    print("svgp_x_std min/max", P["svgp_x_std"].min().round(4), P["svgp_x_std"].max().round(4),
          "| alpha_disp nonzero", np.count_nonzero(P["svgp_alpha_disp"]), "b_disp", P["svgp_b_disp"])
    try:
        import torch
        from gp_torch import PhysicsKernelGPModule
        mod = PhysicsKernelGPModule(dict(P))
        pos = {}
        for name, prm in mod.named_parameters():
            if name.startswith("raw_"):
                frac = torch.sigmoid(prm.detach()).numpy().ravel()
                pos[name[4:]] = frac
        near = {k: np.round(v, 3) for k, v in pos.items() if (v < 0.05).any() or (v > 0.95).any()}
        print("trained params within 5% (log/sigmoid space) of a training bound:", near)
    except ImportError:
        print("torch missing: bound check skipped")
    s = json.loads((MODEL / "training/splits.json").read_text(encoding="utf-8"))
    groups = {"train_noise": set(s["noise_pool"]["train_stations"]), "val_noise": set(s["noise_pool"]["val_stations"])}
    recs = []
    for g in ("dev", "exam"):
        for c, v in s[g].items():
            groups[f"{g}_{c}"] = {r["station"] for r in v}
            recs += [(g, c, r) for r in v]
    names = list(groups)
    over = sum(len(groups[a] & groups[b]) for i, a in enumerate(names) for b in names[i + 1:])
    print("station-ID overlaps across 8 groups:", over)
    # Same physical site under different IDs (dev/exam records carry coordinates)
    pos = {}
    for g, c, r in recs:
        pos[(g, c, r["station"])] = (r["lat"], r["lon"])
    keys = sorted(pos)
    pairs = set()
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[2] == b[2]:
                continue
            (la, lo), (lb, lob) = pos[a], pos[b]
            d = math.hypot((lb - la) * 111.195, ((lob - lo + 180) % 360 - 180) * 111.195 * math.cos(math.radians(la)))
            if d < 1.0:
                pairs.add((a[0] + "_" + a[1], a[2], b[0] + "_" + b[1], b[2], round(d * 1000)))
    print("different station IDs within 1 km (group, id, group, id, metres):", sorted(pairs))
    site_ids = {p[1] for p in pairs} | {p[3] for p in pairs}
    for g in ("dev", "exam"):
        n = [r["episode_id"] for r in s[g]["slow_slip"] if r["station"] in site_ids]
        print(f"  {g} ETS windows at those sites: {len(n)} of {len(s[g]['slow_slip'])}")
    years = {g: sorted({r["event_date"][:4] for r in s[g]["slow_slip"]}) for g in ("dev", "exam")}
    print("  ETS years dev", years["dev"], "exam", years["exam"])


def ladder():
    print("== 2. Ladder replay against ratchet.yaml")
    lad = yaml.safe_load((MODEL / "ratchet.yaml").read_text(encoding="utf-8"))["ladders"][0]
    inc = None
    for r in lad["rungs"]:
        d = r["dev"]
        if inc is None:
            keep, why = True, "first"
        else:
            idv = inc["dev"]
            margin = r["sim"] - inc["sim"]
            gates = (d["dev_macro_f1"] >= idv["dev_macro_f1"] - 0.02,
                     d["dev_eq_horiz_mae"] <= max(1.12 * idv["dev_eq_horiz_mae"], idv["dev_eq_horiz_mae"] + 0.5),
                     d["dev_seas_far"] <= idv["dev_seas_far"] + 0.041)
            keep = margin > 0.01 and all(gates)
            why = f"vs {inc['id']} margin {margin:+.4f} gates {gates}"
        m = r["metrics"]
        brier_skill = (r["sim"] - 0.45 * m[0] - 0.40 * m[1]) / 0.15
        ok = keep == (r["decision"] in ("kept", "released"))
        print(f"  {r['id']:13s} {r['decision']:9s} replay={'keep' if keep else 'reject'} match={ok} "
              f"implied Brier skill {brier_skill:.3f} | {why}")
        assert ok
        if keep:
            inc = r


def exam_arithmetic(P):
    print("== 3. exam.json and model.yaml arithmetic")
    ex = json.loads((MODEL / "training/logs/exam.json").read_text(encoding="utf-8"))
    g = ex["results"]["gpsquake"]
    n_eq, n_sse, n_seas = 108, 70, 80
    tp_eq, tp_sse, tp_seas = round(g["eq_recall"] * n_eq), round(g["sse_recall"] * n_sse), round((1 - g["seas_far"]) * n_seas)
    st = g["strata"]
    sse_eq, sse_seas = st["cascadia_ets_2017_2024"]["called_eq"], st["cascadia_ets_2017_2024"]["called_seas"]
    seas_eq, seas_sse = st["seasonal_quiet"]["called_eq"], st["seasonal_quiet"]["called_sse"]
    # Solve the EQ misses split from the stored slow-slip F1
    for eq_sse in range(n_eq - tp_eq + 1):
        f1_sse = 2 * tp_sse / (2 * tp_sse + seas_sse + eq_sse + (n_sse - tp_sse))
        if abs(f1_sse - g["f1_slow_slip"]) < 1e-9:
            break
    eq_seas = n_eq - tp_eq - eq_sse
    f1 = [2 * tp_seas / (2 * tp_seas + sse_seas + eq_seas + n_seas - tp_seas),
          2 * tp_eq / (2 * tp_eq + sse_eq + seas_eq + n_eq - tp_eq), f1_sse]
    print(f"  confusion: EQ->SSE {eq_sse}, EQ->seasonal {eq_seas}; macro-F1 recomputed {np.mean(f1):.6f} vs logged {g['macro_f1']:.6f};"
          f" accuracy {(tp_eq + tp_sse + tp_seas) / 258:.6f} vs {g['acc']:.6f}")
    noto, kam = st["noto_2024"], st["kamchatka_2025"]
    print(f"  all-EQ horiz MAE from strata {(100 * noto['horiz_vec_mae_mm'] + 8 * kam['horiz_vec_mae_mm']) / 108:.3f} vs {g['eq_horiz_vec_mae_mm']:.3f};"
          f" pooled EQ ENU coverage ({noto['cov_enu_pooled'][3] * 300:.0f}+{kam['cov_enu_pooled'][3] * 19:.0f})/319 = "
          f"{(noto['cov_enu_pooled'][3] * 300 + kam['cov_enu_pooled'][3] * 19) / 319:.4f} vs {g['coverage']['eq_enu_pooled'][3]}")
    print(f"  quiet seasonal summed false horizontal displacement {g['seas_horiz_mae_mm'] * 80:.0f} mm over 80 stations "
          f"(median {g['seas_horiz_med_mm']} mm)")
    y = yaml.safe_load((MODEL / "model.yaml").read_text(encoding="utf-8"))
    keymap = {"Macro-F1": "macro_f1", "Brier": "brier", "All-earthquake 2-D": "eq_horiz_vec_mae_mm",
              "vertical": "eq_up_mae_mm", "Noto": ("noto_2024", "horiz_vec_mae_mm"), "slow-slip recall": "sse_recall",
              "detection recall": "eq_recall", "false-alarm": "seas_far", "false-displacement": "seas_horiz_mae_mm"}
    bname = {"Bevis": "bevis_brown_wls", "15-day": "pre_post_median", "Always": "dumb_zero", "Zero": "dumb_zero"}
    worst = 0.0
    for row in y["exam"]["results"]:
        key = next(v for k, v in keymap.items() if k in row["metric"])
        for who, val in [("gpsquake", row["model"])] + [(next(v for k, v in bname.items() if b["name"].startswith(k)), b["value"]) for b in row["baselines"]]:
            res = ex["results"][who]
            logged = res["strata"][key[0]][key[1]] if isinstance(key, tuple) else res[key]
            dec = len(str(val).split(".")[1]) if "." in str(val) else 0
            worst = max(worst, abs(round(logged, dec) - val))
    print(f"  model.yaml exam table vs exam.json: worst rounding mismatch {worst:.4f}")
    # Conformal widening: is the leave-one-out check able to fail?
    # exam.py:78-84 leave-one-out check, replayed on random score sets whose fitted multiplier exceeds 1
    rng = np.random.default_rng(0)
    covs, n_sets = [], 0
    k_rank, k_loo = min(21, math.ceil(22 * 0.6827)), min(20, math.ceil(21 * 0.6827))
    while n_sets < 2000:
        z = rng.lognormal(0.7, 1.0, 21)
        if np.sort(z)[k_loo - 1] <= 1.0:  # the max(1.0, .) floor would bind in some leave-one-out fold
            continue
        n_sets += 1
        covs.append(sum(z[j] <= max(1.0, np.sort(np.delete(z, j))[k_loo - 1]) for j in range(21)) / 21)
    print(f"  exam.py LOO check on {n_sets} random sets of 21 scores (multiplier > 1): coverage always "
          f"{sorted(set(round(float(c), 4) for c in covs))}; logged {ex['dev_calibration']['loo_dev_eq_cov_enu']}")


def guardrails(m, ex):
    print("== 4. Weights fallback, epoch shift, binning, sigma, gaps, scrambles, guardrails")
    fb = G.GPSQuake(str(MODEL / "no_such_weights.npz"))
    print("  missing weights file -> meta", fb.meta, "(no warning raised)")
    for st, t, y, s, e in ex:
        a, b = m.predict(t, y, s), fb.predict(t, y, s)
        print(f"  {st}: release {a['label']} P={np.round(vec(a)[:3], 3)} herr={herr(a, e['truth_mm']):.2f} | "
              f"fallback {b['label']} P={np.round(vec(b)[:3], 3)} herr={herr(b, e['truth_mm']):.2f} dU={b['displacement_mm'][2] - a['displacement_mm'][2]:+.2f}")
    print("  -- candidate-epoch error (event appears at t = -shift); label P(eq)/P(sse) horizontal (error)")
    for st, t, y, s, e in ex:
        row = []
        for sh in (0, -10, -7, -5, -3, 3, 5, 7, 10):
            r = m.predict(*shifted(t, y, s, sh))
            row.append(f"{sh:+d}:{r['label'][:4]} {r['probs']['earthquake']:.2f}/{r['probs']['slow_slip']:.2f} "
                       f"{r['horiz_mm']:.1f}({herr(r, e['truth_mm']):.1f})")
        print(f"  {st}: " + " ".join(row))
    print("  -- 5-day pre-event bins (release) vs 1-day nodes everywhere")
    orig = G.compress_observations

    def unbinned(t_days, y_mm, sig_mm, use_spike_guard=False, spike_kappa=5.5):
        t = np.asarray(t_days, float)
        y = np.asarray(y_mm, float)
        s = np.clip(np.asarray(sig_mm, float), 0.25, 50.0)
        o = np.argsort(t)
        t, y, s = t[o], y[o], s[o]
        pre = t <= -15.0
        y = y - (np.median(y[pre], 0) if pre.sum() >= 10 else np.median(y, 0))
        if use_spike_guard:
            s = G.guard_isolated_spikes(t, y, s, kappa=spike_kappa)
        return t, y, s ** 2, np.ones(len(t))

    for st, t, y, s, e in ex:
        a = m.predict(t, y, s)
        G.compress_observations = unbinned
        try:
            b = m.predict(t, y, s)
        finally:
            G.compress_observations = orig
        d = np.abs(vec(a) - vec(b))
        print(f"  {st}: labels {a['label']}/{b['label']} max dP {d[:3].max():.4f} |dE,dN,dU| {np.round(d[3:6], 3)} "
              f"|dsigma| {np.round(d[6:9], 3)} horiz change {abs(a['horiz_mm'] - b['horiz_mm']):.3f}")
    print("  -- formal sigma input: x0.5, x2, omitted (default [0.9,1.0,3.2])")
    for st, t, y, s, e in ex:
        a = m.predict(t, y, s)
        out = []
        for tag, s2 in (("x0.5", s * 0.5), ("x2", s * 2), ("default", None)):
            b = m.predict(t, y, s2)
            out.append(f"{tag}:{b['label'][:4]} dP={np.abs(vec(a)[:3] - vec(b)[:3]).max():.3f} dH={abs(a['horiz_mm'] - b['horiz_mm']):.2f}")
        print(f"  {st}: " + " | ".join(out))
    print("  -- outage on days [0, g) vs control outage at [-120, -120+g)")
    for st, t, y, s, e in ex:
        a = m.predict(t, y, s)
        row = []
        for g in (7, 14):
            k, kc = ~((t >= 0) & (t < g)), ~((t >= -120) & (t < -120 + g))
            b, c = m.predict(t[k], y[k], s[k]), m.predict(t[kc], y[kc], s[kc])
            row.append(f"g={g}: P(eq) {b['probs']['earthquake']:.3f} {b['label'][:4]} (control {c['probs']['earthquake']:.3f})")
        print(f"  {st}: base P(eq) {a['probs']['earthquake']:.3f}; " + "; ".join(row))
    print("  -- signal removed or scrambled")
    perm_counts = {k: 0 for k in CLS}
    for st, t, y, s, e in ex:
        r0, rc = m.predict(t, np.zeros_like(y), s), m.predict(t, np.full_like(y, 123.4), s)
        cnt = {k: 0 for k in CLS}
        for sd in range(20):
            p = np.random.default_rng(sd).permutation(len(t))
            cnt[m.predict(t, y[p], s[p])["label"]] += 1
        for k in CLS:
            perm_counts[k] += cnt[k]
        p = np.random.default_rng(99).permutation(len(t))
        ro = m.predict(t[p], y[p], s[p])
        print(f"  {st}: zero {r0['label']} H={r0['horiz_mm']:.3f}; constant {rc['label']} P(eq)={rc['probs']['earthquake']:.3f}; "
              f"row-order max diff {np.abs(vec(ro) - vec(m.predict(t, y, s))).max():.1e}; 20 time permutations {cnt}")
    print("  time-permuted total", perm_counts)
    print("  -- guardrails (J968 inputs unless stated)")
    st, t, y, s, e = ex[0]
    y1 = y.copy()
    y1[100, 0] = np.nan
    cases = {
        "one NaN via predict()": (t, y1, s),
        "all-NaN positions": (t, np.full_like(y, np.nan), s),
        "empty arrays": (t[:0], y[:0], s[:0]),
        "post-event only (t >= 0)": (t[t >= 0], y[t >= 0], s[t >= 0]),
        "absolute MJD times (t + 60310)": (t + 60310, y, s),
    }
    for tag, (tt, yy, ss) in cases.items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r = m.predict(tt, yy, ss)
                print(f"  {tag}: {r['label']} P={np.round(vec(r)[:3], 3)} disp={np.round(r['displacement_mm'], 1)} "
                      f"sigma={np.round(r['displacement_sigma_mm'], 1)} herr={herr(r, e['truth_mm']):.1f} warnings={len(w)}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {tag}: raised {type(exc).__name__}: {str(exc)[:70]}")
    try:
        G.predict_single(t, y1, s, m.params)
    except Exception as exc:  # noqa: BLE001
        print(f"  one NaN via predict_single(): raised {type(exc).__name__}")


def head(m, ex):
    print("== 5. Sparse GP head: inputs, sensitivity, effect on displacement")
    P = m.params
    names = ["lbf_eq", "lbf_sse", "lbf_eq-sse", "post-vs-step", "h_eq", "h_sse", "sn_eq", "sn_sse", "vh_eq", "vh_sse",
             "post_ratio", "onset_eq", "onset_sse", "tau_sse", "ns_E", "ns_N", "ns_U", "post_obs_frac"]
    F, BL = [], []
    for st, t, y, s, e in ex:
        r = G.predict_single(t, y, s, P, return_internals=True)
        F.append(r["_svgp_feat"])
        BL.append(r["_base_logits"])
    F, BL = np.array(F), np.array(BL)
    Z = (F - P["svgp_x_mean"]) / P["svgp_x_std"]
    kmax = [np.exp(-0.5 * (((Z[i] - P["svgp_Z"]) / P["svgp_ell"]) ** 2).sum(1)).max() for i in range(len(ex))]
    print("  max |z| per example", np.abs(Z).max(1).round(2), "largest inducing kernel value", np.round(kmax, 4))

    def probs(f, bl):
        dl, _ = G._svgp_rbf_predict(f, P)
        lp = bl + dl
        return np.exp(lp - np.logaddexp.reduce(lp))

    med = np.median(F, 0)
    sens = []
    for j in range(18):
        sens.append(max(np.abs(probs(F[i], BL[i]) - probs(np.r_[F[i][:j], med[j], F[i][j + 1:]], BL[i])).max() for i in range(len(ex))))
    order = np.argsort(sens)[::-1]
    print("  median-replacement max dP by feature:", {names[j]: round(float(sens[j]), 4) for j in order})
    Q = dict(P)
    Q["use_svgp_head"] = False
    for st, t, y, s, e in ex:
        a, b = m.predict(t, y, s), G.predict_single(t, y, s, Q)
        print(f"  {st}: head on/off P(eq) {a['probs']['earthquake']:.3f}/{b['probs']['earthquake']:.3f} "
              f"P(sse) {a['probs']['slow_slip']:.3f}/{b['probs']['slow_slip']:.3f} reported horiz change {abs(a['horiz_mm'] - b['horiz_mm']):.3f} mm, "
              f"Up change {abs(a['displacement_mm'][2] - b['displacement_mm'][2]):.3f} mm")


def parity(m, ex):
    print("== 6. Parity")
    P = m.params
    P32 = {k: (v.astype(np.float32).astype(np.float64) if isinstance(v, np.ndarray) else v) for k, v in P.items()}
    d = max(np.abs(vec(G.predict_single(t, y, s, P)) - vec(G.predict_single(t, y, s, P32)))[:9].max() for _, t, y, s, _ in ex)
    print(f"  float64 release vs float32 browser weights (NumPy): max abs diff over probs/disp/sigma {d:.2e}")
    try:
        import torch
        from gp_torch import PhysicsKernelGPModule, pack_compressed_bank
        Q = dict(P)
        Q["use_svgp_head"] = False
        Q["widen_mm"] = np.ones(3)
        mod = PhysicsKernelGPModule(Q).eval()
        n = len(ex)
        Y, S, M = np.zeros((n, 426, 3)), np.ones((n, 426, 3)), np.zeros((n, 426), bool)
        for i, (_, t, y, s, _) in enumerate(ex):
            idx = (t + 365).astype(int)
            Y[i, idx], S[i, idx], M[i, idx] = y, s, True
        pk = pack_compressed_bank({"t_grid": np.arange(-365, 61.0), "y": Y, "sig": S, "mask": M,
                                   "label": np.zeros(n, int), "truth_mm": np.zeros((n, 3))},
                                  use_postseismic=True, use_utc_marginal=True, use_spike_guard=True, spike_kappa=5.5)
        with torch.no_grad():
            o = mod(pk["t_nodes"], pk["y_nodes"], pk["var_obs"], pk["counts"], pk["node_mask"], pk["pre_mask"], pk["phi_all"])
        dp = dd = 0.0
        for i, (_, t, y, s, _) in enumerate(ex):
            r = G.predict_single(t, y, s, Q)
            dp = max(dp, np.abs(o["probs"][i].numpy() - vec(r)[:3]).max())
            dd = max(dd, np.abs(o["disp"][i].numpy() - r["displacement_mm"]).max())
        print(f"  Torch training module vs NumPy (physics GP, 6 examples): probs {dp:.1e}, displacement {dd:.1e} mm")
    except ImportError:
        print("  torch missing: Torch parity skipped")
    cases, refs = [], []
    for _, t, y, s, _ in ex:
        for sh in (0, -10, 7):
            tt, yy, ss = shifted(t, y, s, sh)
            cases.append({"t": tt.tolist(), "y": yy.ravel().tolist(), "s": ss.ravel().tolist()})
            refs.append(vec(G.predict_single(tt, yy, ss, P32)))
    y1 = ex[0][2].copy()
    y1[100, 0] = np.nan
    cases.append({"t": ex[0][1].tolist(), "y": [None if np.isnan(v) else v for v in y1.ravel()], "s": ex[0][3].ravel().tolist()})
    js = """
import { readFileSync } from 'node:fs'; import { join } from 'node:path'; import { pathToFileURL } from 'node:url';
const [site, cp] = process.argv.slice(2);
const { parsePack } = await import(pathToFileURL(join(site, 'src/lib/nn/pack.ts')).href);
const { predict } = await import(pathToFileURL(join(site, 'src/instruments/gpsquake/net.ts')).href);
const dir = join(site, 'public/instruments/gpsquake');
const b = readFileSync(join(dir, 'weights.bin'));
const W = parsePack(JSON.parse(readFileSync(join(dir, 'weights.json'), 'utf-8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const nan = (a) => a.map((v) => (v === null ? NaN : v));
const out = JSON.parse(readFileSync(cp, 'utf-8')).map((c) => {
  const r = predict(W, nan(c.t), nan(c.y), nan(c.s), false);
  return [...r.probs, ...r.disp_mm, ...r.sigma_mm, r.log_bf_eq, r.log_bf_sse].map((v) => (Number.isFinite(v) ? v : null));
});
process.stdout.write(JSON.stringify(out));
"""
    tmp = Path(scratch.name)
    (tmp / "ts.mjs").write_text(js, encoding="utf-8")
    (tmp / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    try:
        o = subprocess.run(["node", str(tmp / "ts.mjs"), str(ROOT / "site"), str(tmp / "cases.json")],
                           capture_output=True, text=True, timeout=300)
        res = json.loads(o.stdout)
        R, A = np.array(res[:-1], float), np.array(refs)
        print(f"  TypeScript vs NumPy (float32 weights), 18 cases incl. +/-epoch shifts: worst relative diff "
              f"{np.max(np.abs(R - A) / np.maximum(1, np.abs(A))):.1e}")
        print(f"  TypeScript with one NaN position: {sum(v is None for v in res[-1])} of 11 outputs non-finite "
              f"(Python GPSQuake.predict drops the row)")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print("  node unavailable or failed: TypeScript parity skipped", type(exc).__name__)


def simulations(P, n_per_class):
    print("== 7. Simulated epoch-error population and trainer seeding (synthetic backdrops only)")
    from simbank import PHYSICS_CONFIGS, generate_bank
    cfg = dict(PHYSICS_CONFIGS["p2"], use_real_noise=False, gap_prob=0.06)
    b = generate_bank("audit", n_per_class=n_per_class, seed=777, cfg=cfg)
    tg, lab, tr = b["t_grid"].astype(float), b["label"], b["truth_mm"]
    for sh in (0, -5, 5, -10, 10):
        pred, he = {}, []
        for i in np.where(lab > 0)[0]:
            mk = b["mask"][i]
            r = G.predict_single(*shifted(tg[mk], b["y"][i, mk].astype(float), b["sig"][i, mk].astype(float), sh), P)
            pred[i] = r["class_id"]
            if lab[i] == 1:
                he.append(np.hypot(r["displacement_mm"][0] - tr[i, 0], r["displacement_mm"][1] - tr[i, 1]))
        eq = [pred[i] for i in pred if lab[i] == 1]
        sse = [pred[i] for i in pred if lab[i] == 2]
        print(f"  shift {sh:+d} d: EQ recall {np.mean(np.equal(eq, 1)):.3f}, EQ called slow slip {np.mean(np.equal(eq, 2)):.3f}, "
              f"SSE recall {np.mean(np.equal(sse, 2)):.3f}, EQ median horiz error {np.median(he):.2f} mm (n={len(eq)}/{len(sse)})")
    try:
        import torch  # noqa: F401
        from gp_torch import train_physics_gp, train_svgp_readout
        small = generate_bank("seed", n_per_class=8, seed=5, cfg=PHYSICS_CONFIGS["p1_synth"])
        init = dict(P, use_svgp_head=False)

        def flat(p):
            return np.concatenate([np.atleast_1d(np.asarray(v, float)).ravel() for k, v in sorted(p.items())
                                   if isinstance(v, (np.ndarray, float)) and not isinstance(v, bool)])

        a = flat(train_physics_gp(small, init, epochs=2, batch_size=12, seed=11, verbose=False))
        c = flat(train_physics_gp(small, init, epochs=2, batch_size=12, seed=11, verbose=False))
        s1 = train_svgp_readout(small, init, n_inducing=6, epochs=4, seed=3, classify_only=True)
        s2 = train_svgp_readout(small, init, n_inducing=6, epochs=4, seed=3, classify_only=True)
        print(f"  same-seed retrain max diff: physics GP {np.abs(a - c).max():.1e}, Sparse GP head "
              f"{max(np.abs(s1[k] - s2[k]).max() for k in s1 if k.startswith('svgp_')):.1e}")
    except ImportError:
        print("  torch missing: seeding check skipped")


def kamchatka(catalogs):
    print("== 8. Kamchatka coordinate join replay")
    import csv
    s = json.loads((MODEL / "training/splits.json").read_text(encoding="utf-8"))
    committed = {r["station"]: r for r in s["exam"]["earthquake"] if r["event"] == "kamchatka_2025"}
    from fetch_data import date_to_mjd
    mjd0 = date_to_mjd("2025-07-29")
    dh = {}
    for line in (catalogs / "DataHoldings.txt").read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        p = line.split()
        try:
            lat, lon = float(p[1]), (float(p[2]) + 180) % 360 - 180
            if 42 < lat < 62 and 135 < lon < 170 and date_to_mjd(p[7]) <= mjd0 - 300 and date_to_mjd(p[8]) >= mjd0 + 45:
                dh[p[0]] = (lat, lon)
        except (IndexError, ValueError):
            pass
    rows = list(csv.DictReader(open(next(catalogs.rglob("kamchatka_2025_gnss_coseismic_displacements_public.csv")), encoding="utf-8")))
    for rad in (0.005, 0.0075, 0.01, 0.015, 0.02):
        hit = {}
        for r in rows:
            lat, lon = float(r["lat_deg_rounded"]), float(r["lon_deg_rounded"])
            if math.hypot(float(r["east_mm"]), float(r["north_mm"])) < 3.0:
                continue
            sta, d2 = min(((k, (v[0] - lat) ** 2 + (v[1] - lon) ** 2) for k, v in dh.items()), key=lambda x: x[1])
            score = (-1.0 if r["site"] == sta else 0.0) + d2
            if d2 < rad ** 2 and (sta not in hit or score < hit[sta][0]):
                hit[sta] = (score, (float(r["east_mm"]), float(r["north_mm"])))
        both = set(hit) & set(committed)
        same = all(np.allclose(hit[k][1], committed[k]["truth_mm"][:2]) for k in both)
        print(f"  radius {rad}: {len(hit)} NGL stations matched (before window checks), {len(both)} of {len(committed)} "
              f"committed exam stations, committed truth E/N equals catalog: {same}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogs", type=Path, help="folder with NGL DataHoldings.txt and the Kamchatka CSV (optional)")
    ap.add_argument("--sim-per-class", type=int, default=40)
    args = ap.parse_args()
    m = G.GPSQuake()
    ex = examples()
    weights_and_splits(m.params)
    ladder()
    exam_arithmetic(m.params)
    guardrails(m, ex)
    head(m, ex)
    parity(m, ex)
    simulations(m.params, args.sim_per_class)
    if args.catalogs:
        kamchatka(args.catalogs)


if __name__ == "__main__":
    main()
