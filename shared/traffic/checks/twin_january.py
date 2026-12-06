"""The twin test: replay January's logged signal states on demand rebuilt from January's loops, then compare the
simulated loop traces with the logged ones. January only (dev); February is never read.

Demand rebuild (p0 rules, written before the first run):
- East approach (sg4, sg5): every d5 pulse onset (43 m upstream) is one vehicle. It is injected at the lane's
  upstream end (300 m) earlier by its free-flow travel time to the loop. Movement by prior shares:
  E-W inner 0.35, E-W outer 0.35, E-N 0.30.
- North approach (sg2 cars, sg3 bikes): every d4 onset (18 m upstream) is one road user: a car going west (sg2) with
  probability 0.7, else a bicycle going south (sg3).
- Southbound trams (sg12): every d2 onset (50 m upstream) is one tram. Northbound trams (sg11): every d7 onset that
  starts a pulse of at least 10 s (15 m upstream; 98 % of d7 pulses) is one tram.
- West approach (sg1, no loop): Poisson arrivals at the same hourly rate as the east approach's d5 count that hour
  (a symmetric-arterial prior), all W-E.
- South approach cars (sg6, no working loop): Poisson at 0.25 x the north approach's d4 rate that hour, split
  equally between S-W, S-N and S-E.
- Vehicle classes are p0's textbook values; no desired-speed spread.

Signals: cmd(t) = logged_green(t) OR logged_green(t + 1), so red-amber (1 s) precedes each logged green and amber
(3 s) follows it, as the article says the controller does. Each day runs from the end of the nightly switch-off to
the start of the next (and the 15 Jan daytime switch-off splits that day). The first 15 minutes of each segment are
warm-up and are not scored.

Comparison (per detector, by hour of day, over all scored January hours; and per day-hour for the spread):
- pulse count and occupancy share per detector;
- ATSPM per vehicle group with a loop: arrivals on green (share of loop onsets while the group is green), green
  occupancy ratio (loop occupancy during green), and split failures (cycles whose green occupancy ratio and
  occupancy in the first 5 s of red are both above 0.8; Purdue definition). sg2 uses d4; sg4 and sg5 use d5.

TOLERANCES, written before the first run:
- Loops used to build demand (d2, d4, d5, d7): median over hours of |sim/real - 1| in pulse count <= 0.10.
- Every other loop (d1, d3, d6, d8, d9, d10): median over hours of |sim/real - 1| in pulse count <= 0.25, and in
  occupancy share <= 0.25.
- Loops used to build demand, occupancy share: median |sim/real - 1| <= 0.25.
- ATSPM, hour-of-day means: |sim - real| <= 0.10 (absolute) for arrivals on green, green occupancy ratio and
  split-failure share, for sg2, sg4 and sg5.
The twin test passes only if every line passes. If it fails, the physics changes (p1), not the policy.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from _common import HERE, trafficsim as ts, write

sys.path.insert(0, str(HERE.parent))
from trafficdata import zurich  # noqa: E402
from trafficsim import sites  # noqa: E402

WARM = 900
SHARES_E = {"E-W inner": 0.35, "E-W outer": 0.35, "E-N": 0.30}
P_CAR_N = 0.7
S_FACTOR = 0.25
TOL_INPUT_COUNT, TOL_OTHER, TOL_INPUT_OCC, TOL_ATSPM = 0.10, 0.25, 0.25, 0.10
INPUT_DETS = ["d2", "d4", "d5", "d7"]
ATSPM = {"sg2": "d4", "sg4": "d5", "sg5": "d5"}


def runs(x):
    x = np.r_[0, x.astype(np.int8), 0]
    s = np.flatnonzero(np.diff(x))
    return s[::2], s[1::2]


def segments(t, sg):
    """Contiguous stretches of active control (no code 8, no missing seconds)."""
    active = ~(sg[:, :10] == zurich.OFF).any(1)
    brk = np.r_[True, np.diff(t) != 1]
    seg_id = np.cumsum(brk | np.r_[True, active[1:] != active[:-1]])
    out = []
    for sid in np.unique(seg_id[active]):
        idx = np.flatnonzero((seg_id == sid) & active)
        if len(idx) > 2 * 3600:
            out.append((idx[0], idx[-1] + 1))
    return out


def rebuild(det, sg, site, rng):
    """Arrivals for one segment from its loops (columns d1..d10) plus priors. Time 0 = segment start."""
    n = len(det)
    mv = {m["name"]: i for i, m in enumerate(site.moves)}
    lanes = site.lanes
    car, bike, tram = ts.P0_CLASSES[ts.CAR], ts.P0_CLASSES[ts.BIKE], ts.P0_CLASSES[ts.TRAM]
    onset = lambda k: np.flatnonzero(np.r_[det[0, k] == 1, (det[1:, k] == 1) & (det[:-1, k] == 0)])  # noqa: E731
    out = []

    def lead(lane, dist_up, v0f):           # free-flow time from the lane start to a loop dist_up m upstream
        L = lanes[lane]["len"]
        return (L - dist_up - sites.LOOP_LEN) / (v0f * lanes[lane]["vmax"])

    # east approach from d5
    t5 = onset(4) - lead(2, 43, 1.0)
    pick = rng.choice(list(SHARES_E), size=len(t5), p=list(SHARES_E.values()))
    for name in SHARES_E:
        out.append(ts.arrivals(t5[pick == name], mv[name], car))
    # north approach from d4
    t4 = onset(3)
    is_car = rng.random(len(t4)) < P_CAR_N
    out.append(ts.arrivals(t4[is_car] - lead(1, 18, 1.0), mv["N-W"], car))
    out.append(ts.arrivals(t4[~is_car] - lead(1, 18, bike.v0f_mean), mv["N-S bike"], bike))
    # trams
    out.append(ts.arrivals(onset(1) - lead(4, 50, 1.0), mv["N-S tram"], tram))
    a7, b7 = runs(det[:, 6])
    t7 = a7[(b7 - a7) >= 10]
    out.append(ts.arrivals(t7 - lead(3, 15, 1.0), mv["S-N tram"], tram))
    # priors for the undetected approaches, hour by hour
    for h0 in range(0, n, 3600):
        h1 = min(n, h0 + 3600)
        dur = h1 - h0
        q_w = len(t5[(t5 >= h0) & (t5 < h1)]) / dur
        q_s = S_FACTOR * len(t4[(t4 >= h0) & (t4 < h1)]) / dur
        for q, names in ((q_w, ["W-E"]), (q_s, ["S-W", "S-N", "S-E"])):
            if q <= 0:
                continue
            tt = h0 + np.cumsum(rng.exponential(1 / q, int(q * dur * 1.5) + 10))
            tt = tt[tt < h1]
            pick = rng.integers(len(names), size=len(tt))
            for i, nm in enumerate(names):
                out.append(ts.arrivals(tt[pick == i], mv[nm], car))
    a = np.concatenate(out)
    a["t"] = np.maximum(a["t"], 0.0)
    return a[np.argsort(a["t"], kind="stable")]


def atspm(green, occ, onsets_mask):
    """Per cycle of one group: (hour index of green start, AoG numerator, denominator, GOR, split failure)."""
    a, b = runs(green)
    rows = []
    for i in range(len(a) - 1):
        g0, g1, nxt = a[i], b[i], a[i + 1]
        gor = occ[g0:g1].mean() if g1 > g0 else 0.0
        ror5 = occ[g1:min(g1 + 5, nxt)].mean() if nxt > g1 else 0.0
        arr_green = onsets_mask[g0:g1].sum()
        arr_all = onsets_mask[g0:nxt].sum()
        rows.append((g0, arr_green, arr_all, gor, float(gor > 0.8 and ror5 > 0.8)))
    return np.array(rows) if rows else np.zeros((0, 5))


def main():
    t0 = time.time()
    d = zurich.load("jan")
    t, sgl, detl = d["t"], d["sg"].astype(np.int16), d["det"].astype(np.uint8)
    assert (t.astype("datetime64[s]").astype("datetime64[M]") == np.datetime64("2019-01")).all()
    site = sites.zurich()
    nd = len(site.dets)
    hours = (t % 86400) // 3600
    real_rows, sim_rows = [], []
    atspm_real = {g: [] for g in ATSPM}
    atspm_sim = {g: [] for g in ATSPM}
    stats = {"segments": 0, "seconds": 0, "arrivals": 0, "emergency": 0, "forced": 0, "min_gap": 1e9,
             "ledger_ok": True, "overflow_steps": 0, "queued_end": 0}
    rng = np.random.default_rng(20190101)
    for (i0, i1) in segments(t, sgl):
        det = detl[i0:i1]
        green = (sgl[i0:i1] == 1).astype(np.int32)
        cmd = green | np.r_[green[1:], green[-1:]]
        arr = rebuild(det, green, site, rng)
        sim = ts.Sim(site)
        for g in range(12):
            if green[0, g]:
                sim.force_signal(g, ts.GREEN)
        sim.add_arrivals(arr)
        da, dn, sgs = sim.run(cmd, record_sig=True)
        c = sim.counters()
        stats["segments"] += 1
        stats["seconds"] += i1 - i0
        stats["arrivals"] += len(arr)
        stats["emergency"] += int(c["emergency"])
        stats["forced"] += int(c["forced"])
        stats["min_gap"] = min(stats["min_gap"], c["min_gap"])
        stats["ledger_ok"] &= c["ledger_ok"] == 1
        stats["overflow_steps"] += sim.overflow
        stats["queued_end"] += int(c["queued"])
        # signal replay fidelity: simulated green == logged green
        stats.setdefault("green_mismatch_s", 0)
        stats["green_mismatch_s"] += int(((sgs == ts.GREEN).astype(int) != green).sum())
        hh = hours[i0:i1]
        score = np.arange(i1 - i0) >= WARM
        for src, D, rows in (("real", det, real_rows), ("sim", da[:, :nd], sim_rows)):
            ons = np.r_[D[:1], (D[1:] == 1) & (D[:-1] == 0)].astype(bool)
            day = int(t[i0] // 86400)
            for h in np.unique(hh[score]):
                m = score & (hh == h)
                if m.sum() < 1800:
                    continue
                rows.append([day, h, m.sum(), *ons[m].sum(0), *D[m].mean(0)])
        for g, dn_ in ATSPM.items():
            k = int(g[2:]) - 1
            j = int(dn_[1:]) - 1
            for D, store in ((det, atspm_real), (da[:, :nd], atspm_sim)):
                occ = D[:, j].astype(float)
                ons = np.r_[False, (D[1:, j] == 1) & (D[:-1, j] == 0)]
                gr = green[:, k] if D is det else (sgs[:, k] == ts.GREEN).astype(int)
                r = atspm(gr, occ, ons)
                if len(r):
                    r = r[r[:, 0] >= WARM]
                    r[:, 0] = hh[r[:, 0].astype(int)]
                    store[g].append(r)
        print(f"segment {stats['segments']}: {np.datetime64(int(t[i0]), 's')} {i1 - i0} s, {len(arr)} arrivals, "
              f"{time.time() - t0:.0f} s elapsed", flush=True)
    R, S = np.array(real_rows, float), np.array(sim_rows, float)
    assert np.array_equal(R[:, :3], S[:, :3])
    names = [x["name"] for x in site.dets]
    res = {}
    ok = True
    for k, nm in enumerate(names):
        cnt_r, cnt_s = R[:, 3 + k], S[:, 3 + k]
        occ_r, occ_s = R[:, 3 + nd + k], S[:, 3 + nd + k]
        prof = {}
        for h in np.unique(R[:, 1]).astype(int):
            m = R[:, 1] == h
            prof[h] = (cnt_r[m].sum() / R[m, 2].sum() * 3600, cnt_s[m].sum() / S[m, 2].sum() * 3600,
                       occ_r[m].mean(), occ_s[m].mean())
        P = np.array(list(prof.values()))
        rel_cnt = np.abs(P[:, 1] / np.maximum(P[:, 0], 1e-9) - 1)
        rel_occ = np.abs(P[:, 3] / np.maximum(P[:, 2], 1e-9) - 1)
        is_input = nm in INPUT_DETS
        tol_c = TOL_INPUT_COUNT if is_input else TOL_OTHER
        tol_o = TOL_INPUT_OCC if is_input else TOL_OTHER
        med_c, med_o = float(np.median(rel_cnt)), float(np.median(rel_occ))
        p_c, p_o = med_c <= tol_c, med_o <= tol_o
        ok &= p_c and p_o
        res[nm] = {"role": "demand input" if is_input else "independent",
                   "pulses_per_h_real": round(float(cnt_r.sum() / R[:, 2].sum() * 3600), 1),
                   "pulses_per_h_sim": round(float(cnt_s.sum() / S[:, 2].sum() * 3600), 1),
                   "occupancy_real": round(float(occ_r.mean()), 4), "occupancy_sim": round(float(occ_s.mean()), 4),
                   "median_rel_err_count": round(med_c, 3), "tol_count": tol_c, "pass_count": bool(p_c),
                   "median_rel_err_occupancy": round(med_o, 3), "tol_occupancy": tol_o, "pass_occupancy": bool(p_o),
                   "by_hour": {int(h): [round(float(x), 4) for x in v] for h, v in prof.items()}}
    res_atspm = {}
    for g in ATSPM:
        Rr, Ss = np.concatenate(atspm_real[g]), np.concatenate(atspm_sim[g])
        out = {}
        for name, f in (("arrivals_on_green", lambda A, m: A[m, 1].sum() / max(1, A[m, 2].sum())),
                        ("green_occupancy_ratio", lambda A, m: A[m, 3].mean()),
                        ("split_failure_share", lambda A, m: A[m, 4].mean())):
            hrs = np.intersect1d(np.unique(Rr[:, 0]), np.unique(Ss[:, 0]))
            vr = np.array([f(Rr, Rr[:, 0] == h) for h in hrs])
            vs = np.array([f(Ss, Ss[:, 0] == h) for h in hrs])
            worst = float(np.abs(vs - vr).max())
            p = worst <= TOL_ATSPM
            ok &= p
            out[name] = {"real_mean": round(float(vr.mean()), 4), "sim_mean": round(float(vs.mean()), 4),
                         "worst_hour_abs_diff": round(worst, 4), "tol": TOL_ATSPM, "pass": bool(p),
                         "by_hour": {int(h): [round(float(a), 4), round(float(b), 4)] for h, a, b in zip(hrs, vr, vs)}}
        res_atspm[g] = {"loop": ATSPM[g], **out}
    out = {
        "data": "ETH Zurich intersection, January 2019 (dev) only",
        "demand_rules": {"east_shares": SHARES_E, "north_car_share": P_CAR_N, "south_cars_vs_d4": S_FACTOR,
                         "west": "Poisson at the d5 rate of the same hour"},
        "scored_hours": int(len(R)), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()},
        "detectors": res, "atspm": res_atspm, "pass": bool(ok),
        "runtime_s": round(time.time() - t0, 1),
    }
    p = write(f"twin_january__{ts.VERSION}", out)
    print(p)
    for nm, r in res.items():
        print(f"{nm:>4} {r['role']:<12} pulses/h real {r['pulses_per_h_real']:7.1f} sim {r['pulses_per_h_sim']:7.1f} "
              f"(med err {r['median_rel_err_count']:.2f} {'ok' if r['pass_count'] else 'FAIL'})  occ real "
              f"{r['occupancy_real']:.4f} sim {r['occupancy_sim']:.4f} (med err {r['median_rel_err_occupancy']:.2f} "
              f"{'ok' if r['pass_occupancy'] else 'FAIL'})")
    for g, r in res_atspm.items():
        print(g, {k: (v["real_mean"], v["sim_mean"], v["worst_hour_abs_diff"], v["pass"]) for k, v in r.items()
                  if isinstance(v, dict)})
    print("pass:", out["pass"], "| ledger", stats["ledger_ok"], "| min gap", round(stats["min_gap"], 3))


if __name__ == "__main__":
    main()
