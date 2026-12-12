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

import argparse
import dataclasses
import sys
import time

import numpy as np

from _common import HERE, LOOP_READING, loop_rows, trafficsim as ts, write

sys.path.insert(0, str(HERE.parent))
from trafficdata import zurich  # noqa: E402
from trafficsim import sites  # noqa: E402

WARM = 900
SHARES_E = {"E-W inner": 0.35, "E-W outer": 0.35, "E-N": 0.30}
P_CAR_N = 0.7
S_FACTOR = 0.25
# p1f, fitted on January's west-exit loops (checks/calibrate_p1.py, rungs/calib_p1_january.json). Stage-2 windows
# (sg4 or sg5 green within the last 10 s) give 2,127 west-exit onsets a day against 3,436 d5 onsets: 0.62 go west,
# 0.745 of them on the inner lane. Stage-1 windows (sg2 or sg6) give 1,188 a day, 0.614 inner; with the prior 0.7 of
# d4 being cars turning west, the south approach must add 0.20 x d4 turning west. S-N and S-E keep the p0 prior.
SHARES_E_P1 = {"E-W inner": 0.62 * 0.745, "E-W outer": 0.62 * 0.255, "E-N": 0.38}
INNER_STAGE1 = 0.614
S_RATES_P1 = {"S-W": 0.20, "S-N": S_FACTOR / 3, "S-E": S_FACTOR / 3}     # x the d4 rate that hour
TOL_INPUT_COUNT, TOL_OTHER, TOL_INPUT_OCC, TOL_ATSPM = 0.10, 0.25, 0.25, 0.10
INPUT_DETS = ["d2", "d4", "d5", "d7"]
# p1: what was fitted on each loop's January statistics (calibrate_p1.py, fit_discharge.py). Those loops keep their
# tolerance, but passing them shows the fit, not independent evidence. d1 is not scored (P1_PLAN.md item 4).
FITTED = {
    "d2": "tram detected length (mean pulse of free passes)",
    "d3": "southbound trams' junction speed (mean pulse, sg12 green throughout)",
    "d5": "east flare length and car acceleration (queue-discharge profile of d5 occupancy)",
    "d6": "northbound platform position (d7 -> d6 lag)",
    "d7": "northbound platform (each tram leaves when its logged pulse ends)",
    "d8": "southbound platform position and dwell (pulse length, d3 -> d8 lag)",
    "d9": "west-exit and inner-lane shares (onset counts); discharge profile of west-exit onsets",
    "d10": "west-exit and inner-lane shares (onset counts); discharge profile of west-exit onsets",
}
UNSCORED = {"d1": "220 m up the southbound track: 160 pulses a day with a 33 s median, half as many as d2's trams. "
                  "Not a passage loop (perhaps a priority check-in, or on one line only); the simulator has no model "
                  "of it."}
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


def rebuild(det, sg, site, rng, opts):
    """Arrivals for one segment from its loops (columns d1..d10) plus priors. Time 0 = segment start."""
    n = len(det)
    mv = {m["name"]: i for i, m in enumerate(site.moves)}
    lanes = site.lanes
    dl = {x["name"]: x["lane"] for x in site.dets}      # each loop's lane in this geometry
    dx = {x["name"]: x["x0"] for x in site.dets}
    cls = ts.P1_CLASSES
    car, bike, tram = cls[ts.CAR], cls[ts.BIKE], cls[ts.TRAM]
    if opts.get("car"):
        car = dataclasses.replace(car, **opts["car"])
    if not opts.get("tram_det_len"):
        tram = dataclasses.replace(tram, det_len=0.0)
    elif opts.get("tram_det_len_m"):
        tram = dataclasses.replace(tram, det_len=opts["tram_det_len_m"])
    onset = lambda k: np.flatnonzero(np.r_[det[0, k] == 1, (det[1:, k] == 1) & (det[:-1, k] == 0)])  # noqa: E731
    out = []

    def lead(name, v0f):                    # free-flow time from the lane's upstream end to a loop
        return dx[name] / (v0f * lanes[dl[name]]["vmax"])

    shares_e = SHARES_E_P1 if opts.get("shares") else SHARES_E
    inner1 = INNER_STAGE1 if opts.get("shares") else None
    # east approach from d5
    t5 = onset(4) - lead("d5", 1.0)
    pick = rng.choice(list(shares_e), size=len(t5), p=list(shares_e.values()))
    for name in shares_e:
        out.append(ts.arrivals(t5[pick == name], mv[name], car))
    # north approach from d4
    t4 = onset(3)
    is_car = rng.random(len(t4)) < opts.get("north_car_share", P_CAR_N)
    tw = t4[is_car] - lead("d4", 1.0)
    inner = rng.random(len(tw)) < (inner1 or 0.0)
    out.append(ts.arrivals(tw[~inner], mv["N-W outer"], car))
    out.append(ts.arrivals(tw[inner], mv["N-W inner"], car))
    out.append(ts.arrivals(t4[~is_car] - lead("d4", bike.v0f_mean), mv["N-S bike"], bike))
    # trams
    south = ts.arrivals(onset(1) - lead("d2", 1.0), mv["N-S tram"], tram)
    if opts.get("tram_stop_south"):
        st = opts.get("south_stop") or sites.ZURICH_TRAM_STOPS["N-S tram"]
        south["stop_exit"] = 1; south["stop_x"] = st["x_m"]; south["stop_dwell"] = st["dwell_s"]  # noqa: E702
    out.append(south)
    a7, b7 = runs(det[:, 6])
    keep = (b7 - a7) >= 10
    a7, b7 = a7[keep], b7[keep]
    north = ts.arrivals(a7 - lead("d7", 1.0), mv["S-N tram"], tram)
    if opts.get("tram_stop"):
        # p1: in January the long d7 pulses last 28 s whether sg11 was green or red on arrival, and d6 follows
        # d7's onset by 27 s and lasts 5 s: the tram dwells at a platform over d7, then crosses. It halts with its
        # front TRAM_STOP_M before the line and leaves when, starting from rest, its rear clears d7 at the logged
        # end of the pulse (sites.ZURICH_TRAM_STOPS).
        L7 = lanes[dl["d7"]]["len"]
        x_stop = L7 - sites.ZURICH_TRAM_STOPS["S-N tram"]["x_from_stopline_m"]
        dist = max(0.0, (L7 - 15.0) + (tram.det_len or tram.len) - x_stop)   # until d7 no longer sees it
        north["stop_x"] = x_stop
        north["stop_until"] = b7 - np.sqrt(2.0 * dist / tram.a)
    out.append(north)
    # priors for the undetected approaches, hour by hour
    for h0 in range(0, n, 3600):
        h1 = min(n, h0 + 3600)
        dur = h1 - h0
        q_w = len(t5[(t5 >= h0) & (t5 < h1)]) / dur
        q4 = len(t4[(t4 >= h0) & (t4 < h1)]) / dur
        rates = S_RATES_P1 if opts.get("shares") else {k: S_FACTOR / 3 for k in ("S-W", "S-N", "S-E")}
        q_s = q4 * sum(rates.values())
        for q, names, p in ((q_w, ["W-E"], [1.0]), (q_s, list(rates), [r / sum(rates.values()) for r in rates.values()])):
            if q <= 0:
                continue
            tt = h0 + np.cumsum(rng.exponential(1 / q, int(q * dur * 1.5) + 10))
            tt = tt[tt < h1]
            pick = rng.choice(len(names), size=len(tt), p=p)
            for i, nm in enumerate(names):
                if nm == "S-W":
                    inner = rng.random((pick == i).sum()) < (inner1 if inner1 is not None else 1.0)
                    out.append(ts.arrivals(tt[pick == i][inner], mv["S-W inner"], car))
                    out.append(ts.arrivals(tt[pick == i][~inner], mv["S-W outer"], car))
                else:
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


def discharge(green_ew, d5, west_onsets, queued):
    """Diagnostic for fitting queue discharge (not scored): per second from -3 to 24 s around each east->west green
    start, the mean west-exit onsets (d9 + d10) and d5 occupancy, over the cycles marked queued. Returns sums and a
    cycle count so segments can be pooled."""
    K = np.arange(-3, 25)
    a, _ = runs(green_ew)
    a = a[(a >= max(WARM, 5)) & (a < len(green_ew) - 25)]
    a = a[queued(a)]
    if not len(a):
        return np.zeros(len(K)), np.zeros(len(K)), 0
    idx = a[:, None] + K[None, :]
    return west_onsets[idx].sum(0), d5[idx].sum(0), len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="", help="suffix for the record, one per p1 rung (e.g. p1a-south-split)")
    ap.add_argument("--no-south-split", action="store_true", help="p0 geometry: sg6 cars on the tram's lane")
    ap.add_argument("--no-tram-stop", action="store_true", help="p1a: no platform dwell for the northbound tram")
    ap.add_argument("--no-tram-det-len", action="store_true", help="p1b: loops see the whole 36 m tram")
    ap.add_argument("--no-tram-stop-south", action="store_true", help="p1c: no far-side platform for southbound trams")
    ap.add_argument("--no-east-swap", action="store_true", help="p1d: the article's table, sg4 E->W and sg5 E->N")
    ap.add_argument("--no-shares", action="store_true", help="p1e: p0's prior movement and lane shares")
    ap.add_argument("--east-flare", type=float, help="rung override: two stop-line lanes for this many m "
                                                      "(default sites.ZURICH_EAST_FLARE)")
    ap.add_argument("--tram-junction-v", type=float, help="rung override: southbound trams' speed cap in the "
                                                          "junction, m/s (default sites.TRAM_JUNCTION_V_SOUTH)")
    ap.add_argument("--car-a", type=float, help="rung override: car IDM acceleration a (m/s2)")
    ap.add_argument("--car-T", type=float, help="rung override: car IDM time gap T (s)")
    ap.add_argument("--car-b", type=float, help="rung override: car IDM comfortable deceleration b (m/s2)")
    ap.add_argument("--tram-det-len", type=float, help="rung override: metres of a tram the loops see")
    ap.add_argument("--north-bike-share", type=float, help="item 7 test: share of d4 onsets that are bicycles "
                                                           "(default 1 - P_CAR_N, a prior)")
    ap.add_argument("--south-stop", type=float, nargs=2, metavar=("X_M", "DWELL_S"),
                    help="rung override: the southbound platform's position on the exit lane and its dwell")
    ap.add_argument("--loop", choices=("now", "any", "latch"), default=LOOP_READING,
                    help="how a simulated second is read off the loop: the state at the end of the second (now), "
                         "occupied at any substep (any, p0), or now plus any second in which a vehicle arrived (latch)")
    args = ap.parse_args()
    site_opts = {"south_split": not args.no_south_split, "east_swap": not args.no_east_swap,
                 "east_flare": sites.ZURICH_EAST_FLARE if args.east_flare is None else args.east_flare,
                 "tram_junction_v": sites.TRAM_JUNCTION_V_SOUTH if args.tram_junction_v is None else args.tram_junction_v}
    opts = {"tram_stop": site_opts["south_split"] and not args.no_tram_stop, "tram_det_len": not args.no_tram_det_len,
            "tram_stop_south": site_opts["south_split"] and not args.no_tram_stop_south, "shares": not args.no_shares,
            "loop": args.loop}
    if args.north_bike_share is not None:
        opts["north_car_share"] = 1.0 - args.north_bike_share
    if args.tram_det_len:
        opts["tram_det_len_m"] = args.tram_det_len
    if args.south_stop:
        opts["south_stop"] = {"exit": True, "x_m": args.south_stop[0], "dwell_s": args.south_stop[1]}
    car_over = {k: v for k, v in (("a", args.car_a), ("T", args.car_T), ("b", args.car_b)) if v is not None}
    if car_over:
        opts["car"] = car_over
    g_ew = 4 if site_opts["east_swap"] else 3
    dis = {f"{sel}_queued": {src: [np.zeros(28), np.zeros(28), 0] for src in ("real", "sim")} for sel in ("real", "sim")}
    t0 = time.time()
    d = zurich.load("jan")
    t, sgl, detl = d["t"], d["sg"].astype(np.int16), d["det"].astype(np.uint8)
    assert (t.astype("datetime64[s]").astype("datetime64[M]") == np.datetime64("2019-01")).all()
    site = sites.zurich(**site_opts)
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
        arr = rebuild(det, green, site, rng, opts)
        sim = ts.Sim(site)
        for g in range(12):
            if green[0, g]:
                sim.force_signal(g, ts.GREEN)
        sim.add_arrivals(arr)
        da, dn, sgs = sim.run(cmd, record_sig=True)
        ds = loop_rows(da, dn, opts["loop"])[:, :nd]   # the simulated loop rows that are compared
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
        for src, D, rows in (("real", det, real_rows), ("sim", ds, sim_rows)):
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
            for D, store in ((det, atspm_real), (ds, atspm_sim)):
                occ = D[:, j].astype(float)
                ons = np.r_[False, (D[1:, j] == 1) & (D[:-1, j] == 0)]
                gr = green[:, k] if D is det else (sgs[:, k] == ts.GREEN).astype(int)
                r = atspm(gr, occ, ons)
                if len(r):
                    r = r[r[:, 0] >= WARM]
                    r[:, 0] = hh[r[:, 0].astype(int)]
                    store[g].append(r)
        # discharge diagnostic: east->west green starts after a red with d5 occupied >= 3 of its last 5 s. The queue
        # is judged on the real loop and, separately, on the simulated one; each selection of cycles is profiled on
        # both sources (the replay keeps the logged greens, so the cycles are the same: green_mismatch_s)
        prof_src = {}
        for src, D in (("real", det), ("sim", ds)):
            ons = np.r_[np.zeros((1, nd), bool), (D[1:] == 1) & (D[:-1] == 0)]
            prof_src[src] = ((ons[:, 8].astype(int) + ons[:, 9].astype(int)).astype(float), D[:, 4].astype(float))
        for sel in ("real", "sim"):
            q = (lambda a, dd=prof_src[sel][1]: dd[a[:, None] - np.arange(1, 6)[None, :]].sum(1) >= 3)
            for src in ("real", "sim"):
                w_r, o_r, n_r = discharge(green[:, g_ew], prof_src[src][1], prof_src[src][0], q)
                acc = dis[f"{sel}_queued"][src]
                acc[0] += w_r; acc[1] += o_r; acc[2] += n_r  # noqa: E702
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
        if nm not in UNSCORED:
            ok &= p_c and p_o
        res[nm] = {"role": "unscored" if nm in UNSCORED else "demand input" if is_input else "independent",
                   "fitted_on_january": FITTED.get(nm, ""), "why_unscored": UNSCORED.get(nm, ""),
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
        "label": args.label or ts.VERSION, "site_options": site_opts, "rebuild_options": opts,
        "demand_rules": ({"east_shares": SHARES_E_P1, "north_car_share": P_CAR_N, "west_exit_inner_share_stage1":
                          INNER_STAGE1, "south_cars_vs_d4": S_RATES_P1} if opts["shares"] else
                         {"east_shares": SHARES_E, "north_car_share": P_CAR_N, "south_cars_vs_d4": S_FACTOR})
        | {"west": "Poisson at the d5 rate of the same hour", "car_class": dataclasses.asdict(
            dataclasses.replace(ts.P1_CLASSES[ts.CAR], **opts.get("car", {})))},
        "discharge_diagnostic": {
            "what": "per second from -3 to 24 s around each east->west green start (sg5 with east_swap), mean "
                    "west-exit onsets (d9+d10) and d5 occupancy, over cycles whose last 5 s of red had d5 occupied "
                    ">= 3 s. real_queued: the queue judged on the logged d5; sim_queued: on the simulated d5. Each "
                    "selection is profiled on both sources, the same cycles. Not scored; used to fit the east flare "
                    "and the car class (fit_discharge.py).",
            "seconds": list(range(-3, 25)),
            **{sel: {src: {"cycles": int(v[2]), "west_onsets_per_s": [round(float(x), 3) for x in v[0] / max(v[2], 1)],
                           "d5_occupied": [round(float(x), 3) for x in v[1] / max(v[2], 1)]}
                     for src, v in d.items()} for sel, d in dis.items()}},
        "scored_hours": int(len(R)), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()},
        "detectors": res, "atspm": res_atspm, "pass": bool(ok),
        "runtime_s": round(time.time() - t0, 1),
    }
    # the record of each p1 rung goes to rungs/ (every rung is logged; the final physics gets the plain name)
    p = write(f"rungs/twin_january__{args.label}" if args.label else f"twin_january__{ts.VERSION}", out)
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
