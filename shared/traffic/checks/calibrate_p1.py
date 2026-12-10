"""p1 calibration statistics, January only (dev). February is never read.

Every number TrafficSim p1 is fitted to comes from here; P1_PLAN.md and the code comments cite this record
(rungs/calib_p1_january.json). The fits that need the simulator (tram detected length, the southbound platform) run
it on a single tram, not on the twin replay.

1. Trams. Southbound free passes over d2 (sg12 green, reaching d3 within 15 s): mean pulse length and the d2 -> d3
   speed (49 m). A loop sees `det_len` m of a tram: the value whose simulated pass matches the mean pulse.
1b. Southbound trams through the junction. d3 sits 1 m before the stop line; its pulses for the same free passes, with
   sg12 green throughout, are longer than d2's: trams slow for the junction. The tram's speed cap in the box (the
   movement's `vturn`) is the value whose simulated d3 pulse matches. d3 is then a calibration loop.
2. Southbound platform. d3 -> d8 onset lag (83 m) and the d8 pulse length; the stop position (on the exit lane) is
   the one whose simulated d8 pulse matches, and the dwell then makes up the lag.
3. Northbound platform. d7 pulse lengths by sg11's state at the pulse onset, and the d7 -> d6 onset lag.
4. East groups. When sg5 and sg1 turn green relative to sg4, and the west-exit onset rate (d9 + d10) by second after
   the start and the end of sg4's and of sg5's green.
5. West-exit shares. Each d9/d10 onset is put to the stage whose car groups were green most recently within 10 s
   (stage 2: sg4 or sg5; stage 1: sg2 or sg6): the east->west share of d5 and the inner share of each stage.
6. North cars at night. Lone d4 passes (21-06 h; no other d4 onset within 60 s, no d5 onset from 90 s before to
   40 s after) against random lone seconds: how often a west-exit onset follows within 3-60 s, and on which lane.
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np

from _common import HERE, LOOP_READING, loop_rows, trafficsim as ts, write

sys.path.insert(0, str(HERE.parent))
from trafficdata import zurich  # noqa: E402
from trafficsim import sites  # noqa: E402


def runs(x):
    x = np.r_[0, x.astype(np.int8), 0]
    s = np.flatnonzero(np.diff(x))
    return s[::2], s[1::2]


def onsets(x):
    x = x.astype(np.int8)
    return np.r_[x[0] == 1, (x[1:] == 1) & (x[:-1] == 0)].astype(np.int8)


def starts(g):
    return np.flatnonzero((g[1:] == 1) & (g[:-1] == 0)) + 1


def ends(g):
    return np.flatnonzero((g[1:] == 0) & (g[:-1] == 1)) + 1


def sim_pulses(site, cls, det_name, n=40, cmd_groups=None, steps=150, seed=0, stop=None, lag_from=None, move=0):
    """Simulated pulses (read as the logged rows are, LOOP_READING) on one loop for lone vehicles of one movement,
    random sub-second phases: rows of
    (onset, length), or with lag_from (another loop) rows of (onset lag from that loop's onset, length)."""
    rng = np.random.default_rng(seed)
    names = [d["name"] for d in site.dets]
    k = names.index(det_name)
    k0 = names.index(lag_from) if lag_from else None
    out = []
    for ph in rng.uniform(0, 1, n):
        sim = ts.Sim(site)
        cmd = np.zeros((steps, len(site.groups)), int)
        for g in cmd_groups or []:
            sim.force_signal(g, ts.GREEN)
            cmd[:, g] = 1
        a = ts.arrivals([ph], move if stop is None else stop["move"], cls)
        if stop is not None:
            a["stop_exit"] = 1; a["stop_x"] = stop["x"]; a["stop_dwell"] = stop["dwell"]  # noqa: E702
        sim.add_arrivals(a)
        da, dn, _ = sim.run(cmd)
        rows = loop_rows(da, dn)
        s0, s1 = runs(rows[:, k])
        ref = runs(rows[:, k0])[0][0] if k0 is not None else 0
        out.append((s0[0] - ref, s1[0] - s0[0]) if len(s0) else (np.nan, np.nan))
    return np.array(out)


def main():
    d = zurich.load("jan")
    assert (d["t"].astype("datetime64[s]").astype("datetime64[M]") == np.datetime64("2019-01")).all()
    t, sg, det = d["t"], d["sg"].astype(np.int16), d["det"].astype(np.uint8)
    act = ~(sg[:, :10] == zurich.OFF).any(1)
    G = (sg == 1).astype(np.int8)
    n = len(sg)
    days = act.sum() / 86400
    rec = {"data": "ETH Zurich intersection, January 2019 (dev) only", "active_days": round(float(days), 2),
           "loop_reading": LOOP_READING}

    # 0. how the logged rows read a loop: pulse lengths of the car loops (1 s pulses rule out 'any')
    rec["loop_pulse_lengths"] = {}
    for k in range(10):
        a, b = runs(det[:, k])
        L = b - a
        rec["loop_pulse_lengths"][f"d{k + 1}"] = {
            "pulses": int(len(L)), "mean_s": round(float(L.mean()), 3),
            "share_1_2_3_4_5_6plus_s": [round(float(x), 4) for x in np.bincount(np.minimum(L, 6), minlength=7)[1:7] / len(L)]}

    # 1. trams over d2 -> d3
    a2, b2 = runs(det[:, 1])
    a3, b3 = runs(det[:, 2])
    j = np.searchsorted(a3, a2)
    lag = np.where(j < len(a3), a3[np.minimum(j, len(a3) - 1)] - a2, 99)
    free = (G[a2, 11] == 1) & (lag > 0) & (lag < 15)
    v_obs = 49.0 / float(np.median(lag[free]))
    mean_pulse = float((b2 - a2)[free].mean())
    one = sites.single_lane(l_in=300.0, loops=False)
    one.dets = [{"name": "x", "lane": 0, "x0": 300.0 - 50.0 - sites.LOOP_LEN, "len": sites.LOOP_LEN}]
    fit = {}
    for dl in (8.0, 10.0, 12.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0, 22.0, 36.0):
        tram = ts.VehClass(ts.TRAM, 36.0, 1.5, 3.0, 1.0, 1.2, v_obs / one.lanes[0]["vmax"], 0.0, dl)
        fit[dl] = round(float(np.nanmean(sim_pulses(one, tram, "x", n=100, cmd_groups=[0], steps=80)[:, 1])), 3)
    best = min(fit, key=lambda k: abs(fit[k] - mean_pulse))
    rec["tram_detected_length"] = {
        "free_passes": int(free.sum()), "mean_d2_pulse_s": round(mean_pulse, 3),
        "median_d2_d3_lag_s": float(np.median(lag[free])), "speed_m_s": round(v_obs, 2),
        "sim_mean_pulse_by_det_len_m": fit, "det_len_m": best, "in_code": ts.P1_CLASSES[ts.TRAM].det_len}

    # 1b. southbound trams slow for the junction: d3 pulses of the same passes, sg12 green throughout
    k3 = np.minimum(j, len(a3) - 1)[free]
    L3 = (b3 - a3)[k3]
    thru = np.array([bool(G[a:b + 1, 11].all()) for a, b in zip(a3[k3], b3[k3])])
    target3 = float(L3[thru].mean())
    z = sites.zurich()
    mv = {m["name"]: i for i, m in enumerate(z.moves)}
    in_code_vt = z.moves[mv["N-S tram"]]["vturn"]
    tram = dataclasses.replace(ts.P1_CLASSES[ts.TRAM], det_len=best)   # the length just fitted
    box_fit = {}
    for vt in (0.0, 4.5, 5.0, 5.5, 5.75, 6.0, 6.5, 7.0):
        z.moves[mv["N-S tram"]]["vturn"] = vt
        r = sim_pulses(z, tram, "d3", n=40, cmd_groups=[11], move=mv["N-S tram"])
        box_fit[vt] = round(float(np.nanmean(r[:, 1])), 3)
    vt_best = min(box_fit, key=lambda k: abs(box_fit[k] - target3))
    z.moves[mv["N-S tram"]]["vturn"] = vt_best                           # and the platform fit below uses it
    rec["tram_junction_speed_south"] = {
        "passes_green_throughout": int(thru.sum()), "mean_d3_pulse_s": round(target3, 3),
        "d3_pulse_s_1_to_8": np.bincount(np.minimum(L3[thru], 8), minlength=9)[1:9].tolist(),
        "sim_mean_d3_pulse_by_vturn_m_s": box_fit, "vturn_m_s": vt_best, "in_code": in_code_vt}

    # 2. southbound platform on the exit lane, d3 -> d8
    a8, b8 = runs(det[:, 7])
    j = np.searchsorted(a8, a3)
    lag38 = np.where(j < len(a8), a8[np.minimum(j, len(a8) - 1)] - a3, 999)
    ok = (lag38 > 0) & (lag38 < 60)
    L8 = b8 - a8
    target8 = float(L8[L8 < 10].mean())          # pulling away; the 6 % of 10 s or more are trams standing on d8
    stop_fit, dwell_fit = {}, {}
    for x in (32.0, 36.0, 40.0, 42.0, 44.0, 46.0, 48.0):
        r = sim_pulses(z, tram, "d8", n=40, cmd_groups=[11], stop={"move": mv["N-S tram"], "x": x, "dwell": 0.1})
        stop_fit[x] = round(float(np.nanmean(r[:, 1])), 3)
    x_best = min(stop_fit, key=lambda k: abs(stop_fit[k] - target8))
    for dw in (10.0, 12.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0):
        r = sim_pulses(z, tram, "d8", n=20, cmd_groups=[11], stop={"move": mv["N-S tram"], "x": x_best, "dwell": dw},
                       lag_from="d3")
        dwell_fit[dw] = round(float(np.nanmedian(r[:, 0])), 2)
    lag_med = float(np.median(lag38[ok]))
    rec["tram_platform_south"] = {
        "paired_share": round(float(ok.mean()), 3),
        "d3_d8_lag_s_p10_50_90": np.percentile(lag38[ok], [10, 50, 90]).tolist(),
        "d8_pulse_s_1_to_10": np.bincount(np.minimum(L8, 10))[1:11].tolist(),
        "mean_d8_pulse_under_10s": round(target8, 3),
        "sim_d8_pulse_by_stop_x_m": stop_fit, "stop_x_m": x_best,
        "sim_median_d3_d8_lag_by_dwell_s": dwell_fit,
        "dwell_s": min(dwell_fit, key=lambda k: abs(dwell_fit[k] - lag_med)),
        "in_code": sites.ZURICH_TRAM_STOPS["N-S tram"]}

    # 3. northbound platform, d7 and d6
    a7, b7 = runs(det[:, 6])
    a6, _ = runs(det[:, 5])
    long7 = (b7 - a7) >= 10
    j = np.searchsorted(a6, a7[long7])
    lag76 = a6[np.minimum(j, len(a6) - 1)] - a7[long7]
    rec["tram_platform_north"] = {
        "d7_pulses_ge_10s_share": round(float(long7.mean()), 3),
        "median_d7_pulse_s_sg11_green_at_onset": float(np.median((b7 - a7)[long7 & (G[a7, 10] == 1)])),
        "median_d7_pulse_s_sg11_red_at_onset": float(np.median((b7 - a7)[long7 & (G[a7, 10] == 0)])),
        "median_d7_to_d6_onset_s": float(np.median(lag76[(lag76 > 0) & (lag76 < 120)])),
        "in_code": sites.ZURICH_TRAM_STOPS["S-N tram"]}

    # 4. east groups: start offsets and west-exit onsets around sg4's and sg5's green
    o9, o10, o5, o4 = onsets(det[:, 8]), onsets(det[:, 9]), onsets(det[:, 4]), onsets(det[:, 3])
    west = o9 + o10
    s4 = starts(G[:, 3])
    off = {}
    for g in (0, 4):
        sg_ = starts(G[:, g])
        j = np.searchsorted(sg_, s4 - 10)
        dd = sg_[np.minimum(j, len(sg_) - 1)] - s4
        u, c = np.unique(dd[np.abs(dd) < 10], return_counts=True)
        off[f"sg{g + 1}_start_minus_sg4_start_s"] = {int(a): int(b) for a, b in zip(u, c)}
    K = np.arange(-3, 16)
    prof = {}
    for g in (3, 4):
        for kind, ev in (("start", starts(G[:, g])), ("end", ends(G[:, g]))):
            ev = ev[(ev > 10) & (ev < n - 20)]
            ev = ev[act[ev]]
            prof[f"sg{g + 1}_{kind}"] = [round(float(x), 3) for x in west[ev[:, None] + K[None, :]].mean(0)]
    rec["east_groups"] = {**off, "west_exit_onsets_per_s_seconds": K.tolist(), **prof,
                          "reading": "west-exit onsets begin 5 s after sg5's green starts (2 s after sg4's) and end "
                                     "about 6 s after sg5's green ends (4 s after sg4's): sg5 releases east->west"}

    # 5. west-exit shares by stage window
    def last_true(mask):
        idx = np.where(mask, np.arange(n), -10 ** 9)
        return np.maximum.accumulate(idx)
    L2, L1 = last_true(G[:, 3].astype(bool) | G[:, 4].astype(bool)), last_true(G[:, 1].astype(bool) |
                                                                              G[:, 5].astype(bool))
    att = {}
    for name, o in (("d9", o9), ("d10", o10)):
        oo = np.flatnonzero(o)
        oo = oo[act[oo] & (oo > 20)]
        a_2, a_1 = oo - L2[oo - 2], oo - L1[oo - 2]
        in2, in1 = a_2 <= 10, a_1 <= 10
        p2 = in2 & (~in1 | (a_2 < a_1))
        p1 = in1 & ~p2
        att[name] = {"stage2_per_day": round(float(p2.sum() / days), 1), "stage1_per_day": round(float(p1.sum() / days), 1),
                     "neither_per_day": round(float((~in2 & ~in1).sum() / days), 1)}
    d5_day = float(o5[act].sum() / days)
    d4_day = float(o4[act].sum() / days)
    w2 = att["d9"]["stage2_per_day"] + att["d10"]["stage2_per_day"]
    w1 = att["d9"]["stage1_per_day"] + att["d10"]["stage1_per_day"]
    rec["west_exit_shares"] = {
        **att, "d5_onsets_per_day": round(d5_day, 1), "d4_onsets_per_day": round(d4_day, 1),
        "east_to_west_share_of_d5": round(w2 / d5_day, 3),
        "stage2_inner_share": round(att["d9"]["stage2_per_day"] / w2, 3),
        "stage1_west_per_day": round(w1, 1), "stage1_inner_share": round(att["d9"]["stage1_per_day"] / w1, 3),
        "stage1_west_vs_d4": round(w1 / d4_day, 3)}

    # 6. lone north-approach cars at night
    hr = (t % 86400) // 3600
    night = (hr <= 5) | (hr >= 21)
    c4, c5, c9, c10 = (np.r_[0, np.cumsum(x)] for x in (o4, o5, o9, o10))

    def win(c, a, b):
        return c[np.clip(b, 0, n)] - c[np.clip(a, 0, n)]

    def follow(idx):
        w9, w10 = win(c9, idx + 3, idx + 60) > 0, win(c10, idx + 3, idx + 60) > 0
        return {"n": int(len(idx)), "d9_only": round(float(np.mean(w9 & ~w10)), 3),
                "d10_only": round(float(np.mean(w10 & ~w9)), 3), "both": round(float(np.mean(w9 & w10)), 3),
                "none": round(float(np.mean(~w9 & ~w10)), 3)}
    idx = np.flatnonzero(o4.astype(bool) & night)
    idx = idx[(idx > 120) & (idx < n - 120)]
    idx = idx[(win(c4, idx - 60, idx + 60) == 1) & (win(c5, idx - 90, idx + 40) == 0) & act[idx]]
    rng = np.random.default_rng(0)
    cb = rng.choice(np.flatnonzero(night & act), 200000, replace=False)
    cb = cb[(cb > 120) & (cb < n - 120)]
    cb = cb[(win(c4, cb - 60, cb + 60) == 0) & (win(c5, cb - 90, cb + 40) == 0)]
    fp, fb = follow(idx), follow(cb)
    rec["north_cars_night"] = {
        "lone_d4_pass": fp, "baseline": fb,
        "share_followed_by_a_west_exit_onset": round(1 - fp["none"] / fb["none"], 3),
        "excess_inner": round(fp["d9_only"] + fp["both"] - fb["d9_only"] - fb["both"], 3),
        "excess_outer": round(fp["d10_only"] + fp["both"] - fb["d10_only"] - fb["both"], 3)}
    print(write("rungs/calib_p1_january", rec))
    for k, v in rec.items():
        print(k, v)


if __name__ == "__main__":
    main()
