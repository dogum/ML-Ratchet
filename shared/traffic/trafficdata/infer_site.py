"""Data gate, items 2 and 3: infer the Zurich site's stage table, intergreens and detector map from JANUARY 2019 only.

Writes shared/traffic/trafficdata/site_zurich.json. February is never read here (the loader is called with 'jan'
only, and the script asserts that every timestamp is in January).

    python -X utf8 shared/traffic/trafficdata/infer_site.py

Rules, written before the numbers were read and kept as written:
- A group is "active" in a second when no vehicle or pedestrian group shows code 8 (signals off).
- Two groups are COMPATIBLE if they were green together for at least 1 % of the smaller group's January green time;
  otherwise they CONFLICT, and any seconds they were green together are logged as glitches.
- A stage is a maximal set of mutually compatible groups (a maximal clique of the compatibility graph).
- The intergreen i -> j (conflicting i, j) is the time from the last second of green of i to the first second of
  green of j, over every January onset of j that follows an end of i within 120 s. The design value is the
  smallest gap seen in at least max(20, 0.1 % of n) transitions; rarer, shorter gaps are counted as glitches.
  Signal code 0 covers red, red-amber (1 s) and amber (3 s), so the value includes the amber.
- Minimum green: the same rule on each group's complete green durations (runs that start and end in active control).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from trafficdata import zurich  # noqa: E402

OUT = HERE / "site_zurich.json"
NG = zurich.N_SG

# Genser et al. 2023 (Data in Brief 48, 109117), Table 1; lanes from Fig. 3.
GROUPS = {
    1: ("vehicle+bike", "W", "E", "west approach, one lane eastbound"),
    2: ("vehicle+bike", "N", "W", "north approach, one lane southbound (shared stop line with sg3)"),
    3: ("bike", "N", "S", "north approach, bicycles straight on"),
    4: ("vehicle+bike", "E", "W", "east approach, one lane westbound (shared with sg5)"),
    5: ("vehicle+bike", "E", "N", "east approach, one lane westbound (shared with sg4)"),
    6: ("vehicle+bike", "S", "W/N/E", "south approach, northbound lane shared with the tram track"),
    7: ("pedestrian", "N/S", "N/S", "crossing on the west leg (Fig. 3)"),
    8: ("pedestrian", "W/E", "W/E", "crossing on the north leg (Fig. 3)"),
    9: ("pedestrian", "N/S", "N/S", "crossing on the east leg (Fig. 3)"),
    10: ("pedestrian", "W/E", "W/E", "crossing on the south leg (Fig. 3)"),
    11: ("tram", "S", "N", "northbound tram"),
    12: ("tram", "N", "S", "southbound tram, dedicated lane"),
}
# Table 2 (distance, side, modes, groups) and Fig. 3 (lane). Upstream distances are from the stop line; downstream
# distances are from the pedestrian crossing.
DETECTORS = {
    1: (220, "upstream", "tram", [12], "north leg, southbound tram track"),
    2: (50, "upstream", "tram", [12], "north leg, southbound tram track"),
    3: (1, "upstream", "tram", [12], "north leg, southbound tram track at the stop line"),
    4: (18, "upstream", "vehicle+bike", [2, 3], "north leg, southbound car/bike lane"),
    5: (43, "upstream", "vehicle+bike", [4, 5], "east leg, westbound approach lane"),
    6: (2, "upstream", "vehicle+tram+bike", [6, 11], "south leg, northbound lane on the tram track"),
    7: (15, "upstream", "vehicle+tram+bike", [6, 11], "south leg, northbound lane on the tram track"),
    8: (50, "downstream", "vehicle+tram+bike", [], "south leg, southbound exit on the tram track"),
    9: (10, "downstream", "vehicle+bike", [], "west leg, westbound exit, inner lane"),
    10: (10, "downstream", "vehicle+bike", [], "west leg, westbound exit, outer lane"),
}


def runs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.r_[0, x.astype(np.int8), 0]
    s = np.flatnonzero(np.diff(x))
    return s[::2], s[1::2]


def design_value(v: np.ndarray) -> tuple[int, int]:
    """Smallest value seen at least max(20, 0.1 % of n) times; and how many observations fall below it."""
    c = Counter(v.tolist())
    need = max(20, int(np.ceil(0.001 * len(v))))
    for k in sorted(c):
        if c[k] >= need:
            return int(k), int(sum(n for kk, n in c.items() if kk < k))
    return int(v.max()), 0


def cliques(adj: np.ndarray) -> list[list[int]]:
    out: list[list[int]] = []

    def bk(r, p, x):
        if not p and not x:
            out.append(sorted(r))
            return
        for v in list(p):
            nb = set(np.flatnonzero(adj[v]))
            bk(r | {v}, p & nb, x & nb)
            p = p - {v}
            x = x | {v}

    bk(set(), set(range(len(adj))), set())
    return sorted(out, key=lambda c: (-len(c), c))


def main() -> None:
    d = zurich.load("jan")
    t, sg, det = d["t"], d["sg"].astype(np.int16), d["det"].astype(np.int8)
    day = t.astype("datetime64[s]").astype("datetime64[M]")
    assert (day == np.datetime64("2019-01")).all(), "infer_site must only read January"
    n = len(t)
    cont = np.r_[True, np.diff(t) == 1]
    off = (sg[:, :10] == zurich.OFF).any(1)
    active = ~off
    G = (sg == 1) & active[:, None]
    active_days = active.sum() / 86400

    # --- night switch-off schedule
    a, b = runs(off)
    off_runs = [(int(a_), int(b_)) for a_, b_ in zip(a, b)]
    hod = lambda i: int(t[i] % 86400)  # local wall clock seconds of day  # noqa: E731
    nightly = [r for r in off_runs if r[1] - r[0] > 3600]
    other_off = [r for r in off_runs if r[1] - r[0] <= 3600]

    # --- green runs per group (complete runs only)
    gruns = {}
    for g in range(NG):
        a, b = runs(G[:, g])
        ok = (a > 0) & (b < n)
        ok &= np.array([active[i - 1] and cont[i] for i in a]) if len(a) else ok
        ok &= np.array([b_ < n and active[b_] and cont[b_] for b_ in b]) if len(b) else ok
        gruns[g] = (a[ok], b[ok])

    # --- compatibility
    Ga = G[active].astype(np.int64)
    green_s = Ga.sum(0)
    ov = Ga.T @ Ga
    compat = np.zeros((NG, NG), bool)
    glitch_overlap = {}
    for i in range(NG):
        for j in range(NG):
            if i == j:
                continue
            if ov[i, j] >= 0.01 * min(green_s[i], green_s[j]):
                compat[i, j] = True
            elif ov[i, j] > 0 and i < j:
                glitch_overlap[f"sg{i+1}-sg{j+1}"] = int(ov[i, j])

    # --- stages (maximal cliques) and their share of active time
    keys = (Ga * (1 << np.arange(NG))).sum(1)
    combo = Counter(keys.tolist())
    tot = sum(combo.values())
    stages = []
    for c in cliques(compat):
        mask = sum(1 << g for g in c)
        inside = sum(v for k, v in combo.items() if k and (k & ~mask) == 0)
        stages.append({"groups": [int(g) + 1 for g in c], "share_of_active_time_subset": round(inside / tot, 4)})
    combos = []
    for k, v in combo.most_common():
        if v / tot < 0.001:
            break
        combos.append({"green": [g + 1 for g in range(NG) if k >> g & 1], "share": round(v / tot, 4)})

    # --- intergreens
    ig = {}
    for i in range(NG):
        for j in range(NG):
            if i == j or compat[i, j]:
                continue
            e = gruns[i][1]
            s = gruns[j][0]
            k = np.searchsorted(e, s, side="right") - 1
            m = k >= 0
            gap = (s[m] - e[k[m]])
            gap = gap[gap < 120]
            if len(gap) < 20:
                continue
            val, below = design_value(gap)
            ig[f"{i+1}->{j+1}"] = {"from": i + 1, "to": j + 1, "intergreen_s": val, "n": int(len(gap)),
                                   "raw_min_s": int(gap.min()), "glitches_below": below,
                                   "p5_s": float(np.percentile(gap, 5)), "median_s": float(np.median(gap))}

    # --- green durations
    greens = {}
    for g in range(NG):
        dur = gruns[g][1] - gruns[g][0]
        val, below = design_value(dur)
        greens[f"sg{g+1}"] = {"n": int(len(dur)), "per_active_day": round(len(dur) / active_days, 1),
                              "min_green_s": val, "raw_min_s": int(dur.min()), "glitches_below": below,
                              "p5_s": float(np.percentile(dur, 5)), "median_s": float(np.median(dur)),
                              "p95_s": float(np.percentile(dur, 95)), "max_s": int(dur.max())}

    # --- cycle: onset of the east-west side to the next one
    ew = G[:, [0, 3, 4]].any(1)
    st = np.flatnonzero(ew[1:] & ~ew[:-1]) + 1
    cl = np.diff(st)
    cl = cl[cl < 300]

    # --- detectors
    hour = (t % 86400) // 3600
    veh = [0, 1, 2, 3, 4, 5, 10, 11]
    vcode = (G[:, veh] * (1 << np.arange(len(veh)))).sum(1)
    lag = 3
    vlag = np.roll(vcode, lag)
    daytime = active & (hour >= 7) & (hour < 19)
    dets = {}
    for k in range(zurich.N_DET):
        x = det[:, k]
        a, b = runs(x)
        L = b - a
        onset = np.r_[0, (x[1:] == 1) & (x[:-1] == 0)].astype(bool)
        resp = []
        for c in np.unique(vlag[daytime]):
            m = daytime & (vlag == c)
            if m.sum() < 20000:
                continue
            resp.append({"green_3s_before": [veh[i] + 1 for i in range(len(veh)) if c >> i & 1],
                         "onsets_per_h": round(float(onset[m].sum() / m.sum() * 3600), 1)})
        resp.sort(key=lambda r: -r["onsets_per_h"])
        prof = [round(float(onset[active & (hour == h)].sum() / max(1, (active & (hour == h)).sum()) * 3600), 1)
                for h in range(24)]
        dist, side, modes, groups, lane = DETECTORS[k + 1]
        dets[f"d{k+1}"] = {"distance_m": dist, "measured_from": "stop line" if side == "upstream"
                           else "pedestrian crossing", "side": side, "modes_per_paper": modes,
                           "groups_per_paper": groups, "lane": lane,
                           "pulses_per_active_day": round(len(L) / active_days, 1),
                           "occupancy_active": round(float(x[active].mean()), 4),
                           "pulse_s": {"p10": float(np.percentile(L, 10)), "median": float(np.median(L)),
                                       "p90": float(np.percentile(L, 90)), "max": int(L.max()),
                                       "share_ge_10s": round(float(np.mean(L >= 10)), 3)},
                           "onsets_per_h_by_hour": prof,
                           "daytime_response": resp}

    out = {
        "site": "zurich",
        "source": "doi 10.3929/ethz-b-000556642 (Genser et al.); layout: Data in Brief 48, 109117, Table 1-2, Fig. 3",
        "derived_from": "January 2019 only (dev). February was not read.",
        "rules": __doc__.split("Rules, written before the numbers were read and kept as written:\n")[1].strip(),
        "coverage": {"rows": int(n), "first": str(t[0].astype("datetime64[s]")),
                     "last": str(t[-1].astype("datetime64[s]")), "missing_s": int((np.diff(t) - 1).sum()),
                     "active_control_share": round(float(active.mean()), 4),
                     "active_days": round(float(active_days), 2)},
        "signal_codes": {"0": "red, red-amber (1 s) or amber (3 s)", "1": "green",
                         "8": "signals switched off (not in the paper; nightly and one daytime episode)"},
        "night_off": {"nights": len(nightly),
                      "start_local_s_of_day_median": int(np.median([hod(r[0]) for r in nightly])),
                      "end_local_s_of_day_median": int(np.median([hod(r[1]) for r in nightly])),
                      "duration_s_median": int(np.median([r[1] - r[0] for r in nightly])),
                      "other_episodes": [{"start": str(t[r[0]].astype("datetime64[s]")), "duration_s": r[1] - r[0]}
                                         for r in other_off]},
        "groups": {f"sg{g}": {"mode": v[0], "from": v[1], "to": v[2], "where": v[3]} for g, v in GROUPS.items()},
        "green_seconds_active": {f"sg{g+1}": int(green_s[g]) for g in range(NG)},
        "conflict_matrix": (~compat & ~np.eye(NG, dtype=bool)).astype(int).tolist(),
        "conflict_note": "1 = the two groups were never (or < 1 % of the smaller group's green time) green together",
        "glitch_overlap_s": glitch_overlap,
        "stages": stages,
        "green_combinations": combos,
        "intergreens": ig,
        "greens": greens,
        "cycle_ew_onset_to_onset_s": {"n": int(len(cl)), "p5": float(np.percentile(cl, 5)),
                                      "median": float(np.median(cl)), "p95": float(np.percentile(cl, 95))},
        "detectors": dets,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    print("stages:", [(s["groups"], s["share_of_active_time_subset"]) for s in stages])
    print("glitch overlaps:", glitch_overlap)
    for k, v in ig.items():
        print(f"IG {k}: {v['intergreen_s']} s (raw min {v['raw_min_s']}, {v['glitches_below']} below, n {v['n']})")
    for k, v in greens.items():
        print(f"{k}: min green {v['min_green_s']} s (raw {v['raw_min_s']}, {v['glitches_below']} below), "
              f"median {v['median_s']}, n/day {v['per_active_day']}")


if __name__ == "__main__":
    main()
