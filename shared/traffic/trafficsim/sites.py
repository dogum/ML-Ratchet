"""Site geometries for TrafficSim.

Lane coordinates: an approach lane runs from 0 (upstream end) to its length (the stop line). An exit lane starts at
0 at the far edge of the intersection box (after the pedestrian crossing); a vehicle crossing the stop line enters
it at -box. Loop positions: upstream loops are given as metres from the stop line to the loop's downstream edge;
downstream loops as metres from the pedestrian crossing to the loop's upstream edge (Genser et al. 2023, Table 2).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import APPROACH, EXIT, FEED, Site

KMH = 1 / 3.6
LOOP_LEN = 2.0   # m; the article gives no loop lengths (p1 fits them from pulse durations)
DATA = Path(__file__).resolve().parents[1] / "trafficdata"


def single_lane(l_in: float = 300.0, box: float = 15.0, l_out: float = 100.0, vmax: float = 50 * KMH,
                loops: bool = True) -> Site:
    """One approach lane, one signal group, one exit lane. Loops 20 m upstream of the stop line and 10 m past it."""
    dets = [{"name": "up20", "lane": 0, "x0": l_in - 20.0 - LOOP_LEN, "len": LOOP_LEN},
            {"name": "down10", "lane": 1, "x0": 10.0, "len": LOOP_LEN}] if loops else []
    return Site(
        name="single_lane",
        lanes=[{"name": "in", "kind": APPROACH, "len": l_in, "vmax": vmax},
               {"name": "out", "kind": EXIT, "len": l_out, "vmax": vmax}],
        moves=[{"name": "through", "from": 0, "to": 1, "group": 0, "box": box, "vturn": 0.0}],
        groups=["g1"], dets=dets)


# p1l: southbound trams cross the junction at 5.75 m/s (21 km/h). Their d3 pulses (1 m before the stop line) last
# 3.205 s on average when sg12 stays green, against 2.455 s at d2 (50 m up): they slow for the junction
# (checks/calibrate_p1.py item 1b, rungs/calib_p1_january.json).
TRAM_JUNCTION_V_SOUTH = 5.75
# p1m: the east flare length (m), fitted with the car class on January's queue discharge (checks/fit_discharge.py,
# criterion 2, rungs/fit_discharge__p1m.json). The unconstrained best of 35 candidates (no flare, cars at a 3.5 m/s2)
# passed the twin but failed the discharge, Webster and SUMO checks, as does every a >= 1.5 tried. Of the candidates
# that pass the twin and every check, 30 m with the textbook car (a 1.0) ranks best: cars waiting for sg4 (east->north)
# get their own 30 m lane before the stop line and no longer hold the east->west queue.
ZURICH_EAST_FLARE = 30.0


def zurich(south_split: bool = True, east_swap: bool = True, east_flare: float | None = None,
           tram_junction_v: float = TRAM_JUNCTION_V_SOUTH) -> Site:
    """The ETH Zurich intersection (Fig. 3 of Genser et al. 2023). Groups sg1..sg12 are indices 0..11.

    Simplifications, all on the card: one lane per approach; no lane changes; the two westbound exit lanes are
    reached by fixed movement choice; trams are long IDM vehicles; bicycles going straight on from the north (sg3)
    share the north approach lane with sg2's cars.

    south_split (p1, default): the northbound tram has its own approach lane, carrying d6 and d7, and both trams
    have their own exit lanes (the southbound one carries d8). In January d6-d8 pulse about 330 times a day, as the
    trams do, and d6 sees about 2 other vehicles an hour (trafficdata/GATE.md). p0 (south_split=False) put sg6's
    cars on the tram's lane and both tram exits on the car exits, so cars drove over d6-d8.

    east_swap (p1, default): sg5 releases east->west and sg4 east->north, the reverse of the article's table. In
    January sg5 turns green 3 s before sg4 in 83 % of cycles. The west-exit loops (44 m past the east stop line) start
    pulsing 5 s after sg5's green starts but only 2 s after sg4's, too soon for a car starting from the line, and they
    stop about 6 s after sg5's green ends (amber plus the crossing) but 4 s after sg4's.

    east_flare (p1, m; 0 = none): the east approach is one lane (carrying d5, 43 m up) that splits east_flare m
    before the stop line into an east->west lane (sg5) and an east->north lane (sg4), so a car waiting for one signal
    does not hold up the other movement. With one shared lane and January's demand, east->north cars waiting for
    sg4 (3 s after sg5) held east->west cars and d5 was occupied 3 times as often as logged. Default: ZURICH_EAST_FLARE.

    tram_junction_v (p1, m/s; 0 = none): the southbound tram's speed cap through the junction (TRAM_JUNCTION_V_SOUTH).
    """
    if east_flare is None:
        east_flare = ZURICH_EAST_FLARE
    assert 0.0 <= east_flare < 43.0, "d5 (43-45 m up) must stay on the single-lane section"
    L_IN, L_OUT = 300.0, 100.0
    v50, v30 = 50 * KMH, 30 * KMH
    lanes = [
        {"name": "W_in", "kind": APPROACH, "len": L_IN, "vmax": v50},        # 0  sg1
        {"name": "N_in", "kind": APPROACH, "len": L_IN, "vmax": v30},        # 1  sg2, sg3
        {"name": "E_in", "kind": APPROACH, "len": L_IN, "vmax": v50},        # 2  sg5 E->W, sg4 E->N (p1)
        {"name": "S_in", "kind": APPROACH, "len": L_IN, "vmax": v30},        # 3  sg6 (p0: and sg11, d6, d7)
        {"name": "N_tram_in", "kind": APPROACH, "len": L_IN, "vmax": v30},   # 4  sg12
        {"name": "W_out_inner", "kind": EXIT, "len": L_OUT, "vmax": v50},    # 5  d9
        {"name": "W_out_outer", "kind": EXIT, "len": L_OUT, "vmax": v50},    # 6  d10
        {"name": "E_out", "kind": EXIT, "len": L_OUT, "vmax": v50},          # 7
        {"name": "N_out", "kind": EXIT, "len": L_OUT, "vmax": v30},          # 8
        {"name": "S_out", "kind": EXIT, "len": L_OUT, "vmax": v30},          # 9  p0: d8 (on the tram track)
    ]
    if south_split:
        lanes += [
            {"name": "S_tram_in", "kind": APPROACH, "len": L_IN, "vmax": v30},   # 10 sg11, d6 and d7
            {"name": "N_tram_out", "kind": EXIT, "len": L_OUT, "vmax": v30},     # 11
            {"name": "S_tram_out", "kind": EXIT, "len": L_OUT, "vmax": v30},     # 12 d8
        ]
    s_tram_in, n_tram_out, s_tram_out = (10, 11, 12) if south_split else (3, 8, 9)
    e_w_in = e_n_in = 2
    if east_flare > 0.0:
        lanes[2] = {**lanes[2], "kind": FEED, "len": L_IN - east_flare}
        e_w_in, e_n_in = len(lanes), len(lanes) + 1
        lanes += [{"name": "E_in_W", "kind": APPROACH, "len": east_flare, "vmax": v50, "up": 2},   # sg5
                  {"name": "E_in_N", "kind": APPROACH, "len": east_flare, "vmax": v50, "up": 2}]   # sg4
    R, LT = 5.5, 7.0   # m/s turn caps: right turn about 20 km/h, left turn about 25 km/h
    g_ew, g_en = (4, 3) if east_swap else (3, 4)
    moves = [
        {"name": "W-E", "from": 0, "to": 7, "group": 0, "box": 32.0, "vturn": 0.0},
        {"name": "N-W outer", "from": 1, "to": 6, "group": 1, "box": 18.0, "vturn": R},
        {"name": "N-S bike", "from": 1, "to": 9, "group": 2, "box": 32.0, "vturn": 0.0},
        {"name": "E-W inner", "from": e_w_in, "to": 5, "group": g_ew, "box": 32.0, "vturn": 0.0},
        {"name": "E-W outer", "from": e_w_in, "to": 6, "group": g_ew, "box": 32.0, "vturn": 0.0},
        {"name": "E-N", "from": e_n_in, "to": 8, "group": g_en, "box": 18.0, "vturn": R},
        {"name": "S-W inner", "from": 3, "to": 5, "group": 5, "box": 28.0, "vturn": LT},
        {"name": "S-N", "from": 3, "to": 8, "group": 5, "box": 32.0, "vturn": 0.0},
        {"name": "S-E", "from": 3, "to": 7, "group": 5, "box": 18.0, "vturn": R},
        {"name": "S-N tram", "from": s_tram_in, "to": n_tram_out, "group": 10, "box": 32.0, "vturn": 0.0},
        {"name": "N-S tram", "from": 4, "to": s_tram_out, "group": 11, "box": 32.0, "vturn": tram_junction_v},
        # p1: January's west-exit loops show both stage-1 movements using both lanes (61 % inner)
        {"name": "N-W inner", "from": 1, "to": 5, "group": 1, "box": 18.0, "vturn": R},
        {"name": "S-W outer", "from": 3, "to": 6, "group": 5, "box": 28.0, "vturn": LT},
    ]
    up = lambda lane, m: {"lane": lane, "x0": L_IN - m - LOOP_LEN, "len": LOOP_LEN}  # noqa: E731
    down = lambda lane, m: {"lane": lane, "x0": m, "len": LOOP_LEN}  # noqa: E731
    dets = [
        {"name": "d1", **up(4, 220)}, {"name": "d2", **up(4, 50)}, {"name": "d3", **up(4, 1)},
        {"name": "d4", **up(1, 18)}, {"name": "d5", **up(2, 43)}, {"name": "d6", **up(s_tram_in, 2)},
        {"name": "d7", **up(s_tram_in, 15)}, {"name": "d8", **down(s_tram_out, 50)}, {"name": "d9", **down(5, 10)},
        {"name": "d10", **down(6, 10)},
    ]
    return Site(name="zurich", lanes=lanes, moves=moves, groups=[f"sg{i}" for i in range(1, 13)], dets=dets)


# p1: the tram platforms on the south leg, fitted on January (P1_PLAN.md). Both have the front of the tram where it halts.
# - Northbound (S-N tram), near side: its long d7 pulses (median 28 s) are the same whether sg11 was green or red on
#   arrival, and d6 follows 27 s after d7's onset, so the tram stands over d7 and clears d6. Front 5 m before the
#   stop line; it leaves when the logged d7 pulse ends (d7 is a demand loop), so it has no fixed dwell here.
# - Southbound (N-S tram), far side, on its exit lane: d3 -> d8 (83 m) takes a median 34 s, though trams pass d3 at
#   speed. A stop 44 m into the exit matches the 4.1 s d8 pulses of trams pulling away; a 12 s dwell then gives the
#   34 s (p1l: the latched loop reading and the junction speed; p1j had 14 s, p1d 46 m and 15 s). So d8 is a
#   calibration loop, not an independent check.
ZURICH_TRAM_STOPS = {
    "S-N tram": {"exit": False, "x_from_stopline_m": 5.0, "dwell_s": None},
    "N-S tram": {"exit": True, "x_m": 44.0, "dwell_s": 12.0},
}


def zurich_plan():
    """The stage table, intergreens and minimum greens inferred from January (trafficdata/site_zurich.json)."""
    from . import MAX_GROUPS, TSPlan
    s = json.loads((DATA / "site_zurich.json").read_text(encoding="utf-8"))
    P = TSPlan()
    P.n_stages = len(s["stages"])
    for k, st in enumerate(s["stages"]):
        P.stage_groups[k] = sum(1 << (g - 1) for g in st["groups"])
    for i in range(MAX_GROUPS):
        for j in range(MAX_GROUPS):
            P.ig[i][j] = -1
    for v in s["intergreens"].values():
        P.ig[v["from"] - 1][v["to"] - 1] = v["intergreen_s"]
    conflict = s["conflict_matrix"]
    for i in range(12):            # conflicting pairs with too few transitions to measure: keep them apart (6 s)
        for j in range(12):
            if i != j and conflict[i][j] and P.ig[i][j] < 0:
                P.ig[i][j] = 6
    for g in range(12):
        P.min_green[g] = s["greens"][f"sg{g + 1}"]["min_green_s"]
    P.on_call = (1 << 10) | (1 << 11)
    names = ["+".join(str(g) for g in st["groups"]) for st in s["stages"]]
    return P, names
