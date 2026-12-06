"""Site geometries for TrafficSim.

Lane coordinates: an approach lane runs from 0 (upstream end) to its length (the stop line). An exit lane starts at
0 at the far edge of the intersection box (after the pedestrian crossing); a vehicle crossing the stop line enters
it at -box. Loop positions: upstream loops are given as metres from the stop line to the loop's downstream edge;
downstream loops as metres from the pedestrian crossing to the loop's upstream edge (Genser et al. 2023, Table 2).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import APPROACH, EXIT, Site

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


def zurich() -> Site:
    """The ETH Zurich intersection (Fig. 3 of Genser et al. 2023). Groups sg1..sg12 are indices 0..11.

    Simplifications for p0, all on the card: one lane per approach (as drawn); no lane changes; the two westbound
    exit lanes are reached by fixed movement choice; trams are long IDM vehicles on their own lanes, except on the
    south approach, where the northbound tram shares the lane with sg6's cars (as drawn); bicycles going straight on
    from the north (sg3) share the north approach lane with sg2's cars.
    """
    L_IN, L_OUT = 300.0, 100.0
    v50, v30 = 50 * KMH, 30 * KMH
    lanes = [
        {"name": "W_in", "kind": APPROACH, "len": L_IN, "vmax": v50},        # 0  sg1
        {"name": "N_in", "kind": APPROACH, "len": L_IN, "vmax": v30},        # 1  sg2, sg3
        {"name": "E_in", "kind": APPROACH, "len": L_IN, "vmax": v50},        # 2  sg4, sg5
        {"name": "S_in", "kind": APPROACH, "len": L_IN, "vmax": v30},        # 3  sg6, sg11 (shared with the tram)
        {"name": "N_tram_in", "kind": APPROACH, "len": L_IN, "vmax": v30},   # 4  sg12
        {"name": "W_out_inner", "kind": EXIT, "len": L_OUT, "vmax": v50},    # 5  d9
        {"name": "W_out_outer", "kind": EXIT, "len": L_OUT, "vmax": v50},    # 6  d10
        {"name": "E_out", "kind": EXIT, "len": L_OUT, "vmax": v50},          # 7
        {"name": "N_out", "kind": EXIT, "len": L_OUT, "vmax": v30},          # 8
        {"name": "S_out", "kind": EXIT, "len": L_OUT, "vmax": v30},          # 9  d8 (on the tram track)
    ]
    R, LT = 5.5, 7.0   # m/s turn caps: right turn about 20 km/h, left turn about 25 km/h
    moves = [
        {"name": "W-E", "from": 0, "to": 7, "group": 0, "box": 32.0, "vturn": 0.0},
        {"name": "N-W", "from": 1, "to": 6, "group": 1, "box": 18.0, "vturn": R},
        {"name": "N-S bike", "from": 1, "to": 9, "group": 2, "box": 32.0, "vturn": 0.0},
        {"name": "E-W inner", "from": 2, "to": 5, "group": 3, "box": 32.0, "vturn": 0.0},
        {"name": "E-W outer", "from": 2, "to": 6, "group": 3, "box": 32.0, "vturn": 0.0},
        {"name": "E-N", "from": 2, "to": 8, "group": 4, "box": 18.0, "vturn": R},
        {"name": "S-W", "from": 3, "to": 5, "group": 5, "box": 28.0, "vturn": LT},
        {"name": "S-N", "from": 3, "to": 8, "group": 5, "box": 32.0, "vturn": 0.0},
        {"name": "S-E", "from": 3, "to": 7, "group": 5, "box": 18.0, "vturn": R},
        {"name": "S-N tram", "from": 3, "to": 8, "group": 10, "box": 32.0, "vturn": 0.0},
        {"name": "N-S tram", "from": 4, "to": 9, "group": 11, "box": 32.0, "vturn": 0.0},
    ]
    up = lambda lane, m: {"lane": lane, "x0": L_IN - m - LOOP_LEN, "len": LOOP_LEN}  # noqa: E731
    down = lambda lane, m: {"lane": lane, "x0": m, "len": LOOP_LEN}  # noqa: E731
    dets = [
        {"name": "d1", **up(4, 220)}, {"name": "d2", **up(4, 50)}, {"name": "d3", **up(4, 1)},
        {"name": "d4", **up(1, 18)}, {"name": "d5", **up(2, 43)}, {"name": "d6", **up(3, 2)},
        {"name": "d7", **up(3, 15)}, {"name": "d8", **down(9, 50)}, {"name": "d9", **down(5, 10)},
        {"name": "d10", **down(6, 10)},
    ]
    return Site(name="zurich", lanes=lanes, moves=moves, groups=[f"sg{i}" for i in range(1, 13)], dets=dets)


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
