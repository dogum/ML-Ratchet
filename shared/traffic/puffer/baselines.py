"""Baseline controllers for the SignalPilot env, from docs/signalpilot-spec.md's list, as far as built.

Each reads only what a real controller has (the same as the policy): the stage, the signals, loop occupancy and the
tram requests. None reads vehicle positions, queues or future arrivals. Each is a fresh object per episode, called
once per decision step with the env and its action mask, and returns an action (0 hold, k request stage k-1). The
env's shield (minimum greens, intergreens, maximum wait) applies to them as to the policy.

Built (10 Dec 2026, for the first go/no-go):
- Actuated: an emulation of the real controller's gap-out / max-out logic with tram priority. Its timings come from
  January's logged green times (trafficdata/site_zurich.json); its gap and a scale on its maximum greens are tuned on
  train seeds (score_val.py).
- JanuaryFixed: the same stage order and tram priority, with every main stage held for its January median green.
- Hold: never asks; the shield alone changes stage (a floor, not a controller anyone would run).
Added for the exam (15 Dec 2026, rule: rungs/exam_rule.md, before February was read):
- Webster: fixed time, one plan per clock hour and day type from January's mean arrivals (sp_site.h, aggregates) and
  TrafficSim's saturation flow; JanuaryFixed's stage order and tram priority.
- EqualSplits: the dumb baseline; both main stages held for the same green (12 s), otherwise JanuaryFixed.
- MaxPressure (Varaiya 2013): the main stage whose approaches hold more estimated queue, decided every `slot` s after
  the actuated controller's minimum greens. Queues are estimated from what a controller has: loop actuations on the
  north (d4) and east (d5) approaches, January's mean rates on the west and south approaches (no working loop),
  and discharge at the saturation flow while green.
The logged-timing replay needs real demand and is in devgate_january.py and exam.py.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = json.loads((HERE.parent / "trafficdata" / "site_zurich.json").read_text(encoding="utf-8"))
SAT_FLOW = float(json.loads((HERE.parent / "checks" / "discharge.json").read_text(encoding="utf-8"))
                 ["sim_saturation_flow_veh_h"])   # veh/h per lane, TrafficSim p1 (checks/discharge.json)
GREEN = 2                                          # trafficsim.GREEN

# Stages, 0-indexed as in sp_site.h: S0 = 2+3+6+7+9+11 (north-south), S1 = 1+4+5+8+10 (east-west),
# S2 = 7+9+11+12 (both trams), S3 = 8+9+10 (pedestrians), S4 = 8+9+12 (northern tram). Groups 0-indexed (sg1 = 0).
NS, EW, TRAMS = 0, 1, 2
SG11, SG12 = 10, 11              # southern and northern tram groups
STAGE_LOOP = {NS: 3, EW: 4}      # d4 calls sg2 and sg3 (in S0); d5 calls sg4 and sg5 (in S1)
STAGE_SERVES = {0: {1, 2, 5, 6, 8, 10}, 1: {0, 3, 4, 7, 9}, 2: {6, 8, 10, 11}, 3: {7, 8, 9}, 4: {7, 8, 11}}


def _g(name, key):
    return float(SITE["greens"][name][key])


# January's vehicle greens (s). A main stage runs at least as long as the median green of its vehicle group that
# has no loop (sg1 in S1, sg6 in S0: the controller cannot see their demand, so it gives them their usual time),
# and at most the longest 95th percentile among its vehicle groups.
MIN_GREEN = {EW: _g("sg1", "median_s"), NS: _g("sg6", "median_s")}
MAX_GREEN = {EW: max(_g(f"sg{i}", "p95_s") for i in (1, 4, 5)), NS: max(_g(f"sg{i}", "p95_s") for i in (2, 3, 6))}
MEDIAN_GREEN = {EW: max(_g(f"sg{i}", "median_s") for i in (1, 4, 5)), NS: max(_g(f"sg{i}", "median_s") for i in (2, 3, 6))}
TRAM_MAX = _g("sg12", "p95_s")


class _Base:
    """Bookkeeping shared by the controllers: time in the settled stage, loop actuations, the last main stage."""

    def __init__(self):
        self.stage = None
        self.t = 0                    # s since the current stage settled
        self.since_act = {NS: 99, EW: 99}
        self.prev_occ = None
        self.last_main = EW

    def observe(self, env):
        st = self.st = env.state()
        occ = st["loops"]
        for k, d in STAGE_LOOP.items():
            on = occ[d] and not (self.prev_occ and self.prev_occ[d])
            self.since_act[k] = 0 if (on or occ[d]) else self.since_act[k] + 1
        self.prev_occ = occ
        settled = st["stage"] == st["target"]
        if settled and st["stage"] != self.stage:
            self.stage, self.t = st["stage"], 0
            if self.stage in (NS, EW):
                self.last_main = self.stage
        elif settled:
            self.t += 1
        w = env.waits()
        return settled, w[SG11] >= 0, w[SG12] >= 0

    def next_stage(self, tram12):
        if tram12 and self.stage not in (TRAMS, 4):
            return TRAMS
        if self.stage == EW:
            return NS
        if self.stage == NS:
            return EW
        return NS if self.last_main == EW else EW

    def request(self, mask, k):
        return k + 1 if mask[k + 1] else 0


class Actuated(_Base):
    """Gap-out / max-out with tram priority. A main stage runs its minimum, then stays green while its loop saw a
    vehicle within the last `gap` seconds, up to its maximum. A calling tram that the stage does not serve ends it
    at its minimum. The tram stage holds until no tram calls or its January 95th-percentile green has run."""

    def __init__(self, gap: float = 3.0, max_scale: float = 1.0):
        super().__init__()
        self.gap = gap
        self.max_green = {k: v * max_scale for k, v in MAX_GREEN.items()}

    def __call__(self, env, mask):
        settled, tram11, tram12 = self.observe(env)
        if not settled or self.stage is None:
            return 0
        k, t = self.stage, self.t
        if k in (NS, EW):
            if t < MIN_GREEN[k]:
                return 0
            tram_waiting = (tram12 and SG12 not in STAGE_SERVES[k]) or (tram11 and SG11 not in STAGE_SERVES[k])
            if not tram_waiting and t < self.max_green[k] and self.since_act[k] < self.gap:
                return 0
            return self.request(mask, self.next_stage(tram12))
        if (tram11 or tram12) and t < TRAM_MAX:
            return 0
        return self.request(mask, self.next_stage(False))


class JanuaryFixed(_Base):
    """The actuated controller's stage order and tram priority, with each main stage held for its January median."""

    def __call__(self, env, mask):
        settled, tram11, tram12 = self.observe(env)
        if not settled or self.stage is None:
            return 0
        k, t = self.stage, self.t
        if k in (NS, EW):
            return 0 if t < MEDIAN_GREEN[k] else self.request(mask, self.next_stage(tram12))
        if (tram11 or tram12) and t < TRAM_MAX:
            return 0
        return self.request(mask, self.next_stage(False))


class Hold:
    def __call__(self, env, mask):
        return 0


# --- the exam's extra baselines (rungs/exam_rule.md) -------------------------------------------------------------

APPROACH_GREEN = {"W": (0,), "N": (1, 2), "E": (3, 4), "S": (5,)}   # vehicle groups (0-indexed) that empty each one
APPROACH_LOOP = {"N": 3, "E": 4}                                     # d4, d5; west and south have no working loop
STAGE_APPROACHES = {NS: ("N", "S"), EW: ("W", "E")}
EQUAL_GREEN = (MEDIAN_GREEN[NS] + MEDIAN_GREEN[EW]) / 2.0            # 12 s: January's cycle, equal splits


def january_rates():
    """January's mean arrivals per hour by approach, {(weekend, hour): {approach: veh/h}}, cars and bicycles only.
    Read from signalpilot/sp_site.h (SP_RATE, SP_MOVE_NAMES): the same aggregates generator g1 draws from."""
    txt = (HERE / "signalpilot" / "sp_site.h").read_text(encoding="utf-8")
    names = re.findall(r'"([^"]+)"', re.search(r"SP_MOVE_NAMES\[SP_N_MOVES\] = \{(.*?)\};", txt, re.S).group(1))
    body = txt.split("SP_RATE[2][24][SP_N_MOVES] = {", 1)[1].split("};", 1)[0]
    vals = [float(x) for x in re.findall(r"\d+\.\d+", body)]
    n = len(names)
    assert len(vals) == 2 * 24 * n, "SP_RATE has an unexpected shape"
    out = {}
    for w in (0, 1):
        for h in range(24):
            row = vals[(w * 24 + h) * n:(w * 24 + h + 1) * n]
            r = {"W": 0.0, "N": 0.0, "E": 0.0, "S": 0.0}
            for nm, v in zip(names, row):
                if "tram" not in nm:
                    r[nm[0]] += v
            out[(w, h)] = r
    return out


def _change_s(frm, to):
    """The longest intergreen from a group the stage change ends to a group it starts (site_zurich.json)."""
    a, b = set(SITE["stages"][frm]["groups"]), set(SITE["stages"][to]["groups"])
    ig = [SITE["intergreens"][f"{i}->{j}"]["intergreen_s"] for i in a - b for j in b - a if f"{i}->{j}" in SITE["intergreens"]]
    return float(max(ig)) if ig else 0.0


LOST_S = _change_s(NS, EW) + _change_s(EW, NS)


def webster_plans(rates=None):
    """Webster (1958) per clock hour and day type: {(weekend, hour): {cycle_s, Y, y, green_s}}."""
    rates = rates or january_rates()
    out = {}
    for key, r in rates.items():
        y = {k: max(r[a] for a in STAGE_APPROACHES[k]) / SAT_FLOW for k in (NS, EW)}
        Y = y[NS] + y[EW]
        c = 120.0 if Y >= 0.9 else min(120.0, max(30.0, (1.5 * LOST_S + 5.0) / (1.0 - Y)))
        g = {k: (c - LOST_S) * (y[k] / Y if Y > 0 else 0.5) for k in (NS, EW)}
        out[key] = {"cycle_s": round(c, 3), "Y": round(Y, 4), "y": {k: round(v, 4) for k, v in y.items()},
                    "green_s": {k: round(v, 3) for k, v in g.items()}}
    return out


def _clock(st):
    return int(st["weekend"]), int((st["hour0"] + int(st["t"] // 3600)) % 24)


class _Fixed(_Base):
    """JanuaryFixed's logic with the main-stage greens given by green(state) -> {NS: s, EW: s}."""

    def green(self, st):
        raise NotImplementedError

    def __call__(self, env, mask):
        settled, tram11, tram12 = self.observe(env)
        if not settled or self.stage is None:
            return 0
        k, t = self.stage, self.t
        if k in (NS, EW):
            return 0 if t < self.green(self.st)[k] else self.request(mask, self.next_stage(tram12))
        if (tram11 or tram12) and t < TRAM_MAX:
            return 0
        return self.request(mask, self.next_stage(False))


class Webster(_Fixed):
    _PLANS = None

    def __init__(self):
        super().__init__()
        if Webster._PLANS is None:
            Webster._PLANS = webster_plans()

    def green(self, st):
        return Webster._PLANS[_clock(st)]["green_s"]


class EqualSplits(_Fixed):
    def green(self, st):
        return {NS: EQUAL_GREEN, EW: EQUAL_GREEN}


class MaxPressure(_Base):
    """Max-pressure on loop-based queue estimates (Varaiya 2013), with the actuated controller's minimum greens and
    tram handling. Downstream space counts as free: TrafficSim's exits do not back up."""
    _RATES = None

    def __init__(self, slot: float = 5.0):
        super().__init__()
        self.slot = int(slot)
        self.x = {a: 0.0 for a in APPROACH_GREEN}
        if MaxPressure._RATES is None:
            MaxPressure._RATES = january_rates()

    def pressure(self, k):
        return sum(self.x[a] for a in STAGE_APPROACHES[k])

    def __call__(self, env, mask):
        prev = self.prev_occ
        settled, tram11, tram12 = self.observe(env)
        st = self.st
        occ, sig, rate = st["loops"], st["signals"], MaxPressure._RATES[_clock(st)]
        for a, groups in APPROACH_GREEN.items():
            if a in APPROACH_LOOP:
                d = APPROACH_LOOP[a]
                self.x[a] += 1.0 if (occ[d] and not (prev and prev[d])) else 0.0
            else:
                self.x[a] += rate[a] / 3600.0
            if any(sig[g] == GREEN for g in groups):
                self.x[a] = max(0.0, self.x[a] - SAT_FLOW / 3600.0)
        if not settled or self.stage is None:
            return 0
        k, t = self.stage, self.t
        if k in (NS, EW):
            if t < MIN_GREEN[k]:
                return 0
            if (tram12 and SG12 not in STAGE_SERVES[k]) or (tram11 and SG11 not in STAGE_SERVES[k]):
                return self.request(mask, self.next_stage(tram12))
            if int(t - MIN_GREEN[k]) % self.slot:
                return 0
            other = EW if k == NS else NS
            return self.request(mask, other) if self.pressure(other) > self.pressure(k) else 0
        if (tram11 or tram12) and t < TRAM_MAX:
            return 0
        return self.request(mask, NS if self.pressure(NS) > self.pressure(EW) else EW)
