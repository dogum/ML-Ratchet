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
Not built yet: the logged-timing replay (the spec's main baseline, which needs real demand: the exam), Webster fixed
time and max-pressure.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = json.loads((HERE.parent / "trafficdata" / "site_zurich.json").read_text(encoding="utf-8"))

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
        st = env.state()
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
