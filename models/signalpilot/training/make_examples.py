"""Build the demo's examples: one simulated val hour per time-of-day stratum (shared/traffic/puffer/rungs/r6_ship_rule.md).

    python make_examples.py

Until the exam, the examples are simulated val hours, not February: February is read once, by the exam. For each,
the shipped weights drive TrafficSim for the hour (as score_policy.py runs a policy), recording every observation,
action mask and action; v3 actuated, tuned as in rungs/val_shield3.json, then runs the same arrivals. Needs the
platform's C env (shared/traffic/puffer/spenv.py builds it); the demo itself needs only numpy.
"""
import json
import os
import sys

import numpy as np

import _paths as _P

ROOT = os.path.abspath(os.path.join(_P.MODEL, "..", ".."))
PUFFER = os.path.join(ROOT, "shared", "traffic", "puffer")
sys.path.insert(0, PUFFER)
sys.path.insert(0, _P.MODEL)

import baselines as B  # noqa: E402
import spenv  # noqa: E402
from score_val import MULT, VAL_S  # noqa: E402

from signalpilot import SignalPilot  # noqa: E402

SHIELD = dict(tram_checkin_m=220.0, tram_north_m=20.0)
STRATA = [("morning", range(6, 10)), ("daytime", range(10, 16)), ("evening", range(16, 20))]


def stats(env):
    s = env.stats()
    n = max(1, s["n_exit"])
    return {"delay_s": round(s["delay_sum"] / n, 3), "vehicles_out": int(s["n_exit"]),
            "tram_delay_s": round(s["tram_delay_sum"] / max(1, s["n_tram_exit"]), 2),
            "stops_per_veh": round(s["stops"] / n, 3), "max_wait_s": round(float(s["max_wait"]), 1),
            "shield_share": round(s["shield_forced"] / s["episode_length"], 4),
            "conflicts": int(s["conflicts"] + s["ig_violations"]), "illegal": int(s["illegal"])}


def main():
    spenv.lib()
    hours = {}
    for i in range(1024):
        env = spenv.Env(seed=VAL_S * MULT + i, **SHIELD)
        env.reset()
        st = env.state()
        hours[i] = (int(st["hour0"]), int(st["weekend"]), float(st["scale"]))
    rng = np.random.default_rng(2026)
    picks = [(name, int(rng.choice([i for i in range(1024) if hours[i][0] in hrs]))) for name, hrs in STRATA]

    sp = SignalPilot()
    ships = sp.meta["ships"]
    val = json.load(open(os.path.join(PUFFER, "rungs", "val_shield3.json"), encoding="utf-8"))
    out_dir = os.path.join(_P.MODEL, "examples")
    for name, i in picks:
        seed = VAL_S * MULT + i
        env = spenv.Env(seed=seed, **SHIELD)
        o, m = env.reset()
        sp.reset()
        r = np.random.default_rng(seed) if ships == "sample" else None
        O, M, A = [], [], []
        while True:
            a = sp.act(o, m, r)
            O.append(np.asarray(o, np.float32).copy())
            M.append(np.asarray(m, bool).copy())
            A.append(a)
            o, m, _, d = env.step(a)
            if d:
                break
        pol = stats(env)
        env = spenv.Env(seed=seed, **SHIELD)
        ctl = B.Actuated(gap=val["actuated_gap_s"], max_scale=val["actuated_max_scale"])
        o, m = env.reset()
        while True:
            o, m, _, d = env.step(ctl(env, m))
            if d:
                break
        act = stats(env)
        h, wk, sc = hours[i]
        meta = {"stratum": name, "val_episode": i, "seed": seed, "start_hour": h, "weekend": bool(wk),
                "demand_scale": round(sc, 3), "seconds": len(A), "ships": ships,
                "signalpilot": pol, "actuated_v3": act,
                "note": "simulated val hour (TrafficSim p1, shield v3); replaced by February hours after the exam"}
        f = os.path.join(out_dir, f"val{i:04d}_{name}.npz")
        np.savez_compressed(f, meta=json.dumps(meta), obs=np.stack(O), mask=np.stack(M), actions=np.asarray(A, np.int8))
        print(f"{os.path.basename(f)}  {os.path.getsize(f) / 1e3:.0f} kB  {json.dumps(meta)}")


if __name__ == "__main__":
    main()
