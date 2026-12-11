"""SignalPilot on three recorded hours. Runs in seconds with numpy only:  python demo.py

Until the one exam has run, the examples are simulated val hours (TrafficSim p1, shield v3), one per time of day,
drawn by a fixed seed (shared/traffic/puffer/rungs/r6_ship_rule.md). February 2019 is read only by the exam; its
hours replace these afterwards. Each example holds what the policy saw every second while it drove the simulated
intersection. The demo feeds those observations through the shipped weights, checks that it makes the same decision
every second, and prints the hour's outcome as TrafficSim recorded it, next to actuated control on the same arrivals.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from signalpilot import STAGES, SignalPilot  # noqa: E402


def main():
    t0 = time.time()
    sp = SignalPilot()
    mode = {"sample": "sampled from its probabilities", "argmax": "the most likely each second"}[sp.meta["ships"]]
    print(f"SignalPilot {sp.meta['rung']}: {sp.n_weights:,} weights; actions {mode}")
    for f in sorted(glob.glob(os.path.join(HERE, "examples", "*.npz"))):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        obs, mask, rec = z["obs"], z["mask"], z["actions"]
        sp.reset()
        rng = np.random.default_rng(meta["seed"]) if meta["ships"] == "sample" else None
        acts = np.array([sp.act(o, m, rng) for o, m in zip(obs, mask)])
        same = int((acts == rec).sum())
        stage = obs[:, 120:125].argmax(1)   # the active stage each second (see signalpilot.obs_names)
        changes = int((np.diff(stage) != 0).sum())
        share = ", ".join(f"{STAGES[k]} {np.mean(stage == k):.0%}" for k in range(len(STAGES)))
        p, a = meta["signalpilot"], meta["actuated_v3"]
        day = "weekend" if meta["weekend"] else "weekday"
        print(f"\n{os.path.basename(f)}: {meta['start_hour']:02d}:00 {day}, demand x{meta['demand_scale']:.2f}"
              f" (simulated val hour)")
        print(f"  decisions reproduced {same:,} of {len(rec):,}; stage changes {changes} (one every "
              f"{len(rec) / max(1, changes):.0f} s); stage asked for {int((acts > 0).sum())} times")
        print(f"  time in each stage: {share}")
        print("  in TrafficSim     delay (s/veh)   trams (s/tram)   worst wait (s)   stops/veh   vehicles   shield")
        for name, r in (("SignalPilot", p), ("actuated", a)):
            print(f"  {name:15s} {r['delay_s']:15.2f} {r['tram_delay_s']:16.2f} {r['max_wait_s']:16.1f} "
                  f"{r['stops_per_veh']:11.3f} {r['vehicles_out']:10d} {r['shield_share']:8.1%}")
    print(f"\n{time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
