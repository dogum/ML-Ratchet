"""Score a trained policy in numpy (mingru_np.py) on the validation seeds, without PufferLib.

Parity: PufferLib's eval samples its actions, so the sampled run here must match its numbers on the same episodes
(rungs/val_go_nogo.json) within sampling noise. The argmax run is reported too; which one ships is chosen on train
seeds, never here.

    python score_policy.py --weights ../work/puffer/r1/r1.bin --name r1 [--episodes 1024] [--seeds val|train]
Writes rungs/<name>_numpy_<seeds>.json.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import spenv
from mingru_np import MinGRUPolicy
from score_val import MULT, TRAIN_S, VAL_S, summary

HERE = Path(__file__).resolve().parent
_P = {}


def episode(job):
    weights, seed, mode, tc, tn = job
    if weights not in _P:
        _P[weights] = MinGRUPolicy(weights)
    pol = _P[weights]
    pol.reset()
    rng = np.random.default_rng(seed) if mode == "sample" else None
    env = spenv.Env(seed=seed, tram_checkin_m=tc, tram_north_m=tn)
    o, m = env.reset()
    while True:
        o, m, r, d = env.step(pol.act(o, m, rng))
        if d:
            break
    s = env.stats()
    n = max(1, s["n_exit"])
    return {"delay": s["delay_sum"] / n, "n_exit": s["n_exit"], "delay_sum": s["delay_sum"],
            "tram_delay": s["tram_delay_sum"] / max(1, s["n_tram_exit"]), "stops": s["stops"] / n,
            "max_wait": s["max_wait"], "shield_share": s["shield_forced"] / s["episode_length"],
            "override_share": s["overrides"] / s["episode_length"],
            "throughput": s["n_exit"] * 3600.0 / s["episode_length"],
            "conflicts": s["conflicts"] + s["ig_violations"], "illegal": s["illegal"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", type=int, default=1024)
    ap.add_argument("--seeds", choices=("val", "train"), default="val")
    ap.add_argument("--tram-checkin", type=float, default=0.0, help="shield tram priority, m (0 = r1's env)")
    ap.add_argument("--tram-north", type=float, default=0.0, help="shield v3 northbound priority, m (0 = off, r1-r3)")
    a = ap.parse_args()
    S = VAL_S if a.seeds == "val" else TRAIN_S
    w = str(Path(a.weights).resolve())
    spenv.lib()
    t0 = time.time()
    out = {"policy": a.name, "weights": Path(a.weights).name, "n_weights": MinGRUPolicy(w).n_weights,
           "seeds": f"{S} * {MULT} + i, i < {a.episodes}", "runtime": "numpy (mingru_np.py)",
           "tram_checkin_m": a.tram_checkin, "tram_north_m": a.tram_north}
    with Pool(14) as pool:
        for mode in ("sample", "argmax"):
            out[mode] = summary(pool.map(episode, [(w, S * MULT + i, mode, a.tram_checkin, a.tram_north)
                                                   for i in range(a.episodes)]))
    if a.seeds == "val" and a.episodes == 1024 and a.tram_checkin == 0.0 and a.tram_north == 0.0:   # PufferLib's eval ran in r1's env
        pe = json.loads((HERE / "rungs" / "val_go_nogo.json").read_text(encoding="utf-8"))["val"].get(a.name)
        if pe:
            out["pufferlib_eval_same_episodes"] = {k: pe[k] for k in ("delay_s", "tram_delay_s", "max_wait_s",
                                                                      "stops_per_veh", "throughput")}
            se = out["sample"]["delay_s_se"]
            out["parity_delay_gap_in_se"] = round(abs(out["sample"]["delay_s_episode_mean"] - pe["delay_s"]) / se, 2)
    out["seconds"] = round(time.time() - t0)
    path = HERE / "rungs" / (f"{a.name}_numpy_{a.seeds}" + (f"_checkin{a.tram_checkin:g}" if a.tram_checkin else "")
                             + (f"_north{a.tram_north:g}" if a.tram_north else "")
                             + ".json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
