"""Score controllers on held-out simulated episodes: the first go/no-go for SignalPilot (10 Dec 2026).

The episodes are the env's own (generator g1, one hour from a random hour, day type and demand scale). They are the
episodes PufferLib runs when its env seed is S: env i starts from seed S * 1000003 + i (signalpilot.h), so
`./puffer eval --env.seed=9000 --base.eval_episodes=1024` sees exactly the 1,024 episodes scored here.
- train seeds (S = 1000): the actuated baseline's gap and maximum-green scale are tuned on 128 of them;
- val seeds (S = 9000): every controller and the policy are scored on the same 1,024.
This is not the spec's val1 bank (whole simulated intersection-days, not built yet), and not the exam: February is
not read. The policy's numbers come from PufferLib's eval (--puffer-eval FILE, its printed output).

    python score_val.py [--episodes 1024] [--puffer-eval eval_r1.txt] [--tram-checkin 220 --out val_shield2]
Writes rungs/val_go_nogo.json (the go/no-go, with the shield r1 trained under: --tram-checkin 0) or rungs/<out>.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import spenv
import baselines as B

HERE = Path(__file__).resolve().parent
TRAIN_S, VAL_S, MULT = 1000, 9000, 1000003
GAPS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 30.0)   # 30 s: never gaps out, always runs to its maximum
MAX_SCALES = (1.0, 1.25, 1.5, 2.0, 3.0)
TUNE_EPISODES = 128


def make(name, gap, scale):
    if name == "actuated":
        return B.Actuated(gap=gap, max_scale=scale)
    if name == "january_fixed":
        return B.JanuaryFixed()
    return B.Hold()


def episode(job):
    name, gap, scale, seed, tc, tn = job
    env = spenv.Env(seed=seed, tram_checkin_m=tc, tram_north_m=tn)
    ctl = make(name, gap, scale)
    o, m = env.reset()
    while True:
        o, m, r, d = env.step(ctl(env, m))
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


def summary(rows):
    d = np.array([r["delay"] for r in rows])
    mw = np.array([r["max_wait"] for r in rows])
    return {"episodes": len(rows),
            "delay_s_episode_mean": round(float(d.mean()), 3),   # PufferLib's delay_s: per-episode means, averaged
            "delay_s_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 3),
            "delay_s_vehicle_weighted": round(sum(r["delay_sum"] for r in rows) / sum(r["n_exit"] for r in rows), 3),
            "tram_delay_s": round(float(np.mean([r["tram_delay"] for r in rows])), 3),
            "stops_per_veh": round(float(np.mean([r["stops"] for r in rows])), 3),
            "max_wait_s_mean": round(float(mw.mean()), 2), "max_wait_s_p95": round(float(np.percentile(mw, 95)), 1),
            "shield_share": round(float(np.mean([r["shield_share"] for r in rows])), 4),
            "override_share": round(float(np.mean([r["override_share"] for r in rows])), 4),
            "throughput_veh_h": round(float(np.mean([r["throughput"] for r in rows])), 3),
            "conflicts": int(sum(r["conflicts"] for r in rows)), "illegal": int(sum(r["illegal"] for r in rows))}


def parse_puffer_eval(path):
    """The last dashboard frame of `./puffer eval` (ANSI codes and box characters stripped)."""
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    txt = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", txt).replace("\r", "\n")
    out = {}
    for key in ("delay_s", "tram_delay_s", "stops_per_veh", "max_wait_s", "shield_share", "override_share",
                "conflicts", "illegal", "throughput", "score", "perf"):
        vals = re.findall(rf"\b{key}\s+(-?[\d.]+)", txt)
        if vals:
            out[key] = float(vals[-1])
    m = re.findall(r"CUDA_EVAL .*?games=(\d+) params=(\d+)", txt)
    if m:
        out["games"], out["params"] = int(m[-1][0]), int(m[-1][1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1024)
    ap.add_argument("--puffer-eval", default=None)
    ap.add_argument("--policy-name", default="r1")
    ap.add_argument("--tram-checkin", type=float, default=0.0, help="shield tram priority, m (0 = r1's env)")
    ap.add_argument("--tram-north", type=float, default=0.0, help="shield v3 northbound priority, m (0 = off, r1-r3)")
    ap.add_argument("--out", default="val_go_nogo")
    a = ap.parse_args()
    tc, tn = a.tram_checkin, a.tram_north
    spenv.lib()                                  # build once, before the workers start
    t0 = time.time()
    out = {"what": "first go/no-go: controllers on held-out simulated one-hour episodes (generator g1, physics p1)",
           "physics": spenv.lib().spx_physics().decode(),
           "train_seeds": f"{TRAIN_S} * {MULT} + i, i < {TUNE_EPISODES} (tuning)",
           "val_seeds": f"{VAL_S} * {MULT} + i, i < {a.episodes}", "tram_checkin_m": tc, "tram_north_m": tn,
           "january_timings_s": {"min_green": B.MIN_GREEN, "max_green": B.MAX_GREEN,
                                 "median_green": B.MEDIAN_GREEN, "tram_max": B.TRAM_MAX}}
    with Pool(14) as pool:
        tune = {}
        for g in GAPS:
            for sc in MAX_SCALES:
                rows = pool.map(episode, [("actuated", g, sc, TRAIN_S * MULT + i, tc, tn) for i in range(TUNE_EPISODES)])
                tune[(g, sc)] = summary(rows)["delay_s_episode_mean"]
        best = min(tune, key=tune.get)
        out["actuated_tuning_train_delay_s"] = {f"gap {g} s, max x{sc}": v for (g, sc), v in tune.items()}
        out["actuated_gap_s"], out["actuated_max_scale"] = best
        res = {}
        for name in ("actuated", "january_fixed", "hold"):
            rows = pool.map(episode, [(name, best[0], best[1], VAL_S * MULT + i, tc, tn) for i in range(a.episodes)])
            res[name] = summary(rows)
    out["val"] = res
    if a.puffer_eval:
        pe = parse_puffer_eval(a.puffer_eval)
        out["val"][a.policy_name] = pe
        act = res["actuated"]
        if "delay_s" in pe:
            skill = 1.0 - pe["delay_s"] / act["delay_s_episode_mean"]
            out["delay_skill_vs_actuated"] = round(skill, 4)
            # rungs/go_nogo_rule.md, written before r1's validation numbers were read
            out["go_nogo"] = {
                "1_delay_skill_ge_0.05": bool(skill >= 0.05),
                "2_worst_wait_within_10s": bool(pe["max_wait_s"] <= act["max_wait_s_mean"] + 10.0),
                "3_tram_delay_within_10pct": bool(pe["tram_delay_s"] <= 1.10 * act["tram_delay_s"]),
                "worst_wait_s_policy_vs_actuated": [pe["max_wait_s"], act["max_wait_s_mean"]],
                "tram_delay_s_policy_vs_actuated": [pe["tram_delay_s"], act["tram_delay_s"]]}
            out["go_nogo"]["go"] = all(v for k, v in out["go_nogo"].items() if k[0].isdigit())
        if "throughput" in pe:
            # same episodes? Throughput is set mostly by demand, which the seed fixes
            out["same_episodes_check_throughput_veh_h"] = [pe["throughput"], act["throughput_veh_h"]]
    out["seconds"] = round(time.time() - t0)
    path = HERE / "rungs" / f"{a.out}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(path)
    print("actuated tuning (train delay s):", json.dumps(out["actuated_tuning_train_delay_s"]))
    print("chosen: gap", out["actuated_gap_s"], "s, max x", out["actuated_max_scale"])
    for k, v in out["val"].items():
        print(k, v)
    if "delay_skill_vs_actuated" in out:
        print("delay skill vs actuated:", out["delay_skill_vs_actuated"])
    print(f"{out['seconds']} s")


if __name__ == "__main__":
    main()
