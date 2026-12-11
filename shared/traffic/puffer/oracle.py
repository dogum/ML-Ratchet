"""The clairvoyant reference for SignalPilot's tripwire (signalpilot/sp_oracle.c; rule: rungs/tripwire_rule.md).

It reads the future and the queues, so it is a yardstick, never a baseline a city could run and never a teacher.
Its horizon is chosen on train seeds; it is then scored on the same validation seeds as every controller
(score_val.py). With horizon 0 it is the C port of the tuned actuated controller, which checks the port against
baselines.Actuated.

    python oracle.py --tune                    # horizon on 32 train-seed episodes (0 = actuated alone)
    python oracle.py --horizon 60 [--episodes 1024]
Writes rungs/tripwire.json.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import baselines as B
import spenv
from score_val import MULT, TRAIN_S, VAL_S, summary

HERE = Path(__file__).resolve().parent
SRC = HERE / "signalpilot" / "sp_oracle.c"
OUT = HERE / "_build" / ("sp_oracle.dll" if sys.platform == "win32" else "sp_oracle.so")
DEPS = [SRC] + spenv.DEPS[1:]
_L = None


def build():
    if OUT.exists() and all(OUT.stat().st_mtime >= d.stat().st_mtime for d in DEPS):
        return OUT
    OUT.parent.mkdir(exist_ok=True)
    if sys.platform == "win32":
        vc = spenv._tsbuild._vcvars()
        bat = OUT.parent / "build_oracle.bat"
        bat.write_bytes((f'@call "{vc}" >nul\r\ncl /nologo /O2 /fp:precise /LD /Fe:"{OUT}" "{SRC}"\r\n').encode("ascii"))
        r = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, cwd=OUT.parent)
    else:
        r = subprocess.run(["cc", "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-o", str(OUT), str(SRC), "-lm"],
                           capture_output=True, text=True)
    if r.returncode != 0 or not OUT.exists():
        raise RuntimeError(f"build failed:\n{r.stdout}\n{r.stderr}")
    return OUT


def lib():
    global _L
    if _L is None:
        L = C.CDLL(str(build()))
        assert L.spo_sizeof_config() == C.sizeof(spenv.SPConfig) and L.spo_sizeof_stats() == C.sizeof(spenv.SPStats)
        L.spo_run.argtypes = [C.POINTER(spenv.SPConfig), C.c_ulonglong, C.c_int, C.POINTER(C.c_double),
                              C.POINTER(spenv.SPStats), C.POINTER(C.c_long)]
        _L = L
    return _L


def params(gap, max_scale):
    """The tuned actuated controller's settings, from baselines.py (January's greens)."""
    return [B.MIN_GREEN[B.NS], B.MIN_GREEN[B.EW], B.MAX_GREEN[B.NS] * max_scale, B.MAX_GREEN[B.EW] * max_scale,
            B.TRAM_MAX, gap]


def episode(job):
    seed, horizon, par = job
    cfg = spenv.default_config(tram_checkin_m=0.0, tram_north_m=0.0)   # r1's env: the tripwire was run against r1
    st, info = spenv.SPStats(), (C.c_long * 3)()
    t0 = time.time()
    lib().spo_run(C.byref(cfg), seed, horizon, (C.c_double * 6)(*par), C.byref(st), info)
    s = {k: getattr(st, k) for k, _ in spenv.SPStats._fields_}
    n = max(1, s["n_exit"])
    return {"delay": s["delay_sum"] / n, "n_exit": s["n_exit"], "delay_sum": s["delay_sum"],
            "tram_delay": s["tram_delay_sum"] / max(1, s["n_tram_exit"]), "stops": s["stops"] / n,
            "max_wait": s["max_wait"], "shield_share": s["shield_forced"] / s["episode_length"],
            "override_share": s["overrides"] / s["episode_length"],
            "throughput": s["n_exit"] * 3600.0 / s["episode_length"],
            "conflicts": s["conflicts"] + s["ig_violations"], "illegal": s["illegal"],
            "return": s["episode_return"], "searched": info[0], "sim_steps": info[1], "overruled": info[2],
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=1024)
    a = ap.parse_args()
    val = json.loads((HERE / "rungs" / "val_go_nogo.json").read_text(encoding="utf-8"))
    par = params(val["actuated_gap_s"], val["actuated_max_scale"])
    spenv.lib()
    lib()
    with Pool(14) as pool:
        if a.tune:
            out = {}
            for h in (0, 30, 60, 90, 120, 180):
                rows = pool.map(episode, [(TRAIN_S * MULT + i, h, par) for i in range(32)])
                out[h] = {"delay_s": round(float(np.mean([r["delay"] for r in rows])), 3),
                          "return": round(float(np.mean([r["return"] for r in rows])), 2),
                          "s_per_episode": round(float(np.mean([r["seconds"] for r in rows])), 1)}
                print(h, out[h], flush=True)
            best = max((h for h in out if h), key=lambda h: out[h]["return"])
            rec = {"what": "the reference's search horizon, chosen on 32 train-seed episodes by the training reward "
                           "(return); horizon 0 is the tuned actuated controller alone",
                   "train_seeds": f"{TRAIN_S} * {MULT} + i, i < 32", "by_horizon_s": out, "chosen_horizon_s": best}
            (HERE / "rungs" / "tripwire_tune.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8",
                                                              newline="\n")
            print("chosen", best)
            return
        t0 = time.time()
        rows = pool.map(episode, [(VAL_S * MULT + i, a.horizon, par) for i in range(a.episodes)])
        base = pool.map(episode, [(VAL_S * MULT + i, 0, par) for i in range(a.episodes)])
    res = {"what": "clairvoyant reference: rolling-horizon search from the tuned actuated controller, knowing the "
                   "true future arrivals (signalpilot/sp_oracle.c)",
           "rule": "rungs/tripwire_rule.md (written before the reference was built)",
           "horizon_s": a.horizon, "actuated_params": dict(zip(
               ["min_green_ns", "min_green_ew", "max_green_ns", "max_green_ew", "tram_max", "gap"], par)),
           "val_seeds": f"{VAL_S} * {MULT} + i, i < {a.episodes}",
           "oracle": summary(rows), "actuated_c": summary(base),
           "oracle_overruled_share": round(sum(r["overruled"] for r in rows) / max(1, sum(r["searched"] for r in rows)), 4),
           "oracle_seconds_per_episode": round(float(np.mean([r["seconds"] for r in rows])), 1)}
    r1 = val["val"].get("r1")
    if r1 and a.episodes == 1024:
        d_or = res["oracle"]["delay_s_episode_mean"]
        res["r1_delay_s"] = r1["delay_s"]
        res["r1_below_oracle"] = round(1.0 - r1["delay_s"] / d_or, 4)
        res["tripwire_fires"] = bool(r1["delay_s"] < 0.95 * d_or)
    res["seconds"] = round(time.time() - t0)
    path = HERE / "rungs" / "tripwire.json"
    path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("what",)}, indent=1))


if __name__ == "__main__":
    main()
