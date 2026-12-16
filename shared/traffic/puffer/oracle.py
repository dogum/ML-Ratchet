"""The clairvoyant reference for SignalPilot's tripwire (signalpilot/sp_oracle.c; rule: rungs/tripwire_rule.md).

It reads the future and the queues, so it is a yardstick, never a baseline a city could run and never a teacher.
Its horizon is chosen on train seeds; it is then scored on the same validation seeds as every controller
(score_val.py). With horizon 0 it is the C port of the tuned actuated controller, which checks the port against
baselines.Actuated.

    python oracle.py --tune                    # horizon on 32 train-seed episodes (0 = actuated alone)
    python oracle.py --horizon 60 [--episodes 1024]
Writes rungs/tripwire.json: r1 in r1's env (no tram priority). For a later candidate under shield v3:
    python oracle.py --tram-checkin 220 --tram-north 20 --val val_shield3 --policy r6 --out tripwire_r6 [--tune]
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
        L.spo_decide.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_int), C.POINTER(C.c_long)]
        L.spo_decide.restype = C.c_int
        _L = L
    return _L


class Clairvoyant:
    """The reference as a controller of a live spenv.Env in replay mode (exam.py): the caller pushes the true arrivals
    of the next horizon + 1 s before each call. Horizon 0 is the C port of the tuned actuated controller."""

    def __init__(self, horizon, par):
        self.L, self.h = lib(), int(horizon)
        self.par = (C.c_double * 6)(*par)
        self.last = C.c_int(1)
        self.info = (C.c_long * 3)()

    def __call__(self, env, mask):
        a = self.L.spo_decide(env.ptr, self.h, self.par, C.byref(self.last), self.info)
        if a < 0:
            raise MemoryError("spo_decide")
        return a


def params(gap, max_scale):
    """The tuned actuated controller's settings, from baselines.py (January's greens)."""
    return [B.MIN_GREEN[B.NS], B.MIN_GREEN[B.EW], B.MAX_GREEN[B.NS] * max_scale, B.MAX_GREEN[B.EW] * max_scale,
            B.TRAM_MAX, gap]


def episode(job):
    seed, horizon, par, tc, tn = job
    cfg = spenv.default_config(tram_checkin_m=tc, tram_north_m=tn)   # 0, 0: r1's env, where r1's tripwire ran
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
    ap.add_argument("--tram-checkin", type=float, default=0.0, help="shield tram priority, m (0 = r1's env)")
    ap.add_argument("--tram-north", type=float, default=0.0, help="shield v3 northbound priority, m (0 = off)")
    ap.add_argument("--val", default="val_go_nogo", help="rungs/<val>.json: actuated's tuning, same shield")
    ap.add_argument("--policy", default="", help="rungs/<policy>.json to test (default: r1 in --val)")
    ap.add_argument("--out", default="tripwire")
    a = ap.parse_args()
    val = json.loads((HERE / "rungs" / f"{a.val}.json").read_text(encoding="utf-8"))
    if float(val.get("tram_checkin_m", 0.0)) != a.tram_checkin or float(val.get("tram_north_m", 0.0)) != a.tram_north:
        raise SystemExit(f"rungs/{a.val}.json was tuned with a different shield")
    sh = (a.tram_checkin, a.tram_north)
    par = params(val["actuated_gap_s"], val["actuated_max_scale"])
    spenv.lib()
    lib()
    with Pool(14) as pool:
        if a.tune:
            out = {}
            for h in (0, 30, 60, 90, 120, 180):
                rows = pool.map(episode, [(TRAIN_S * MULT + i, h, par, *sh) for i in range(32)])
                out[h] = {"delay_s": round(float(np.mean([r["delay"] for r in rows])), 3),
                          "return": round(float(np.mean([r["return"] for r in rows])), 2),
                          "s_per_episode": round(float(np.mean([r["seconds"] for r in rows])), 1)}
                print(h, out[h], flush=True)
            best = max((h for h in out if h), key=lambda h: out[h]["return"])
            rec = {"what": "the reference's search horizon, chosen on 32 train-seed episodes by the training reward "
                           "(return); horizon 0 is the tuned actuated controller alone",
                   "train_seeds": f"{TRAIN_S} * {MULT} + i, i < 32", "tram_checkin_m": a.tram_checkin,
                   "tram_north_m": a.tram_north, "by_horizon_s": out, "chosen_horizon_s": best}
            (HERE / "rungs" / f"{a.out}_tune.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8",
                                                              newline="\n")
            print("chosen", best)
            return
        t0 = time.time()
        rows = pool.map(episode, [(VAL_S * MULT + i, a.horizon, par, *sh) for i in range(a.episodes)])
        base = pool.map(episode, [(VAL_S * MULT + i, 0, par, *sh) for i in range(a.episodes)])
    res = {"what": "clairvoyant reference: rolling-horizon search from the tuned actuated controller, knowing the "
                   "true future arrivals (signalpilot/sp_oracle.c)",
           "rule": "rungs/tripwire_rule.md (written before the reference was built)",
           "tram_checkin_m": a.tram_checkin, "tram_north_m": a.tram_north, "actuated_tuning_from": f"rungs/{a.val}.json",
           "horizon_s": a.horizon, "actuated_params": dict(zip(
               ["min_green_ns", "min_green_ew", "max_green_ns", "max_green_ew", "tram_max", "gap"], par)),
           "val_seeds": f"{VAL_S} * {MULT} + i, i < {a.episodes}",
           "oracle": summary(rows), "actuated_c": summary(base),
           "oracle_overruled_share": round(sum(r["overruled"] for r in rows) / max(1, sum(r["searched"] for r in rows)), 4),
           "oracle_seconds_per_episode": round(float(np.mean([r["seconds"] for r in rows])), 1)}
    if a.policy:   # PufferLib's own eval on the same val hours, as r1's was
        name, pol = a.policy, json.loads((HERE / "rungs" / f"{a.policy}.json").read_text(encoding="utf-8"))
        pol = {"delay_s": pol["pufferlib_eval_val"]["delay_s"]}
    else:
        name, pol = "r1", val["val"].get("r1")
    if pol and a.episodes == 1024:
        d_or = res["oracle"]["delay_s_episode_mean"]
        res[f"{name}_delay_s"] = pol["delay_s"]
        res[f"{name}_below_oracle"] = round(1.0 - pol["delay_s"] / d_or, 4)
        res["tripwire_fires"] = bool(pol["delay_s"] < 0.95 * d_or)
    res["seconds"] = round(time.time() - t0)
    path = HERE / "rungs" / f"{a.out}.json"
    path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("what",)}, indent=1))


if __name__ == "__main__":
    main()
