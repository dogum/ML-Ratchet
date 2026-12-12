"""The dev gate: controllers on January's real demand in TrafficSim (rule: rungs/devgate_rule.md).

January only (dev); February is never read. Each active-control segment of January is cut to start on a whole hour,
its arrivals are rebuilt from that day's loops with the twin test's rules, and the same arrivals meet every
controller: January's logged signal timings (replayed as in the twin test), the actuated and January-fixed baselines,
and r1 in numpy. The policy reads only the simulated loops, signals, stage, tram requests and the clock.

    python devgate_january.py [--weights ../work/puffer/r1/r1.bin] [--name r1]
Writes rungs/devgate_<name>.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "checks"))
import baselines as B  # noqa: E402
import spenv  # noqa: E402
import trafficsim as ts  # noqa: E402
import twin_january as twin  # noqa: E402
from mingru_np import MinGRUPolicy  # noqa: E402
from trafficdata import zurich  # noqa: E402
from trafficsim import sites  # noqa: E402

OPTS = {"tram_stop": True, "tram_det_len": True, "tram_stop_south": True, "shares": True, "loop": "latch"}
HOLIDAYS = {dt.date(2019, 1, 1), dt.date(2019, 1, 2)}   # as export_site.py: weekend days for the demand profile
WARM = twin.WARM
_SITE, _FF, _POL = {}, {}, {}


def site():
    if "s" not in _SITE:
        _SITE["s"] = sites.zurich()
    return _SITE["s"]


def free_flow(move, kind, v0f):
    key = (int(move), int(kind), round(float(v0f), 4))
    if key not in _FF:
        if "sim" not in _SITE:
            _SITE["sim"] = ts.Sim(site())
        _FF[key] = _SITE["sim"].free_flow_time(int(move), float(v0f), ts.P1_CLASSES[int(kind)])
    return _FF[key]


def segments():
    """Per January segment: logged greens, commands, rebuilt arrivals, start hour and day type."""
    d = zurich.load("jan")
    t, sgl, detl = d["t"], d["sg"].astype(np.int16), d["det"].astype(np.uint8)
    assert (t.astype("datetime64[s]").astype("datetime64[M]") == np.datetime64("2019-01")).all()
    out = []
    for k, (i0, i1) in enumerate(twin.segments(t, sgl)):
        j0 = i0 + int((3600 - t[i0] % 3600) % 3600)          # first whole clock hour
        if i1 - j0 < 2 * 3600:
            continue
        green = (sgl[j0:i1] == 1).astype(np.int32)
        cmd = green | np.r_[green[1:], green[-1:]]
        rng = np.random.default_rng([20190101, k])
        arr = twin.rebuild(detl[j0:i1], green, site(), rng, OPTS)
        day = dt.date(1970, 1, 1) + dt.timedelta(days=int(t[j0] // 86400))
        out.append({"k": k, "start": str(np.datetime64(int(t[j0]), "s")), "day": str(day), "n": int(i1 - j0), "green": green,
                    "cmd": cmd, "arr": arr, "hour0": int(t[j0] % 86400 // 3600),
                    "weekend": int(day.weekday() >= 5 or day in HOLIDAYS)})
    return out


def run_logged(seg):
    sim = ts.Sim(site())
    for g in range(12):
        if seg["green"][0, g]:
            sim.force_signal(g, ts.GREEN)
    sim.add_arrivals(seg["arr"])
    sim.run(seg["cmd"], record_det=False)
    return sim.records(), {"overflow_steps": sim.overflow}


def controller(name, seed, weights, act=(6.0, 3.0)):
    if name == "actuated":
        return B.Actuated(gap=act[0], max_scale=act[1])
    if name == "january_fixed":
        return B.JanuaryFixed()
    if weights not in _POL:
        _POL[weights] = MinGRUPolicy(weights)
    pol = _POL[weights]
    pol.reset()
    rng = np.random.default_rng(seed) if name.endswith("sample") else None
    return lambda env, mask: pol.act(env.obs, mask, rng)


def run_env(seg, name, weights, tc=0.0, act=(6.0, 3.0), tn=0.0):
    env = spenv.Env(seed=seg["k"], episode_s=seg["n"], hour=seg["hour0"], weekend=seg["weekend"], tram_checkin_m=tc,
                    tram_north_m=tn)
    env.set_external(True)
    o, m = env.reset()
    env.obs = o
    ctl = controller(name, 1000 + seg["k"], weights, act)
    arr = np.ascontiguousarray(seg["arr"].astype(ts.ARR_DTYPE))
    p, held = 0, 0
    for k in range(seg["n"]):
        q = int(np.searchsorted(arr["t"], k + 1.0, side="left"))   # arrivals in [k, k + 1)
        room = 1024 - env.waiting()
        if q - p > room:
            held += 1
        q = min(q, p + room)
        env.push(arr[p:q])
        p = q
        o, m, r, d = env.step(ctl(env, m))
        env.obs = o
        env.drain()
    s = env.stats()
    return env.records(), {"max_wait_s": s["max_wait"], "shield_forced": s["shield_forced"], "overrides": s["overrides"],
                           "conflicts": s["conflicts"] + s["ig_violations"], "illegal": s["illegal"],
                           "env_delay_sum": s["delay_sum"], "env_n_exit": s["n_exit"],
                           "arrivals_held_steps": held, "not_pushed": int(len(arr) - p)}


def job(x):
    seg, name, weights, tc, act, tn = x
    t0 = time.time()
    recs, info = run_logged(seg) if name == "logged" else run_env(seg, name, weights, tc, act, tn)
    arr = seg["arr"]
    grp = np.array([m["group"] for m in site().moves])
    ff = np.array([free_flow(m, k, v) for m, k, v in zip(recs["move"], recs["kind"], recs["v0f"])])
    dly = recs["t_exit"] - recs["t_arr"] - ff
    scored_arr = arr["t"] >= WARM
    keep = recs["t_arr"] >= WARM
    return {"k": seg["k"], "day": seg["day"], "name": name, "seconds": time.time() - t0, "info": info,
            "delay": dly[keep], "kind": recs["kind"][keep], "group": grp[recs["move"][keep]], "move": recs["move"][keep],
            "arrived_scored": int(scored_arr.sum()), "exited_scored": int(keep.sum()),
            "all_exit_mean_delay": float(dly[recs["kind"] != ts.TRAM].mean()) if len(dly) else 0.0}


def pool_results(rows, names):
    """Pool one controller's segments."""
    d = np.concatenate([r["delay"] for r in rows])
    kind = np.concatenate([r["kind"] for r in rows])
    grp = np.concatenate([r["group"] for r in rows])
    move = np.concatenate([r["move"] for r in rows])
    road = kind != ts.TRAM
    trams = {}
    for m in np.unique(move[~road]):
        x = d[~road & (move == m)]
        trams[site().moves[int(m)]["name"]] = {"n": int(len(x)), "mean_s": round(float(x.mean()), 2),
                                               "p95_s": round(float(np.percentile(x, 95)), 1)}
    groups = {}
    for g in np.unique(grp[road]):
        x = d[road & (grp == g)]
        groups[names[int(g)]] = {"n": int(len(x)), "mean_s": round(float(x.mean()), 2),
                                 "p95_s": round(float(np.percentile(x, 95)), 1)}
    arrived = sum(r["arrived_scored"] for r in rows)
    exited = sum(r["exited_scored"] for r in rows)
    info = {}
    for r in rows:
        for k, v in r["info"].items():
            info[k] = max(info.get(k, v), v) if k == "max_wait_s" else info.get(k, 0) + v
    if "env_delay_sum" in info:   # the env's own count (all exits, warm-up included), as a cross-check
        info["env_delay_s"] = info.pop("env_delay_sum") / max(1, info["env_n_exit"])
    return {"segments": len(rows), "vehicles": int(road.sum()), "mean_delay_s": round(float(d[road].mean()), 3),
            "tram_delay_s": round(float(d[kind == ts.TRAM].mean()), 2), "trams": int((kind == ts.TRAM).sum()),
            "groups": groups, "trams_by_direction": trams, "inside_at_end": int(arrived - exited),
            "inside_at_end_share": round((arrived - exited) / max(1, arrived), 4),
            "info": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()},
            "seconds": round(sum(r["seconds"] for r in rows))}


def bootstrap(rows, names, pol, n=4000, seed=7):
    """95 % intervals from a day-block bootstrap (the spec's metric rule). The block is a service day (05:00 to about
    01:00): every segment that starts on that date is summed into it, and whole days are resampled, the same days for
    every controller. In January each day is one segment except the 15th, which is two (Codex review of PR 41: the
    first version resampled segments, so a replicate could hold half of the 15th)."""
    days = sorted({r["day"] for r in rows})
    agg = {}
    for r in rows:
        road = r["kind"] != ts.TRAM
        x = np.array([r["delay"][road].sum(), road.sum(), r["delay"][~road].sum(), (~road).sum()], dtype=float)
        agg[(r["name"], r["day"])] = agg.get((r["name"], r["day"]), 0.0) + x
    A = {nm: np.array([agg[(nm, d)] for d in days]) for nm in names}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), (n, len(days)))
    mean = lambda a, i, j: a[idx][:, :, i].sum(1) / a[idx][:, :, j].sum(1)   # noqa: E731
    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]   # noqa: E731
    p, lg, ac = A[pol], A["logged"], A["actuated"]
    return {"resamples": n, "days": len(days), "segments": len({r["k"] for r in rows}),
            "skill_vs_logged": ci(1 - mean(p, 0, 1) / mean(lg, 0, 1)),
            "skill_vs_actuated": ci(1 - mean(p, 0, 1) / mean(ac, 0, 1)),
            "tram_vs_logged": ci(mean(p, 2, 3) / mean(lg, 2, 3) - 1),
            "tram_vs_actuated": ci(mean(p, 2, 3) / mean(ac, 2, 3) - 1),
            "day_sums": {"note": "per service day: road delay sum (s), road vehicles, tram delay sum (s), trams; "
                                 "enough to recompute these intervals", "days": days,
                         **{nm: [[round(float(v), 1) for v in row] for row in A[nm]] for nm in names}}}


def gate(res, pol):
    lg, ac, p = res["logged"], res["actuated"], res[pol]
    worst = {g: round(p["groups"][g]["p95_s"] - lg["groups"][g]["p95_s"], 1) for g in lg["groups"] if g in p["groups"]}
    out = {"1_skill_vs_logged": round(1 - p["mean_delay_s"] / lg["mean_delay_s"], 4),
           "1_skill_vs_actuated": round(1 - p["mean_delay_s"] / ac["mean_delay_s"], 4),
           "2_p95_minus_logged_by_group_s": worst,
           "3_tram_vs_logged": round(p["tram_delay_s"] / lg["tram_delay_s"] - 1, 4),
           "4_inside_at_end_minus_logged": round(p["inside_at_end_share"] - lg["inside_at_end_share"], 4)}
    out["pass"] = {"1": out["1_skill_vs_logged"] >= 0.01 and out["1_skill_vs_actuated"] >= 0.01,
                   "2": max(worst.values()) <= 10.0, "3": out["3_tram_vs_logged"] <= 0.10,
                   "4": out["4_inside_at_end_minus_logged"] <= 0.01}
    out["passes"] = all(out["pass"].values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(HERE.parent / "work" / "puffer" / "r1" / "r1.bin"))
    ap.add_argument("--name", default="r1")
    ap.add_argument("--segments", type=int, default=0, help="first N segments only (a quick look; not the gate)")
    ap.add_argument("--tram-checkin", type=float, default=0.0, help="shield tram priority, m (0 = r1's env)")
    ap.add_argument("--tram-north", type=float, default=0.0, help="shield v3 northbound priority, m (0 = off, r1-r3)")
    ap.add_argument("--out", default=None, help="record name (default devgate_<name>)")
    ap.add_argument("--actuated-from", default="val_go_nogo",
                    help="the score_val record whose actuated tuning (train seeds) to use; match --tram-checkin")
    a = ap.parse_args()
    vr = json.loads((HERE / "rungs" / f"{a.actuated_from}.json").read_text(encoding="utf-8"))
    if float(vr.get("tram_checkin_m", 0.0)) != a.tram_checkin or float(vr.get("tram_north_m", 0.0)) != a.tram_north:
        raise SystemExit(f"rungs/{a.actuated_from}.json was tuned with a different shield")
    act = (float(vr["actuated_gap_s"]), float(vr["actuated_max_scale"]))
    t0 = time.time()
    segs = segments()
    if a.segments:
        segs = segs[:a.segments]
    print(f"{len(segs)} segments, {sum(s['n'] for s in segs) / 3600:.1f} h, {sum(len(s['arr']) for s in segs)} "
          f"arrivals; rebuilt in {time.time() - t0:.0f} s", flush=True)
    spenv.lib()
    w = str(Path(a.weights).resolve())
    names = ["logged", "actuated", "january_fixed", f"{a.name}_sample", f"{a.name}_argmax"]
    with Pool(14) as pool:
        rows = pool.map(job, [(s, nm, w, a.tram_checkin, act, a.tram_north) for nm in names for s in segs], chunksize=1)
    gnames = site().groups
    res = {nm: pool_results([r for r in rows if r["name"] == nm], gnames) for nm in names}
    out = {"what": "dev gate: controllers on January's real demand, rebuilt from the loops with the twin's rules",
           "rule": "rungs/devgate_rule.md (written before the gate was built or run)",
           "data": "ETH Zurich intersection, January 2019 (dev) only; aggregates only",
           "physics": spenv.lib().spx_physics().decode(), "policy_weights": Path(a.weights).name,
           "tram_checkin_m": a.tram_checkin, "tram_north_m": a.tram_north, "actuated_gap_s": act[0], "actuated_max_scale": act[1],
           "actuated_tuning_from": f"rungs/{a.actuated_from}.json",
           "segments": [{"k": s["k"], "start": s["start"], "day": s["day"], "hours": round(s["n"] / 3600, 2), "hour0": s["hour0"],
                         "weekend": s["weekend"], "arrivals": int(len(s["arr"]))} for s in segs],
           "results": res}
    if not a.segments:
        out["gate"] = gate(res, f"{a.name}_sample")
        out["gate"]["day_block_95ci"] = bootstrap(rows, names, f"{a.name}_sample")
    out["seconds"] = round(time.time() - t0)
    name = a.out or f"devgate_{a.name}"
    path = HERE / "rungs" / (f"{name}.json" if not a.segments else f"{name}_quick.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(path)
    for nm, r in res.items():
        print(f"{nm:>16}: delay {r['mean_delay_s']:6.2f} s  trams {r['tram_delay_s']:6.2f} s  inside at end "
              f"{r['inside_at_end_share']:.4f}  info {r['info']}")
    if "gate" in out:
        print(json.dumps(out["gate"], indent=1))


if __name__ == "__main__":
    main()
