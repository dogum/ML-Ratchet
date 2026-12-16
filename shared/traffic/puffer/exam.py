"""SignalPilot's exam: seven arms on February 2019's real demand in TrafficSim (rule: rungs/exam_rule.md).

The dev gate's replay (devgate_january.py), extended to the spec's seven arms and metrics. February is read only
by `--month feb`, once, after the rule, this harness and the baselines were committed and pushed.

    python exam.py --webster-plan          # rungs/exam_webster_plan.json (January's aggregates)
    python exam.py --tune-maxpressure      # rungs/exam_maxpressure_tune.json (128 train seeds, simulated)
    python exam.py --month jan             # the dry run on January (dev): rungs/exam_january_dryrun.json
    python exam.py --month feb             # the exam, once: rungs/exam.json
    python exam.py --month jan --segments 2 --clairvoyant-horizon 0    # quick check: clairvoyant(0) == actuated
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "checks"))
sys.path.insert(0, str(ROOT / "models" / "signalpilot"))
import baselines as B  # noqa: E402
import devgate_january as dg  # noqa: E402
import oracle as O  # noqa: E402
import spenv  # noqa: E402
import trafficsim as ts  # noqa: E402
import twin_january as twin  # noqa: E402
from score_val import MULT, TRAIN_S, summary  # noqa: E402
from signalpilot import SignalPilot  # noqa: E402
from trafficdata import zurich  # noqa: E402

SHIELD = {"tram_checkin_m": 220.0, "tram_north_m": 20.0}
ARMS = ["signalpilot", "logged", "actuated", "webster", "max_pressure", "equal_splits", "clairvoyant"]
OTHERS = ["logged", "actuated", "webster", "max_pressure", "equal_splits"]   # the verdict's five controllers
PED = [6, 7, 8, 9]                       # sg7-sg10, 0-indexed
SEED0 = {"jan": 20190101, "feb": 20190201}
MONTH = {"jan": "2019-01", "feb": "2019-02"}
HOLIDAYS = {"jan": dg.HOLIDAYS, "feb": set()}
SLOTS = (1, 2, 3, 5, 8, 10, 15, 20)
WARM = dg.WARM
_POL = {}


def rec(name):
    return json.loads((HERE / "rungs" / f"{name}.json").read_text(encoding="utf-8"))


def write(name, obj):
    p = HERE / "rungs" / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(p, flush=True)
    return p


def settings():
    """Every arm's settings, from records committed before February is read."""
    v3 = rec("val_shield3")
    assert float(v3["tram_checkin_m"]) == SHIELD["tram_checkin_m"] and float(v3["tram_north_m"]) == SHIELD["tram_north_m"]
    act = (float(v3["actuated_gap_s"]), float(v3["actuated_max_scale"]))
    tune = rec("tripwire_r6_tune")
    mp = rec("exam_maxpressure_tune")
    return {"actuated": act, "oracle_par": O.params(*act), "oracle_horizon": int(tune["chosen_horizon_s"]),
            "max_pressure_slot_s": int(mp["chosen_slot_s"])}


# --- demand ------------------------------------------------------------------------------------------------------

def segments(month):
    """As devgate_january.segments, for either month: logged greens, commands, rebuilt arrivals, clock and day type."""
    d = zurich.load(month)
    t, sgl, detl = d["t"], d["sg"].astype(np.int16), d["det"].astype(np.uint8)
    assert (t.astype("datetime64[s]").astype("datetime64[M]") == np.datetime64(MONTH[month])).all()
    out = []
    for k, (i0, i1) in enumerate(twin.segments(t, sgl)):
        j0 = i0 + int((3600 - t[i0] % 3600) % 3600)
        if i1 - j0 < 2 * 3600:
            continue
        green = (sgl[j0:i1] == 1).astype(np.int32)
        cmd = green | np.r_[green[1:], green[-1:]]
        arr = twin.rebuild(detl[j0:i1], green, dg.site(), np.random.default_rng([SEED0[month], k]), dg.OPTS)
        day = dt.date(1970, 1, 1) + dt.timedelta(days=int(t[j0] // 86400))
        out.append({"k": k, "start": str(np.datetime64(int(t[j0]), "s")), "day": str(day), "n": int(i1 - j0),
                    "green": green, "cmd": cmd, "arr": arr, "hour0": int(t[j0] % 86400 // 3600),
                    "weekend": int(day.weekday() >= 5 or day in HOLIDAYS[month])})
    return out


# --- arms --------------------------------------------------------------------------------------------------------

def controller(name, cfg):
    if name == "signalpilot":
        if "p" not in _POL:
            _POL["p"] = SignalPilot()
        pol = _POL["p"]
        pol.reset()
        return lambda env, mask: pol.act(env.obs, mask)          # argmax: what ships (rungs/r6_ship.json)
    if name == "actuated":
        return B.Actuated(gap=cfg["actuated"][0], max_scale=cfg["actuated"][1])
    if name == "webster":
        return B.Webster()
    if name == "max_pressure":
        return B.MaxPressure(slot=cfg["max_pressure_slot_s"])
    if name == "equal_splits":
        return B.EqualSplits()
    if name == "clairvoyant":
        return O.Clairvoyant(cfg["oracle_horizon"], cfg["oracle_par"])
    raise ValueError(name)


def ped_r2(green, n):
    """Per pedestrian group: the sum of r^2 over its non-green runs inside the scored window [WARM, n)."""
    g = np.asarray(green[WARM:n, PED], dtype=bool)
    out = []
    for j in range(g.shape[1]):
        red = np.r_[False, ~g[:, j], False].astype(np.int8)
        e = np.flatnonzero(np.diff(red))
        r = (e[1::2] - e[0::2]).astype(float)
        out.append(float((r * r).sum()))
    return out


def run_env(seg, name, cfg):
    env = spenv.Env(seed=seg["k"], episode_s=seg["n"], hour=seg["hour0"], weekend=seg["weekend"], **SHIELD)
    env.set_external(True)
    o, m = env.reset()
    env.obs = o
    ctl = controller(name, cfg)
    ahead = 1.0 + (cfg["oracle_horizon"] if name == "clairvoyant" else 0)
    arr = np.ascontiguousarray(seg["arr"].astype(ts.ARR_DTYPE))
    green = np.zeros((seg["n"], 12), np.int8)
    sig = (spenv.C.c_int * 12)()
    p, held, forced0 = 0, 0, 0.0
    f_prev, o_prev, union, ov_scored = 0, 0, 0, 0
    for k in range(seg["n"]):
        if k == WARM:
            forced0 = env.stats()["shield_forced"]
        q = int(np.searchsorted(arr["t"], k + ahead, side="left"))   # arrivals before k + 1 (+ the horizon)
        room = 1024 - env.waiting()
        if q - p > room:
            held += 1
        q = min(q, p + room)
        env.push(arr[p:q])
        p = q
        o, m, r, d = env.step(ctl(env, m))
        env.obs = o
        env.drain()
        env.L.spx_signals(env.ptr, sig)
        green[k] = np.frombuffer(sig, np.int32) == ts.GREEN
        st = env.stats()   # per second: did the shield act, or the stage controller hold a request for min greens?
        if k >= WARM:
            union += int(st["shield_forced"] > f_prev or st["overrides"] > o_prev)
            ov_scored += st["overrides"] - o_prev
        f_prev, o_prev = st["shield_forced"], st["overrides"]
    s = env.stats()
    info = {"max_wait_s": s["max_wait"], "shield_forced_scored": s["shield_forced"] - forced0,
            "overrides_scored": ov_scored, "shield_or_min_green_scored": union,
            "scored_s": seg["n"] - WARM, "overrides": s["overrides"], "conflicts": s["conflicts"] + s["ig_violations"],
            "illegal": s["illegal"], "arrivals_held_steps": held, "not_pushed": int(len(arr) - p)}
    if name == "clairvoyant":
        info.update({"searched": int(ctl.info[0]), "overruled": int(ctl.info[2])})
    return env.records(), green, info


def job(x):
    seg, name, cfg = x
    t0 = time.time()
    if name == "logged":
        recs, info = dg.run_logged(seg)
        green = seg["green"]
    else:
        recs, green, info = run_env(seg, name, cfg)
    grp = np.array([m["group"] for m in dg.site().moves])
    ff = np.array([dg.free_flow(m, k, v) for m, k, v in zip(recs["move"], recs["kind"], recs["v0f"])])
    dly = recs["t_exit"] - recs["t_arr"] - ff
    keep = recs["t_arr"] >= WARM
    return {"k": seg["k"], "day": seg["day"], "name": name, "seconds": time.time() - t0, "info": info,
            "delay": dly[keep], "kind": recs["kind"][keep], "group": grp[recs["move"][keep]],
            "move": recs["move"][keep], "stops": recs["stops"][keep],
            "arrived_scored": int((seg["arr"]["t"] >= WARM).sum()), "exited_scored": int(keep.sum()),
            "ped_r2": ped_r2(green, seg["n"]), "ped_T": seg["n"] - WARM}


def pool_arm(rows, names):
    d = np.concatenate([r["delay"] for r in rows])
    kind = np.concatenate([r["kind"] for r in rows])
    grp = np.concatenate([r["group"] for r in rows])
    move = np.concatenate([r["move"] for r in rows])
    stops = np.concatenate([r["stops"] for r in rows])
    road = kind != ts.TRAM
    groups = {}
    for g in np.unique(grp[road]):
        x = d[road & (grp == g)]
        groups[names[int(g)]] = {"n": int(len(x)), "mean_s": round(float(x.mean()), 2),
                                 "p95_s": round(float(np.percentile(x, 95)), 1), "max_s": round(float(x.max()), 1)}
    trams = {}
    for mv in np.unique(move[~road]):
        x = d[~road & (move == mv)]
        trams[dg.site().moves[int(mv)]["name"]] = {"n": int(len(x)), "mean_s": round(float(x.mean()), 2),
                                                   "p95_s": round(float(np.percentile(x, 95)), 1)}
    T = sum(r["ped_T"] for r in rows)
    ped = {names[g]: round(sum(r["ped_r2"][j] for r in rows) / (2.0 * T), 2) for j, g in enumerate(PED)}
    arrived = sum(r["arrived_scored"] for r in rows)
    exited = sum(r["exited_scored"] for r in rows)
    info = {}
    for r in rows:
        for k, v in r["info"].items():
            info[k] = max(info.get(k, v), v) if k == "max_wait_s" else info.get(k, 0) + v
    worst = max(groups, key=lambda g: groups[g]["p95_s"])
    out = {"segments": len(rows), "vehicles": int(road.sum()), "mean_delay_s": round(float(d[road].mean()), 3),
           "stops_per_veh": round(float(stops[road].mean()), 3),
           "tram_delay_s": round(float(d[~road].mean()), 2), "trams": int((~road).sum()),
           "groups": groups, "worst_group_p95": {"group": worst, "p95_s": groups[worst]["p95_s"]},
           "max_vehicle_delay_s": round(float(d[road].max()), 1),
           "trams_by_direction": trams, "pedestrian_wait_s": {**ped, "mean": round(float(np.mean(list(ped.values()))), 2),
                                                               "max": max(ped.values())},
           "inside_at_end": int(arrived - exited), "inside_at_end_share": round((arrived - exited) / max(1, arrived), 4),
           "info": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()},
           "seconds": round(sum(r["seconds"] for r in rows))}
    if "shield_forced_scored" in info:
        # shield_share: seconds in which sp_shield_request forced a stage or refused a request (the exam's record).
        # The rule's wording ("forced or refused a stage") also covers the stage controller holding a requested change
        # until minimum greens have run (TSStageState.overrides); added after the exam (Codex review of PR 44), with
        # the per-second union of the two.
        out["shield_share"] = round(info["shield_forced_scored"] / max(1, info["scored_s"]), 4)
        if "shield_or_min_green_scored" in info:
            out["min_green_hold_share"] = round(info["overrides_scored"] / max(1, info["scored_s"]), 4)
            out["shield_or_min_green_share"] = round(info["shield_or_min_green_scored"] / max(1, info["scored_s"]), 4)
    return out


def bootstrap(rows, n=4000, seed=7):
    days = sorted({r["day"] for r in rows})
    agg = {}
    for r in rows:
        road = r["kind"] != ts.TRAM
        x = np.array([r["delay"][road].sum(), road.sum(), r["delay"][~road].sum(), (~road).sum()], dtype=float)
        agg[(r["name"], r["day"])] = agg.get((r["name"], r["day"]), 0.0) + x
    A = {nm: np.array([agg[(nm, d)] for d in days]) for nm in ARMS}
    idx = np.random.default_rng(seed).integers(0, len(days), (n, len(days)))
    mean = lambda a, i, j: a[idx][:, :, i].sum(1) / a[idx][:, :, j].sum(1)   # noqa: E731
    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]   # noqa: E731
    sp = A["signalpilot"]
    out = {"resamples": n, "seed": seed, "days": len(days),
           "skill": {nm: ci(1 - mean(sp, 0, 1) / mean(A[nm], 0, 1)) for nm in ARMS if nm != "signalpilot"},
           "tram_ratio_minus_1": {nm: ci(mean(sp, 2, 3) / mean(A[nm], 2, 3) - 1) for nm in ("logged", "actuated")},
           "day_sums": {"note": "per service day: road delay sum (s), road vehicles, tram delay sum (s), trams",
                        "days": days, **{nm: [[round(float(v), 1) for v in row] for row in A[nm]] for nm in ARMS}}}
    return out


def verdicts(res, boot):
    sk = boot["skill"]
    lo = {nm: sk[nm][0] > 0 for nm in OTHERS}
    hi = {nm: sk[nm][1] < 0 for nm in OTHERS}
    if all(lo.values()):
        delay = "win"
    elif hi["equal_splits"] or all(hi.values()):
        delay = "loss"
    elif not any(lo.values()) and not any(hi.values()):
        delay = "tie"
    else:
        delay = "mixed"
    tr = boot["tram_ratio_minus_1"]
    below = [tr[nm][1] < 0 for nm in ("logged", "actuated")]
    above = [tr[nm][0] > 0 for nm in ("logged", "actuated")]
    tram = "win" if all(below) else "loss" if all(above) else "tie" if not any(below + above) else "mixed"
    d_sp, d_or = res["signalpilot"]["mean_delay_s"], res["clairvoyant"]["mean_delay_s"]
    return {"mean_delay": delay, "trams": tram,
            "beats_interval_above_0": lo, "loses_interval_below_0": hi,
            "tripwire": {"signalpilot_vs_clairvoyant": round(1 - d_sp / d_or, 4), "fires": bool(d_sp < 0.95 * d_or)}}


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        return ""


# --- tuning and plans (simulated hours and January aggregates only) ---------------------------------------------

def tune_episode(x):
    slot, seed = x
    env = spenv.Env(seed=seed, **SHIELD)
    ctl = B.MaxPressure(slot=slot)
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


def tune_maxpressure():
    spenv.lib()
    t0 = time.time()
    with Pool(14) as pool:
        res = {sl: summary(pool.map(tune_episode, [(sl, TRAIN_S * MULT + i) for i in range(128)])) for sl in SLOTS}
    best = min(res, key=lambda sl: res[sl]["delay_s_episode_mean"])
    write("exam_maxpressure_tune", {
        "what": "max-pressure's decision slot, chosen on the 128 train-seed episodes that tuned actuated control "
                "(simulated, generator g1, shield v3), before February was read",
        "rule": "rungs/exam_rule.md", "train_seeds": f"{TRAIN_S} * {MULT} + i, i < 128", **SHIELD,
        "by_slot": {str(sl): {"delay_s": v["delay_s_episode_mean"], "tram_delay_s": v["tram_delay_s"],
                              "max_wait_s_mean": v["max_wait_s_mean"], "shield_share": v["shield_share"]}
                    for sl, v in res.items()},
        "chosen_slot_s": best, "seconds": round(time.time() - t0)})


def webster_plan():
    plans = B.webster_plans()
    write("exam_webster_plan", {
        "what": "Webster (1958) fixed-time plans per clock hour and day type, from January's mean arrivals "
                "(signalpilot/sp_site.h, aggregates) and TrafficSim's saturation flow; written before February was read",
        "rule": "rungs/exam_rule.md", "saturation_flow_veh_h_per_lane": B.SAT_FLOW, "lost_time_s": B.LOST_S,
        "cycle_limits_s": [30, 120], "stages": {"0": "north-south (approaches N, S)", "1": "east-west (W, E)"},
        "plans": {f"{'weekend' if w else 'weekday'} {h:02d}:00": v for (w, h), v in sorted(plans.items())}})


# --- the run -----------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", choices=("jan", "feb"))
    ap.add_argument("--segments", type=int, default=0, help="first N segments only (a check; not the exam)")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--clairvoyant-horizon", type=int, default=None, help="override (checks only)")
    ap.add_argument("--tune-maxpressure", action="store_true")
    ap.add_argument("--webster-plan", action="store_true")
    a = ap.parse_args()
    if a.webster_plan:
        return webster_plan()
    if a.tune_maxpressure:
        return tune_maxpressure()
    if not a.month:
        raise SystemExit("--month jan|feb")
    check = bool(a.segments or a.clairvoyant_horizon is not None or a.arms != ",".join(ARMS))
    if a.month == "feb" and check:
        raise SystemExit("February runs whole, once, with every arm and the committed settings")
    cfg = settings()
    if a.clairvoyant_horizon is not None:
        cfg["oracle_horizon"] = a.clairvoyant_horizon
    arms = a.arms.split(",")
    head = git_head()
    if a.month == "feb":
        log = HERE / "rungs" / "exam_attempts.json"
        att = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
        att.append({"started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_head": head})
        log.write_text(json.dumps(att, indent=1) + "\n", encoding="utf-8", newline="\n")
    t0 = time.time()
    segs = segments(a.month)
    if a.segments:
        segs = segs[:a.segments]
    print(f"{a.month}: {len(segs)} segments, {sum(s['n'] for s in segs) / 3600:.1f} h, "
          f"{sum(len(s['arr']) for s in segs)} arrivals; rebuilt in {time.time() - t0:.0f} s", flush=True)
    spenv.lib()
    O.lib()
    jobs = [(s, nm, cfg) for nm in arms for s in segs]
    jobs.sort(key=lambda j: j[1] != "clairvoyant")            # the slow arm first
    with Pool(14) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    names = dg.site().groups
    res = {nm: pool_arm([r for r in rows if r["name"] == nm], names) for nm in arms}
    out = {"what": f"SignalPilot's exam arms on {MONTH[a.month]}'s real demand, rebuilt from the loops with January's "
                   "rules, in TrafficSim" + (" (the exam)" if a.month == "feb" else " (dry run on dev data)"),
           "rule": "rungs/exam_rule.md (committed before February was read)", "git_head": head,
           "data": f"ETH Zurich intersection, {MONTH[a.month]}; aggregates only",
           "physics": spenv.lib().spx_physics().decode(), "shield": SHIELD,
           "model": "models/signalpilot (r6, argmax)",
           "settings": {"actuated_gap_s": cfg["actuated"][0], "actuated_max_scale": cfg["actuated"][1],
                        "max_pressure_slot_s": cfg["max_pressure_slot_s"],
                        "clairvoyant_horizon_s": cfg["oracle_horizon"], "equal_green_s": B.EQUAL_GREEN,
                        "webster": "rungs/exam_webster_plan.json"},
           "segments": [{"k": s["k"], "start": s["start"], "day": s["day"], "hours": round(s["n"] / 3600, 2),
                         "hour0": s["hour0"], "weekend": s["weekend"], "arrivals": int(len(s["arr"]))} for s in segs],
           "results": res}
    if set(ARMS) <= set(arms) and not a.segments:
        out["day_block_95ci"] = bootstrap(rows)
        out["verdicts"] = verdicts(res, out["day_block_95ci"])
        out["january_gate_tests_reapplied"] = dg.gate(res, "signalpilot")
    out["seconds"] = round(time.time() - t0)
    name = {"jan": "exam_january_dryrun", "feb": "exam"}[a.month] + ("_check" if check else "")
    write(name, out)
    for nm, r in res.items():
        print(f"{nm:>13}: delay {r['mean_delay_s']:6.2f} s  trams {r['tram_delay_s']:6.2f} s  worst p95 "
              f"{r['worst_group_p95']}  stops {r['stops_per_veh']:.3f}  ped {r['pedestrian_wait_s']['mean']:.1f} s  "
              f"shield {r.get('shield_share', '-')} (with min-green holds {r.get('shield_or_min_green_share', '-')})  inside {r['inside_at_end_share']:.4f}", flush=True)
    if "verdicts" in out:
        print(json.dumps({"verdicts": out["verdicts"], "skill_ci": out["day_block_95ci"]["skill"],
                          "tram_ci": out["day_block_95ci"]["tram_ratio_minus_1"],
                          "january_tests": out["january_gate_tests_reapplied"]}, indent=1))


if __name__ == "__main__":
    main()
