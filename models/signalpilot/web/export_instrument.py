"""Export SignalPilot's live instrument ("Run the lights") for the website.

The instrument runs three controllers on the same simulated hour in the visitor's browser: the visitor, SignalPilot
and actuated control. The simulator is TrafficSim's SignalPilot env compiled to WebAssembly (sp_env.wasm, built by
shared/traffic/wasm/build.py from the same C the Python harness loads); the network and the actuated controller are
ports in site/src/instruments/signalpilot/. Every hour is simulated (generator g1: Poisson arrivals at January's mean
rate per movement and clock hour). No Zurich row is shipped: the licence (InC-NC) forbids it, and the env needs only
the aggregates already in sp_site.h.

This file runs the Python side and writes, to site/public/instruments/signalpilot/:
  weights.{json,bin}    the shipped weights, float32 (float16 also matched every recorded decision, see below; float32
                        keeps the browser's controller the shipped one, at 467 kB)
  examples.{json,bin}   meta: what the page draws and shows (the site's lanes, loops, groups and stages; the three
                        example hours; January's published dev figures). Tensors: the first PREFIX_S seconds of
                        observations of each example hour, for the network parity cases (the page never loads them)
  reference.json        network parity (site/tests/parity.test.ts): logits and value, every 10 s, for each example
                        hour as recorded and with loop d5 dead
  env_reference.json    golden runs of the Python harness (puffer/spenv.py) for the bit-for-bit test of the browser
                        env, the actuated port and the network in closed loop (site/tests/signalpilot.test.ts)
  LICENSE-DATA.md       what the data are and their licence

    python models/signalpilot/web/export_instrument.py
"""
import ctypes as C
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(MODEL))
PUFFER = os.path.join(REPO, "shared", "traffic", "puffer")
sys.path.insert(0, MODEL)
sys.path.insert(0, PUFFER)
sys.path.insert(0, REPO)

import baselines as B  # noqa: E402
import spenv  # noqa: E402
from score_val import MULT, VAL_S  # noqa: E402
from trafficsim import sites  # noqa: E402

from signalpilot import ACTIONS, STAGES, SignalPilot, obs_names  # noqa: E402

from mlratchet.webexport import instrument_dir, roundtrip, write_json, write_pack  # noqa: E402

OUT = instrument_dir("signalpilot")
RUNGS = os.path.join(PUFFER, "rungs")
SANDBOX_S = 5000                 # the page's hours: seed SANDBOX_S * MULT + k (no bank uses 5000)
PREFIX_S = 300                   # observations shipped per example hour, for the network parity cases
EVERY = 60                       # golden runs: a checkpoint hash every 60 records
MAX_VEH = 768
DEAD = 4                         # the perturbed parity variant: loop d5 (index 4) dead


def actuated():
    """Actuated with shield v3's tuning (rungs/val_shield3.json: gap 8 s, maximum greens x3 = 51 / 48 s)."""
    val = json.load(open(os.path.join(RUNGS, "val_shield3.json"), encoding="utf-8"))
    return B.Actuated(gap=val["actuated_gap_s"], max_scale=val["actuated_max_scale"])


def actuated_params():
    val = json.load(open(os.path.join(RUNGS, "val_shield3.json"), encoding="utf-8"))
    s = val["actuated_max_scale"]
    return {"gap_s": val["actuated_gap_s"], "min_green_s": [B.MIN_GREEN[B.NS], B.MIN_GREEN[B.EW]],
            "max_green_s": [B.MAX_GREEN[B.NS] * s, B.MAX_GREEN[B.EW] * s], "tram_max_s": B.TRAM_MAX,
            "from": "shared/traffic/puffer/rungs/val_shield3.json (baselines.Actuated, tuned on train seeds)"}


# ---------------------------------------------------------------------------------------------------- golden runs
RECORD = ("obs f32[137] | mask u8[6] | loops u8[10] | signals i32[12] | waits f64[12] | reward f32 | "
          "stage, target, queued, done i32[4] | time f64 | n i32 | vehicles f32[5n] (lane, s, v, length, kind); "
          "little-endian; one record after reset and one after each step, chained into one sha256")


class Recorder:
    """Every observable of the env after reset and after each step, as bytes (RECORD), chained into one sha256. The
    browser test (site/tests/signalpilot.test.ts) builds the same bytes from the WebAssembly env."""

    def __init__(self, env):
        self.env, self.h, self.n, self.cps = env, hashlib.sha256(), 0, []
        self.vbuf = (C.c_float * (5 * MAX_VEH))()

    def add(self):
        e, L, p = self.env, self.env.L, self.env.ptr
        o, m = e._om()
        st = e.state()
        n = L.spx_vehicles(p, self.vbuf, MAX_VEH)
        b = (o.astype("<f4").tobytes() + m.astype(np.uint8).tobytes() + bytes(st["loops"])
             + np.asarray(st["signals"], "<i4").tobytes() + np.asarray(e.waits(), "<f8").tobytes()
             + np.float32(L.spx_reward(p)).astype("<f4").tobytes()
             + np.asarray([st["stage"], st["target"], st["queued"], L.spx_done(p)], "<i4").tobytes()
             + np.float64(st["t"]).astype("<f8").tobytes() + np.int32(n).astype("<i4").tobytes()
             + np.ctypeslib.as_array(self.vbuf)[:5 * n].astype("<f4").tobytes())
        self.h.update(b)
        if self.n % EVERY == 0:
            self.cps.append(self.h.hexdigest()[:16])
        self.n += 1


def stats_list(env):
    return [float(v) for v in env.stats().values()]   # SPStats field order (spenv.SPStats, sp_wasm.c spw_stats)


def golden(name, seed, hour, weekend, scale, driver, sp=None):
    cfg = {"hour": hour, "weekend": weekend}
    if scale >= 0:
        cfg.update(scale_lo=scale, scale_hi=scale)
    env = spenv.Env(seed, **cfg)
    env.reset()
    rec = Recorder(env)
    rec.add()
    rng = np.random.default_rng(seed % 2**32)
    ctl = actuated() if driver == "actuated" else None
    if sp is not None:
        sp.reset()
    acts = []
    while not env.L.spx_done(env.ptr):
        o, m = env._om()
        if driver == "random":            # mostly hold; sometimes a random allowed stage; rarely anything (illegal)
            u = rng.random()
            a = 0
            if u < 0.02:
                a = int(rng.integers(6))
            elif u < 0.12:
                ok = [k for k in range(1, 6) if m[k]]
                a = int(rng.choice(ok)) if ok else 0
        elif driver == "hold":
            a = 0
        elif driver == "actuated":
            a = ctl(env, m)
        else:
            a = sp.act(o, m)
        acts.append(a)
        env.step(a)
        rec.add()
    st = env.state()
    return {"name": name, "seed": seed, "hour": hour, "weekend": weekend, "scale": scale, "driver": driver,
            "actions": "".join(map(str, acts)), "checkpoints": rec.cps, "sha256": rec.h.hexdigest(),
            "records": rec.n, "stats": stats_list(env), "hour0": st["hour0"], "weekend0": st["weekend"],
            "scale0": st["scale"]}


def example_hash(obs, mask):
    """The recorded observations and masks of an example hour, chained per second (f32[137] | u8[6])."""
    h, cps = hashlib.sha256(), []
    for k, (o, m) in enumerate(zip(obs, mask)):
        h.update(np.asarray(o, "<f4").tobytes() + np.asarray(m, np.uint8).tobytes())
        if k % EVERY == 0:
            cps.append(h.hexdigest()[:16])
    return cps, h.hexdigest()


# ---------------------------------------------------------------------------------------------------- the page's data
def site_meta():
    """What the page draws: lanes, movements, loops, groups and stages, from the geometry the env was generated from
    (trafficsim/sites.py, the same numbers sp_site.h holds)."""
    s = sites.zurich()
    plan, names = sites.zurich_plan()
    info = json.load(open(os.path.join(REPO, "shared", "traffic", "trafficdata", "site_zurich.json"), encoding="utf-8"))
    groups = [{"name": g, **{k: info["groups"][g][k] for k in ("mode", "from", "to", "where")}} for g in s.groups]
    dets = [{"name": d["name"], "lane": d["lane"], "x0": d["x0"], "len": d["len"],
             "distance_m": info["detectors"][d["name"]]["distance_m"], "side": info["detectors"][d["name"]]["side"],
             "where": info["detectors"][d["name"]]["lane"]} for d in s.dets]
    return {
        "lanes": [{"name": l["name"], "kind": l["kind"], "len": l["len"], "vmax": l["vmax"], "up": l.get("up", -1)}
                  for l in s.lanes],
        "moves": [{"name": m["name"], "from": m["from"], "to": m["to"], "group": m["group"], "box": m["box"]}
                  for m in s.moves],
        "dets": dets, "groups": groups,
        "stages": [{"name": n, "groups": [g for g in range(12) if (plan.stage_groups[k] >> g) & 1]}
                   for k, n in enumerate(names)],
        "min_green_s": [int(plan.min_green[g]) for g in range(12)],
        "call_loops": {"sg2": "d4", "sg3": "d4", "sg4": "d5", "sg5": "d5"},
        "recall": [g for g in range(12) if g in (0, 5, 6, 7, 8, 9)],
    }


def january():
    """January's published dev figures (rungs/devgate_r6.json): real demand rebuilt from January's loops, replayed in
    TrafficSim. The real controller appears only here, as its own logged timing on that demand."""
    d = json.load(open(os.path.join(RUNGS, "devgate_r6.json"), encoding="utf-8"))["results"]
    row = lambda k: {"delay_s": d[k]["mean_delay_s"], "tram_delay_s": d[k]["tram_delay_s"], "vehicles": d[k]["vehicles"]}  # noqa: E731
    return {"what": "January 2019 (dev, not the exam): 616 hours of real demand rebuilt from the loops and replayed "
                    "in TrafficSim p1, the same arrivals for every controller (shared/traffic/puffer/rungs/devgate_r6.json)",
            "logged": row("logged"), "actuated": row("actuated"), "signalpilot": row("r6_argmax")}


def exam():
    """The February exam's figures (rungs/exam.json, run once on 16 Dec 2026): real demand rebuilt from February's loops
    and replayed in TrafficSim, the same arrivals for every controller."""
    d = json.load(open(os.path.join(RUNGS, "exam.json"), encoding="utf-8"))["results"]
    row = lambda k: {"delay_s": d[k]["mean_delay_s"], "tram_delay_s": d[k]["tram_delay_s"]}  # noqa: E731
    return {"what": "February 2019, the exam (run once): 558 hours of real demand rebuilt from the loops and replayed in "
                    "TrafficSim p1 (shared/traffic/puffer/rungs/exam.json)",
            "logged_inflated_by": "the west approach (sg1): it has no working loop, so its demand is simulated from "
                                  "January's averages, and the replayed real timing cannot clear it on busy weekdays",
            **{k: row(k) for k in ("signalpilot", "logged", "actuated", "webster", "max_pressure", "equal_splits",
                                   "clairvoyant")}}


LICENSE = """# Data in this folder

**Everything here is simulated or aggregate. No row of the Zurich dataset is in this folder.**

- `sp_env.wasm` is TrafficSim's SignalPilot env (shared/traffic), compiled to WebAssembly by
  `shared/traffic/wasm/build.py`. It embeds the site's geometry and stage plan and January 2019's **mean arrivals per
  movement, clock hour and day type** (`shared/traffic/puffer/signalpilot/sp_site.h`): aggregates derived from the ETH
  Zurich actuated-intersection dataset (Genser et al., Data in Brief 48, 109117, 2023; data doi
  10.3929/ethz-b-000556642), licensed **In Copyright - Non-Commercial Use Permitted (InC-NC)**. Use them for
  non-commercial purposes only, with this credit.
- Every hour the page runs is **simulated**: Poisson arrivals at those mean rates (generator g1), drawn from a seed.
  They are not real traffic, and the page says so.
- `examples.*`, `reference.json` and `env_reference.json` hold simulated validation hours and golden runs of the
  Python simulator, for the browser parity tests. `examples.json` also holds January's published dev figures (mean
  delays), which are aggregates.
- `weights.*` are SignalPilot's weights (r6), trained only in simulation. Not Zurich data.

The code in this repository is MIT.
"""


def main():
    spenv.lib()
    sp = SignalPilot()
    W = {"encoder": sp.enc, "decoder": sp.dec, **{f"mingru{i}": g for i, g in enumerate(sp.gru)}}
    WF = roundtrip(W, "f32")              # identity: the browser gets the float32 weights unchanged
    f16 = roundtrip(W, "f16")
    meta = {**sp.meta, "n_weights": sp.n_weights, "obs_names": obs_names(), "actions": ACTIONS, "stages": STAGES,
            "dtype": "f32"}

    # the example hours, replayed by the shipped numpy policy (float32, and float16 for the record)
    ex_meta, xs, cases, ex_ref = [], {}, [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join(MODEL, "examples", "*.npz")))):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        obs, mask, acts = z["obs"].astype(np.float32), z["mask"], z["actions"].astype(int)
        same = {}
        for tag, w in (("f32", WF), ("f16", f16)):
            sp.enc, sp.dec, sp.gru = w["encoder"], w["decoder"], [w["mingru0"], w["mingru1"]]
            sp.reset()
            same[tag] = int(sum(sp.act(o, k) == a for o, k, a in zip(obs, mask, acts)))
        sp.enc, sp.dec, sp.gru = WF["encoder"], WF["decoder"], [WF["mingru0"], WF["mingru1"]]
        xs[f"x{i}"] = obs[:PREFIX_S]
        for variant in ("raw", "d5_dead"):
            o = obs[:PREFIX_S].copy()
            if variant == "d5_dead":       # a loop that never switches on: not occupied, times saturated, no pulses
                o[:, 6 * DEAD:6 * DEAD + 6] = np.array([0, 1, 1, 0, 0, 0], np.float32)
            sp.reset()
            outs = []
            for k in range(PREFIX_S):
                lg, v = sp.forward(o[k])
                if k % 10 == 9:
                    outs += [float(x) for x in lg] + [float(v)]
            cases.append({"example": i, "variant": variant, "outputs": outs})
        cps, digest = example_hash(obs, mask)
        ex_ref.append({"file": os.path.basename(f), "seed": m["seed"], "actions": "".join(map(str, acts)),
                       "checkpoints": cps, "sha256": digest})
        ex_meta.append({"file": os.path.basename(f), "stratum": m["stratum"], "seed": m["seed"],
                        "start_hour": m["start_hour"], "weekend": m["weekend"], "demand_scale": m["demand_scale"],
                        "signalpilot": m["signalpilot"], "actuated": m["actuated_v3"],
                        "numpy_same_actions": same, "seconds": int(len(acts))})
        print(f"{os.path.basename(f)}: numpy replays {same['f32']} / {len(acts)} decisions with float32 weights, "
              f"{same['f16']} with float16")

    write_pack(OUT / "weights", W, dtype="f32", meta=meta)
    write_pack(OUT / "examples", xs, dtype="f32", meta={
        "site": site_meta(), "examples": ex_meta, "january": january(), "exam": exam(), "actuated": actuated_params(),
        "sandbox": {"seed_base": SANDBOX_S * MULT, "rule": f"hour k of the page is seed {SANDBOX_S} * {MULT} + k; "
                    "no training, selection or validation bank uses that range (train 1000, sel 7000, val 9000)"},
        "shield": {"tram_checkin_m": 220.0, "tram_north_m": 20.0, "max_wait_s": 120.0, "max_wait_tram_s": 90.0},
        "scale_range": [spenv.default_config().scale_lo, spenv.default_config().scale_hi],
        "prefix_s": PREFIX_S, "dead_loop": "d5",
    })
    write_json(OUT / "reference.json", {"cases": cases, "tolerance": 2e-3})

    # golden runs of the Python harness
    runs = []
    s0, s1 = SANDBOX_S * MULT, SANDBOX_S * MULT + 1
    plan = [("random, 08:00 weekday", s0, 8, 0, -1.0, "random"),
            ("random, 17:00 weekend", s1, 17, 1, -1.0, "random"),
            ("random, 03:00 weekday (no trams)", s0 + 2, 3, 0, -1.0, "random"),
            ("random, hour and day drawn (val seed 5)", VAL_S * MULT + 5, -1, -1, -1.0, "random"),
            ("random, 08:00 weekday, demand x1.40", s0 + 3, 8, 0, 1.4, "random"),
            ("hold (shield only), 12:00 weekday", s0 + 4, 12, 0, -1.0, "hold"),
            ("actuated, 08:00 weekday", s0, 8, 0, -1.0, "actuated"),
            ("actuated, 18:00 weekend", s1 + 5, 18, 1, -1.0, "actuated"),
            ("signalpilot, 08:00 weekday", s0, 8, 0, -1.0, "signalpilot"),
            ("signalpilot, 22:00 weekend", s1 + 6, 22, 1, -1.0, "signalpilot")]
    for args in plan:
        r = golden(*args, sp=sp)
        n = max(1, r["stats"][3])
        print(f"  {r['name']}: delay {r['stats'][2] / n:.2f} s/veh, {int(r['stats'][3])} vehicles, "
              f"shield {int(r['stats'][8])}, illegal {int(r['stats'][9])}, {r['records']} records")
        runs.append(r)
    write_json(OUT / "env_reference.json", {
        "what": "golden runs of the Python harness (shared/traffic/puffer/spenv.py) for the browser env's bit-for-bit "
                "test; written by models/signalpilot/web/export_instrument.py",
        "record": RECORD,
        "checkpoint_every": EVERY, "stats_fields": [k for k, _ in spenv.SPStats._fields_], "physics": "trafficsim-physics-p1",
        "runs": runs, "examples": ex_ref,
    })
    (OUT / "LICENSE-DATA.md").write_text(LICENSE, encoding="utf-8", newline="\n")
    size = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {OUT}: {len(cases)} parity cases, {len(runs)} golden runs, {size / 1e6:.2f} MB in all")


if __name__ == "__main__":
    main()
