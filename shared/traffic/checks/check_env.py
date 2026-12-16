"""Check: the SignalPilot env (puffer/signalpilot/sp_core.h) through its Python harness (puffer/spenv.py).

The env is what PufferLib trains in and what the browser runs, so it is checked on its own, before any training.
Written before the first run:
  1. Safety: 200 one-hour episodes (random hour and day type, seeds 1000-1199) under a random masked policy:
     TARGET 0 conflicting greens, 0 short intergreens (TrafficSim's audit), 0 illegal actions taken; every
     observation finite and within [-1, 1]; the hold action always allowed; a stage request allowed only when the
     last transition has settled, and never for the running stage.
  2. Masked actions are refused: the same episodes with uniformly random actions, masked or not. TARGET: 0
     conflicts and 0 short intergreens; every masked action taken is counted as illegal and held.
  3. The shield's maximum wait: 50 episodes with a policy that never asks for a change (always hold). TARGET: no
     called group waits longer than max_wait (120 s; trams 90 s) plus the longest transition the plan allows
     (minimum green 14 s + intergreen 17 s + red-amber 1 s + 1 s for the decision step = 33 s).
     Widened on 10 Dec 2026, after a Codex review of PR 41 found 154 s under a uniformly random masked policy:
     part 3 had run only always-hold, where no transition is ever the policy's. It now also runs three changing
     masked policies (a change asked for in 3 %, 10 % and 100 % of steps), 50 episodes each. The bound did not
     move. Before the shield fix, 100 episodes of each (seeds 1000-1099) reached 156-159 s; always-hold reached
     138 s, before and after.
  4. Determinism: two runs with the same seed give the same sha256 over observations, masks and rewards; another
     seed gives a different one.
  5. Demand: generator g1 draws, per movement and second, Poisson arrivals at January's mean rate for that clock
     hour and day type, times the episode's scale. Over 24 x 20 weekday hours the arrivals pushed, divided by the
     expected count (sp_site.h rates x the drawn scale), TARGET within 2 % overall and within 10 % in every hour.
Reported, not pass/fail: steps per second through ctypes; mean control delay under three simple controllers
(random masked, always hold with the shield, fixed cycle through the stages, 20 s each).
"""
from __future__ import annotations

import hashlib
import re
import sys
import time

import numpy as np

from _common import HERE, write

sys.path.insert(0, str(HERE.parent / "puffer"))
import spenv  # noqa: E402

EPISODES, HOLD_EPISODES = 200, 50
WAIT_POLICIES = ("hold", "masked_3pct", "masked_10pct", "masked_uniform")
TRANSITION_S = 33.0


def rates():
    """SP_RATE from sp_site.h, [weekend][hour][move] veh/h."""
    txt = (HERE.parent / "puffer" / "signalpilot" / "sp_site.h").read_text(encoding="utf-8")
    body = txt[txt.index("SP_RATE[2][24][SP_N_MOVES] = {"):]
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", body[:body.index("};")])]
    n = len(nums) // 48
    return np.array(nums).reshape(2, 24, n)


def episode(seed, policy, rng, check_obs=True, **cfg):
    env = spenv.Env(seed=seed, episode_s=3600, **cfg)
    o, m = env.reset()
    bad = {"obs": 0, "mask_hold": 0, "mask_rule": 0}
    st = env.state()
    while True:
        a = policy(env, m, rng)
        settled = st["stage"] == st["target"]
        if check_obs:
            bad["obs"] += int(not (np.isfinite(o).all() and o.min() >= -1.0 and o.max() <= 1.0))
            bad["mask_hold"] += int(m[0] != 1)
            want = np.array([1] + [int(settled and k != st["stage"]) for k in range(env.n_act - 1)])
            bad["mask_rule"] += int((m != want).any())
        o, m, r, d = env.step(a)
        st = env.state()
        if d:
            return env, bad


def p_random_masked(env, m, rng):
    return int(rng.choice(np.flatnonzero(m))) if rng.random() < 0.1 else 0


def p_random_any(env, m, rng):
    return int(rng.integers(env.n_act))


def p_hold(env, m, rng):
    return 0


def p_masked(p):
    def pol(env, m, rng):
        return int(rng.choice(np.flatnonzero(m))) if rng.random() < p else 0
    return pol


WAIT_POLICY = {"hold": p_hold, "masked_3pct": p_masked(0.03), "masked_10pct": p_masked(0.10),
               "masked_uniform": p_masked(1.0)}


def p_cycle(env, m, rng):
    st = env.state()
    held = getattr(env, "_held", 0)
    if st["stage"] == st["target"] and held >= 20:
        env._held = 0
        return 1 + (st["stage"] + 1) % (env.n_act - 1)
    env._held = held + 1
    return 0


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    out = {"scenario": "SignalPilot env on TrafficSim p1, Zurich, one-hour episodes",
           "physics": spenv.lib().spx_physics().decode(), "obs_size": spenv.lib().spx_obs_size(),
           "n_actions": spenv.lib().spx_n_act()}
    # 1 and 2
    for name, pol in (("random_masked", p_random_masked), ("random_any", p_random_any)):
        tot = {"conflicts": 0, "ig_violations": 0, "illegal": 0, "obs": 0, "mask_hold": 0, "mask_rule": 0,
               "steps": 0, "delay_sum": 0.0, "n_exit": 0}
        t1 = time.time()
        for k in range(EPISODES):
            env, bad = episode(1000 + k, pol, rng)
            s = env.stats()
            for x in ("conflicts", "ig_violations", "illegal", "delay_sum", "n_exit"):
                tot[x] += s[x]
            for x in bad:
                tot[x] += bad[x]
            tot["steps"] += 3600
        tot["mean_delay_s"] = round(tot.pop("delay_sum") / max(1, tot["n_exit"]), 2)
        tot["steps_per_s_ctypes"] = round(tot["steps"] / (time.time() - t1))
        out[name] = tot
    s1, s2 = out["random_masked"], out["random_any"]
    ok1 = s1["conflicts"] == s1["ig_violations"] == s1["illegal"] == s1["obs"] == s1["mask_hold"] == s1["mask_rule"] == 0
    ok2 = s2["conflicts"] == s2["ig_violations"] == 0 and s2["illegal"] > 0
    # 3
    by_policy = {}
    hold_delay, hold_n = 0.0, 0
    for name in WAIT_POLICIES:
        w = 0.0
        for k in range(HOLD_EPISODES):
            env, _ = episode(2000 + k, WAIT_POLICY[name], rng, check_obs=False)
            s = env.stats()
            w = max(w, s["max_wait"])
            if name == "hold":
                hold_delay += s["delay_sum"]; hold_n += s["n_exit"]  # noqa: E702
        by_policy[name] = w
    worst = max(by_policy.values())
    cfg = spenv.default_config()
    bound = max(cfg.max_wait_s, cfg.max_wait_tram_s) + TRANSITION_S
    out["max_wait"] = {"worst_s": worst, "bound_s": bound, "episodes_per_policy": HOLD_EPISODES,
                       "worst_by_policy_s": by_policy, "mean_delay_s": round(hold_delay / max(1, hold_n), 2)}
    ok3 = worst <= bound
    # 4
    def trace(seed):
        env = spenv.Env(seed=seed, episode_s=3600)
        h = hashlib.sha256()
        o, m = env.reset()
        r2 = np.random.default_rng(seed)
        for _ in range(3600):
            o, m, r, d = env.step(p_random_masked(env, m, r2))
            h.update(o.tobytes()); h.update(m.tobytes()); h.update(np.float32(r).tobytes())
        return h.hexdigest()
    a, b, c = trace(1000), trace(1000), trace(1001)
    out["determinism"] = {"seed_1000": a, "seed_1000_again": b, "seed_1001": c}
    ok4 = a == b and a != c
    # 5
    R = rates()
    got = np.zeros(24)
    exp = np.zeros(24)
    for h in range(24):
        for k in range(20):
            env = spenv.Env(seed=3000 + 100 * h + k, episode_s=3600, hour=h, weekend=0)
            env.reset()
            for _ in range(3600):
                env.step(0)
            st = env.state()
            got[h] += st["pushed"]
            exp[h] += R[0, h].sum() * st["scale"]
    ratio = got / exp
    out["demand"] = {"weekday_hours": 24, "episodes_per_hour": 20, "pushed": int(got.sum()),
                     "expected": round(float(exp.sum()), 1), "ratio_total": round(float(got.sum() / exp.sum()), 4),
                     "ratio_by_hour": [round(float(x), 3) for x in ratio]}
    ok5 = bool(abs(got.sum() / exp.sum() - 1) <= 0.02 and (np.abs(ratio - 1) <= 0.10).all())
    # context
    cyc_delay, cyc_n = 0.0, 0
    for k in range(50):
        env, _ = episode(4000 + k, p_cycle, rng, check_obs=False)
        s = env.stats()
        cyc_delay += s["delay_sum"]; cyc_n += s["n_exit"]  # noqa: E702
    out["context_mean_delay_s"] = {"random_masked": s1["mean_delay_s"], "always_hold_with_shield":
                                   out["max_wait"]["mean_delay_s"], "fixed_cycle_20s": round(cyc_delay / max(1, cyc_n), 2)}
    out["target"] = ("1: 0 conflicts, 0 short intergreens, 0 illegal, obs in [-1, 1], mask rule held; 2: 0 conflicts "
                     "with masked actions refused; 3: worst wait <= max_wait + 33 s; 4: same seed same sha256; "
                     "5: arrivals within 2 % overall and 10 % per hour of the table")
    out["passes"] = {"safety": ok1, "masked_refused": ok2, "max_wait": ok3, "determinism": ok4, "demand": ok5}
    out["pass"] = bool(ok1 and ok2 and ok3 and ok4 and ok5)
    out["runtime_s"] = round(time.time() - t0, 1)
    print(write("env", out))
    for k in ("random_masked", "random_any", "max_wait", "demand", "context_mean_delay_s", "passes", "pass"):
        print(f"  {k}: {out[k]}")


if __name__ == "__main__":
    main()
