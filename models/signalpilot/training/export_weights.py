"""Export a PufferLib checkpoint to ../signalpilot_weights.npz and check the numpy module against the platform's port.

    python export_weights.py [--rung r6] [--ships sample|argmax]

The checkpoint is PufferLib 5.0's flat float32 file (shared/traffic/work/puffer/<rung>/<rung>.bin, git-ignored). The
weights are copied unchanged (no BatchNorm in this network). Parity: signalpilot.py and the platform's numpy port
(shared/traffic/puffer/mingru_np.py), whose sampled runs match PufferLib's own eval on the val hours (rungs/<rung>.json),
must give the same logits on random 1-hour observation sequences.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

import _paths as _P

ROOT = os.path.abspath(os.path.join(_P.MODEL, "..", ".."))
PUFFER = os.path.join(ROOT, "shared", "traffic", "puffer")
sys.path.insert(0, PUFFER)
sys.path.insert(0, _P.MODEL)

from mingru_np import MinGRUPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="r6")
    ap.add_argument("--ships", choices=("sample", "argmax"), required=True)
    a = ap.parse_args()
    ckpt = os.path.join(ROOT, "shared", "traffic", "work", "puffer", a.rung, f"{a.rung}.bin")
    ref = MinGRUPolicy(ckpt)
    rec = json.load(open(os.path.join(PUFFER, "rungs", f"{a.rung}.json"), encoding="utf-8"))
    commit = open(os.path.join(PUFFER, "PUFFERLIB_COMMIT"), encoding="utf-8").read().split()[0]
    meta = {
        "model": "SignalPilot", "rung": a.rung, "layers": len(ref.gru), "hidden": ref.hidden,
        "obs_size": int(ref.enc.shape[1]), "n_actions": ref.n_act, "n_weights": ref.n_weights,
        "checkpoint": os.path.basename(ckpt), "checkpoint_sha256": hashlib.sha256(open(ckpt, "rb").read()).hexdigest(),
        "pufferlib_commit": commit, "trained_steps": rec.get("steps"),
        "env": "TrafficSim p1, SignalPilot env with shield v3 (tram_checkin_m 220, tram_north_m 20); "
               "reward from soft_cap_s 52 (shared/traffic/puffer/rungs/r6_rule.md)",
        "ships": a.ships,
        "ships_rule": "shared/traffic/puffer/rungs/r6_ship_rule.md",
    }
    out = os.path.join(_P.MODEL, "signalpilot_weights.npz")
    np.savez_compressed(out, meta=json.dumps(meta), encoder=ref.enc, decoder=ref.dec,
                        **{f"mingru{l}": W for l, W in enumerate(ref.gru)})

    from signalpilot import SignalPilot
    sp = SignalPilot(out)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        sp.reset()
        ref.reset()
        for _ in range(3600):
            o = rng.random(meta["obs_size"]).astype(np.float32)
            a1, v1 = sp.forward(o)
            a2, v2 = ref.forward(o)
            worst = max(worst, float(np.max(np.abs(a1 - a2))), abs(v1 - v2))
    meta["parity_max_abs_logit_diff_vs_platform_port"] = worst
    np.savez_compressed(out, meta=json.dumps(meta), encoder=ref.enc, decoder=ref.dec,
                        **{f"mingru{l}": W for l, W in enumerate(ref.gru)})
    print(json.dumps(meta, indent=1))
    print(f"wrote {out} ({os.path.getsize(out) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
