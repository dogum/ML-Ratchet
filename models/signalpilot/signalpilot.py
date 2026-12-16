"""SignalPilot inference: a learned, causal signal controller for one Zurich intersection, in numpy only.

Every second it reads what the real controller has (its 10 loop detectors, its 12 signal groups' states, its own
stage and the clock) and decides whether to hold the current stage or ask for another one. It never sees queue
lengths, vehicle positions or future arrivals. The safety rules (intergreens, minimum greens, a maximum wait, tram
priority) live in the shield of the environment that runs it, not here: this module only proposes.

The network is PufferLib 5.0's default recurrent policy, trained in TrafficSim (shared/traffic) on simulated demand:
    obs (137) -> linear encoder (128, no bias) -> MinGRU layer x 2 (128) -> linear decoder (7, no bias)
The decoder's first 6 outputs are the action logits, the last is the value estimate. Each MinGRU layer projects its
input to 3 x 128 (no bias): candidate c, gate z and highway r, then
    h_tilde = c + 0.5 if c >= 0 else sigmoid(c)
    state'  = state + sigmoid(z) * (h_tilde - state)
    out     = sigmoid(r) * state' + (1 - sigmoid(r)) * input
The state starts at zero at the start of each run. 116,736 weights in signalpilot_weights.npz, exported unchanged
from the PufferLib checkpoint (no BatchNorm to fold).

This module does not import mlratchet or PufferLib: the folder is copyable on its own.

    from signalpilot import SignalPilot
    sp = SignalPilot()
    sp.reset()
    action = sp.act(obs, mask)           # every second; 0 = hold, k = ask for stage k - 1
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "signalpilot_weights.npz")

DETECTORS = [f"d{i}" for i in range(1, 11)]
GROUPS = [f"sg{i}" for i in range(1, 13)]
STAGES = ["2+3+6+7+9+11", "1+4+5+8+10", "7+9+11+12", "8+9+10", "8+9+12"]   # the signal groups each stage serves
ACTIONS = ["hold"] + [f"stage {s}" for s in STAGES]
CAP_S = 120.0   # time features are seconds / 120, saturating at 1


def obs_names():
    """The 137 inputs, in order (as shared/traffic/puffer/signalpilot/sp_core.h sp_write_obs writes them)."""
    n = []
    for d in DETECTORS:   # occupancy now; time since it last switched on and off; pulses in the last 5, 15, 60 s
        n += [f"{d} occupied", f"{d} s since on / 120", f"{d} s since off / 120",
              f"{d} pulses 5 s", f"{d} pulses 15 s", f"{d} pulses 60 s"]
    for g in GROUPS:      # one-hot state (red, red-amber, green, amber) and time in it
        n += [f"{g} {s}" for s in ("red", "red-amber", "green", "amber")] + [f"{g} s in state / 120"]
    n += [f"stage {s} active" for s in STAGES] + [f"stage {s} requested" for s in STAGES]
    n += ["s in stage / 120", "changing stage", "tram call sg11 (S-N)", "tram call sg12 (N-S)",
          "sin(2 pi hour / 24)", "cos(2 pi hour / 24)", "weekend"]
    return n


def _sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


class SignalPilot:
    def __init__(self, weights=WEIGHTS):
        z = np.load(weights)
        self.meta = json.loads(str(z["meta"]))
        self.enc, self.dec = z["encoder"], z["decoder"]
        self.gru = [z[f"mingru{l}"] for l in range(self.meta["layers"])]
        self.hidden, self.n_act = self.enc.shape[0], self.dec.shape[0] - 1
        self.reset()

    @property
    def n_weights(self) -> int:
        return int(self.enc.size + self.dec.size + sum(m.size for m in self.gru))

    def reset(self):
        """Call at the start of each run: the recurrent state starts at zero."""
        self.state = [np.zeros(self.hidden, np.float32) for _ in self.gru]

    def forward(self, obs):
        """One second: the 6 action logits and the value estimate. Advances the recurrent state."""
        x = self.enc @ np.asarray(obs, np.float32)
        H = self.hidden
        for l, W in enumerate(self.gru):
            c = W @ x
            cand, gate, hw = c[:H], c[H:2 * H], c[2 * H:]
            h_tilde = np.where(cand >= 0.0, cand + np.float32(0.5), _sigmoid(cand)).astype(np.float32)
            s = self.state[l]
            out = s + _sigmoid(gate) * (h_tilde - s)
            g = _sigmoid(hw)
            self.state[l] = out
            x = g * out + (np.float32(1.0) - g) * x
        y = self.dec @ x
        return y[:self.n_act], float(y[self.n_act])

    @staticmethod
    def probabilities(logits, mask):
        """Softmax over the allowed actions (mask from the environment: hold is always allowed; a new stage only
        once the last change has finished)."""
        z = np.where(np.asarray(mask, bool), logits, -np.inf)
        p = np.exp(z - z.max())
        return p / p.sum()

    def act(self, obs, mask, rng=None):
        """The action for this second. Without rng, the most likely allowed action: what ships (meta['ships'],
        chosen on train seeds by shared/traffic/puffer/rungs/r6_ship_rule.md). With a numpy Generator, a sample from
        the masked softmax, as in training, PufferLib's eval and the dev gate."""
        logits, _ = self.forward(obs)
        if rng is None:
            return int(np.argmax(np.where(np.asarray(mask, bool), logits, -np.inf)))
        return int(rng.choice(self.n_act, p=self.probabilities(logits, mask)))
