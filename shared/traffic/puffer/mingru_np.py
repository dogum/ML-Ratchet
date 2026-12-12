"""PufferLib 5.0's default policy in numpy: what r1 is, run without PufferLib.

Architecture (PufferLib-sp src/puffercpu.c, PufferNet, which matches the CUDA trainer's models.cu):
    obs (137) -> linear encoder (128, no bias) -> MinGRU layer x 2 (128) -> linear decoder (7, no bias)
The decoder's first 6 outputs are the action logits, the last is the value. Each MinGRU layer projects its input
to 3 x 128 (no bias): candidate c, gate z and highway r, then
    h_tilde = c + 0.5 if c >= 0 else sigmoid(c)
    state'  = state + sigmoid(z) * (h_tilde - state)
    out     = sigmoid(r) * state' + (1 - sigmoid(r)) * input
The state starts at zero each episode. Weight file: float32, in order encoder (128 x 137), decoder (7 x 128),
MinGRU layer 0 (384 x 128), layer 1 (384 x 128), each row-major (out x in): 116,736 numbers for this env.

numpy only. Actions: masked softmax sample (PufferLib's eval samples) or argmax.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


class MinGRUPolicy:
    def __init__(self, weights, obs_size: int = 137, hidden: int = 128, layers: int = 2, n_act: int = 6):
        w = np.fromfile(weights, dtype="<f4") if isinstance(weights, (str, Path)) else np.asarray(weights, np.float32)
        sizes = [(hidden, obs_size), (n_act + 1, hidden)] + [(3 * hidden, hidden)] * layers
        if w.size != sum(a * b for a, b in sizes):
            raise ValueError(f"{w.size} weights; this architecture needs {sum(a * b for a, b in sizes)}")
        mats, i = [], 0
        for a, b in sizes:
            mats.append(w[i:i + a * b].reshape(a, b))
            i += a * b
        self.enc, self.dec, self.gru = mats[0], mats[1], mats[2:]
        self.hidden, self.n_act = hidden, n_act
        self.reset()

    @property
    def n_weights(self) -> int:
        return int(self.enc.size + self.dec.size + sum(m.size for m in self.gru))

    def reset(self):
        self.state = [np.zeros(self.hidden, np.float32) for _ in self.gru]

    def forward(self, obs) -> tuple[np.ndarray, float]:
        """One step: logits (6,) and value; advances the recurrent state."""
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

    def act(self, obs, mask, rng: np.random.Generator | None = None) -> int:
        """Masked action: a softmax sample with rng, else the argmax."""
        logits, _ = self.forward(obs)
        z = np.where(np.asarray(mask, bool), logits, -np.inf)
        if rng is None:
            return int(np.argmax(z))
        p = np.exp(z - z.max())
        p /= p.sum()
        return int(rng.choice(self.n_act, p=p))
