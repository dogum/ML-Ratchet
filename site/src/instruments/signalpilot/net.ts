// SignalPilot's network in the browser: a port of models/signalpilot/signalpilot.py (PufferLib 5.0's default recurrent
// policy, r6's weights). No DOM.
//   obs (137) -> linear encoder (128, no bias) -> MinGRU layer x 2 (128) -> linear decoder (7, no bias)
// The decoder's first 6 outputs are the action logits, the last the value. Each MinGRU layer projects its input to
// 3 x 128 (no bias): candidate c, gate z, highway r; then
//   h~ = c + 0.5 if c >= 0 else sigmoid(c);  state' = state + sigmoid(z) (h~ - state);  out = sigmoid(r) state' + (1 - sigmoid(r)) input
// numpy runs it in float32. Here each element-wise operation is rounded to float32 as numpy's is (Math.fround of an
// exact double result), so they agree exactly; the matrix-vector products sum in double and round once, where numpy's
// BLAS sums in float32 in its own order, and exp may differ in its last bit: that is the whole difference (about 1e-7).
import type { Pack } from '../../lib/nn/pack.ts';

export interface WMeta {
  model: string; rung: string; layers: number; hidden: number; obs_size: number; n_actions: number; n_weights: number;
  ships: 'argmax' | 'sample'; obs_names: string[]; actions: string[]; stages: string[]; dtype: string;
  pufferlib_commit: string; trained_steps: number;
}

export interface Net { enc: Float32Array; dec: Float32Array; gru: Float32Array[]; H: number; nIn: number; nAct: number; meta: WMeta }

export function loadNet(P: Pack<WMeta>): Net {
  const m = P.meta;
  const gru = Array.from({ length: m.layers }, (_, l) => P.t[`mingru${l}`].data);
  return { enc: P.t.encoder.data, dec: P.t.decoder.data, gru, H: m.hidden, nIn: m.obs_size, nAct: m.n_actions, meta: m };
}

const f = Math.fround;
/** numpy's float32 sigmoid, operation by operation: exp, 1 + e and 1 / d each rounded to float32 */
const sig = (x: number) => f(1 / f(1 + f(Math.exp(-x))));

/** y = W x, W row-major [rows x cols], each row summed in double and rounded to float32 once. */
function matvec(W: Float32Array, x: Float32Array, rows: number, cols: number, y: Float32Array) {
  for (let r = 0; r < rows; r++) {
    let s = 0;
    const o = r * cols;
    for (let c = 0; c < cols; c++) s += W[o + c] * x[c];
    y[r] = s;
  }
}

/** The recurrent policy: call reset() at the start of a run, then forward() or act() once a second. */
export class Policy {
  readonly net: Net;
  state: Float32Array[];
  private x: Float32Array;
  private c: Float32Array;
  private y: Float32Array;
  constructor(net: Net) {
    this.net = net;
    this.state = net.gru.map(() => new Float32Array(net.H));
    this.x = new Float32Array(net.H);
    this.c = new Float32Array(3 * net.H);
    this.y = new Float32Array(net.nAct + 1);
  }
  reset() { for (const s of this.state) s.fill(0); }
  /** One second: the 6 action logits and the value. Advances the recurrent state. */
  forward(obs: ArrayLike<number>): { logits: Float32Array; value: number } {
    const { enc, dec, gru, H, nIn, nAct } = this.net;
    const o = obs instanceof Float32Array ? obs : Float32Array.from(obs);
    const x = this.x, c = this.c;
    matvec(enc, o, H, nIn, x);
    for (let l = 0; l < gru.length; l++) {
      matvec(gru[l], x, 3 * H, H, c);
      const s = this.state[l];
      for (let i = 0; i < H; i++) {
        const cand = c[i];
        const ht = cand >= 0 ? f(cand + 0.5) : sig(cand);
        const out = f(s[i] + f(sig(c[H + i]) * f(ht - s[i])));
        const g = sig(c[2 * H + i]);
        s[i] = out;
        x[i] = f(f(g * out) + f(f(1 - g) * x[i]));
      }
    }
    matvec(dec, x, nAct + 1, H, this.y);
    return { logits: this.y.slice(0, nAct), value: this.y[nAct] };
  }
  /** The most likely allowed action (what ships): 0 hold, k ask for stage k - 1. */
  act(obs: ArrayLike<number>, mask: ArrayLike<number>): { action: number; logits: Float32Array; value: number } {
    const r = this.forward(obs);
    let best = 0, bv = -Infinity;
    for (let k = 0; k < r.logits.length; k++) if (mask[k] && r.logits[k] > bv) { bv = r.logits[k]; best = k; }
    return { action: best, ...r };
  }
}

/** Masked softmax (the policy's probabilities over the allowed actions). */
export function probabilities(logits: ArrayLike<number>, mask: ArrayLike<number>): number[] {
  let mx = -Infinity;
  for (let k = 0; k < logits.length; k++) if (mask[k]) mx = Math.max(mx, logits[k]);
  const p = Array.from(logits, (v, k) => (mask[k] ? Math.exp(v - mx) : 0));
  const s = p.reduce((a, b) => a + b, 0);
  return p.map((v) => v / s);
}
