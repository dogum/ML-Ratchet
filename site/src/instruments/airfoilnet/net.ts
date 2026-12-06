// AirfoilNet in the browser: a line-for-line port of models/airfoilnet/airfoilnet.py — the CST shape, the 50 shape and
// Reynolds-number features, three SiLU MLPs and their mixture (mean, and spread = members' own sigma plus their
// disagreement), with the dev-fitted widening. No DOM. Parity cases: site/public/instruments/airfoilnet/reference.json.
import { linear } from '../../lib/nn/ops.ts';
import type { Pack } from '../../lib/nn/pack.ts';

export interface AMeta { arch: string; anchor: boolean; n_members: number; widen: number[]; out_scale: number[]; params: number }
export interface AExample {
  airfoil: string; family: string; stratum: string; Re: number; p: number[]; cst_rms: number;
  lift: (number | null)[][]; drag: number[][]; source: string; coords_source: string;
}

const N_W = 8;
/** 24 sensor stations, cosine-spaced (XS in airfoilnet.py). */
export const XS = Array.from({ length: 24 }, (_, i) => 0.5 * (1 - Math.cos((Math.PI * (i + 1)) / 25)));
const COMB = [1, 7, 21, 35, 35, 21, 7, 1];

/** Kulfan CST surfaces at x (cst_eval): upper and lower y. */
export function cst(p: ArrayLike<number>, x: number): [number, number] {
  const n = N_W - 1, C = Math.sqrt(Math.max(x, 0)) * (1 - x);
  let bu = 0, bl = 0;
  for (let i = 0; i <= n; i++) { const b = C * COMB[i] * x ** i * (1 - x) ** (n - i); bu += b * p[i]; bl += b * p[N_W + i]; }
  const le = Math.sqrt(Math.max(x, 0)) * (1 - x) ** (n + 0.5);
  return [bu + p[2 * N_W] * le + (x * p[2 * N_W + 1]) / 2, bl + p[2 * N_W] * le - (x * p[2 * N_W + 1]) / 2];
}

/** Scale the shape's thickness and camber (the instrument's shape controls; the exporter's reshape()). */
export function reshape(p: ArrayLike<number>, thick = 1, camber = 1): number[] {
  const q = new Array(2 * N_W + 2);
  for (let i = 0; i < N_W; i++) {
    const c = (p[i] + p[N_W + i]) / 2, t = (p[i] - p[N_W + i]) / 2;
    q[i] = camber * c + thick * t; q[N_W + i] = camber * c - thick * t;
  }
  q[2 * N_W] = camber * p[2 * N_W]; q[2 * N_W + 1] = thick * p[2 * N_W + 1];
  return q;
}

/** features(): thickness/0.12 and camber/0.04 at 24 stations, (log10 Re - 5)/0.6, tmax/0.12. */
export function features(p: ArrayLike<number>, Re: number): Float64Array {
  const f = new Float64Array(50);
  let tmax = -Infinity;
  XS.forEach((x, i) => {
    const [yu, yl] = cst(p, x);
    const t = yu - yl;
    f[i] = t / 0.12; f[24 + i] = (0.5 * (yu + yl)) / 0.04;
    tmax = Math.max(tmax, t);
  });
  f[48] = (Math.log10(Re) - 5) / 0.6; f[49] = tmax / 0.12;
  return f;
}

const silu = (v: Float32Array) => { for (let i = 0; i < v.length; i++) v[i] = v[i] / (1 + Math.exp(-v[i])); return v; };

/** Raw ensemble at one angle: mixture mean [Cl, ln Cd, Cm] and spread (before the dev widening). */
export function forward(W: Pack<AMeta>, F: ArrayLike<number>, alpha: number): { mu: number[]; sd: number[] } {
  const m = W.meta, t = W.t, S = m.out_scale;
  if (m.arch !== 'mlp' || m.anchor) throw new Error('airfoilnet: this port runs the released MLP rung without the thin-airfoil anchor');
  const r = (alpha * Math.PI) / 180;
  const x0 = new Float32Array(53);
  x0.set(F as ArrayLike<number>); x0[50] = alpha / 10; x0[51] = Math.sin(2 * r); x0[52] = Math.cos(r);
  const anc = [0, Math.log(0.01), 0];
  const mus: number[][] = [], vars: number[][] = [];
  for (let k = 0; k < m.n_members; k++) {
    let z: Float32Array = x0;
    for (let i = 0; t[`m${k}/net.${i}.w`]; i++) {
      z = linear(z, t[`m${k}/net.${i}.w`], t[`m${k}/net.${i}.b`]);
      if (t[`m${k}/net.${i + 1}.w`]) silu(z);
    }
    mus.push([0, 1, 2].map((j) => z[j] * S[j] + anc[j]));
    vars.push([0, 1, 2].map((j) => Math.exp(2 * (Math.min(3, Math.max(-7, z[3 + j])) + Math.log(S[j])))));
  }
  const n = m.n_members, mu = [0, 1, 2].map((j) => mus.reduce((s, q) => s + q[j], 0) / n);
  const sd = [0, 1, 2].map((j) => Math.sqrt(vars.reduce((s, q) => s + q[j], 0) / n + mus.reduce((s, q) => s + (q[j] - mu[j]) ** 2, 0) / n));
  return { mu, sd };
}

export interface Polar { alpha: number[]; cl: number[]; cd: number[]; cm: number[]; cl_sd: number[]; lncd_sd: number[]; cm_sd: number[]; clmax: number; alpha_stall: number }

/** polar(): the alpha sweep -6..20 deg in 0.25 deg steps with the dev-widened 68 % bars; Cl max and the stall angle. */
export function polar(W: Pack<AMeta>, p: ArrayLike<number>, Re: number, alphas?: number[]): Polar {
  const A = alphas ?? Array.from({ length: 105 }, (_, i) => -6 + 0.25 * i);
  const F = features(p, Re), w = W.meta.widen;
  const out: Polar = { alpha: A, cl: [], cd: [], cm: [], cl_sd: [], lncd_sd: [], cm_sd: [], clmax: -Infinity, alpha_stall: NaN };
  for (const a of A) {
    const { mu, sd } = forward(W, F, a);
    out.cl.push(mu[0]); out.cd.push(Math.exp(mu[1])); out.cm.push(mu[2]);
    out.cl_sd.push(sd[0] * w[0]); out.lncd_sd.push(sd[1] * w[1]); out.cm_sd.push(sd[2] * w[2]);
    if (mu[0] > out.clmax) { out.clmax = mu[0]; out.alpha_stall = a; }
  }
  return out;
}
