// TsunamiNet in the browser: a port of models/tsunaminet/tsunaminet.py. From the event's DART records it picks the input
// buoys, builds their 90-minute windows and Green's-function basis channels (GreensFunctions.event), solves the NNLS
// anchor (nnls_features), runs the context network and the normalizing flow (TsunamiNet.context, sample), and pushes
// posterior draws through the Green's functions to forecast held-out DARTs (theta_slip, wave, forecast). No DOM.
// Parity cases: site/public/instruments/tsunaminet/reference.json (models/tsunaminet/web/export_instrument.py).
import { conv1d, gelu_, linear, vgelu } from '../../lib/nn/ops.ts';
import type { Pack } from '../../lib/nn/pack.ts';
import type { Tensor } from '../../lib/nn/tensor.ts';

export interface TConst { NCOL: number; HALF: number; WIN0: number; WIN1: number; K: number; TA_MAX: number; MIN_COV: number; MIN_SCALE: number; MU_RIG: number; UNIT_AREA: number; W0: number }
export interface TMeta {
  conv: [number, number][]; n_flow: number; mu: number[]; sd: number[]; rung: string;
  widen: Record<string, number>; delay_frac: number; amp_gain: number; amp_model_sd: number; params: number; const: TConst;
}
export interface TSite { site: string; ta: number | null; cand: boolean; target: boolean; ll: [number, number] }
export interface TTarget { site: string; a: number; b: number; obs: number }
export interface TEvent {
  id: number; name: string; lon: number; lat: number; mw: number; interface: boolean; ffm_s100: number | null;
  frame: { chain: number; j: number; units: number[]; s0: number; dist_km: number };
  cols: { s: number; a: number; b: number }[]; col0: number; sites: TSite[]; recs: [number, number][]; targets: TTarget[];
}

const N = 1441, GW = 361;
const fr = Math.fround;

/** The event's slice of the Green's-function bank: mm of sea level per m of slip, by (site, unit source). */
export class Bank {
  private idx = new Map<string, number>();
  private cache = new Map<number, Float64Array>();
  private X: Pack<TEvent[]>;
  private e: number;
  private C: TConst;
  constructor(X: Pack<TEvent[]>, e: number, C: TConst) {
    this.X = X; this.e = e; this.C = C;
    X.meta[e].recs.forEach(([s, u], r) => this.idx.set(`${s}:${u}`, r));
  }
  has(site: number, u: number) { return this.idx.has(`${site}:${u}`); }
  /** GreensFunctions.series: the int8 window placed at arrival + W0 minutes on the 1441-minute grid. */
  series(site: number, u: number): Float64Array {
    const r = this.idx.get(`${site}:${u}`);
    if (r === undefined) return new Float64Array(N);
    let out = this.cache.get(r);
    if (out) return out;
    out = new Float64Array(N);
    const a = this.X.t[`ar${this.e}`].data[r];
    if (a >= 0) {
      const sc = this.X.t[`sc${this.e}`].data[r], q = this.X.t[`q${this.e}`].data, lo = a + this.C.W0;
      for (let i = 0; i < GW; i++) { const k = lo + i; if (k >= 0 && k < N) out[k] = ((q[r * GW + i] - 128) * sc) / 127.0; }
    }
    this.cache.set(r, out);
    return out;
  }
  arrival(site: number, units: number[]): number | null {
    let best: number | null = null;
    for (const u of units) {
      if (u < 0) continue;
      const r = this.idx.get(`${site}:${u}`);
      if (r === undefined) continue;
      const a = this.X.t[`ar${this.e}`].data[r];
      if (a >= 0 && (best === null || a < best)) best = a;
    }
    return best;
  }
}

export interface Record_ { eta: Float32Array; mask: Uint8Array }
export interface Ev { X: Float32Array; S: Float32Array; M: boolean[]; inputs: number[]; ta: number[]; passed: number[] }

export const centre = (ev: TEvent, C: TConst) => [ev.frame.units[C.HALF], ev.frame.units[C.NCOL + C.HALF]].filter((u) => u >= 0);

/** GreensFunctions.station_block, with numpy's float32 arithmetic (Math.fround at each step) so the NNLS sees the same numbers. */
function stationBlock(bank: Bank, site: number, units: number[], ta: number, rec: Record_, C: TConst) {
  const NW = C.WIN1 - C.WIN0, R = 2 * C.NCOL;
  const B = new Float32Array(R * NW);
  units.forEach((u, k) => {
    if (u < 0) return;
    const g = bank.series(site, u), i0 = ta + C.WIN0, off = Math.max(0, -i0);
    for (let t = Math.max(i0, 0), j = off; t < Math.min(i0 + NW, N); t++, j++) B[k * NW + j] = g[t];
  });
  let scale = 0;
  for (let i = 0; i < B.length; i++) scale = Math.max(scale, Math.abs(B[i]));
  const i0 = ta + C.WIN0, o = new Float32Array(NW), m = new Float32Array(NW);
  const lo = Math.max(i0, 0), hi = Math.min(i0 + NW, rec.eta.length);
  for (let t = lo; t < hi; t++) { m[t - i0] = rec.mask[t]; o[t - i0] = rec.eta[t] * rec.mask[t]; }
  let cov = 0;
  for (let i = 0; i < NW; i++) cov += m[i];
  cov /= NW;
  if (scale <= 0) return { x: null, s: null, cov, scale };
  const x = new Float32Array((2 + R) * NW);
  let omax = 0;
  for (let i = 0; i < NW; i++) { x[i] = fr(fr(fr(o[i] * 1000.0) / scale) / 10.0); x[NW + i] = m[i]; omax = Math.max(omax, Math.abs(o[i])); }
  for (let i = 0; i < R * NW; i++) x[2 * NW + i] = fr(B[i] / scale);
  const s = [fr(ta / 180.0), fr(Math.log10(scale) / 2.0), fr(Math.log10(fr(fr(fr(omax * 1000.0) / scale) + 1e-3)) / 2.0)];
  return { x, s, cov, scale };
}

/** GreensFunctions.event: up to K input DARTs by predicted arrival (only the first `kmax` are kept, the rest zero). */
export function event(bank: Bank, ev: TEvent, recs: (Record_ | null)[], C: TConst, kmax = C.K): Ev {
  const cen = centre(ev, C), NW = C.WIN1 - C.WIN0, D = (2 + 2 * C.NCOL) * NW;
  const cands: { ta: number; x: Float32Array; s: number[]; site: number }[] = [];
  ev.sites.forEach((si, site) => {
    const rec = recs[site];
    if (!rec || !si.cand) return;
    const ta = bank.arrival(site, cen);
    if (ta === null || ta > C.TA_MAX) return;
    const b = stationBlock(bank, site, ev.frame.units, ta, rec, C);
    if (b.x && b.cov >= C.MIN_COV && b.scale >= C.MIN_SCALE) cands.push({ ta, x: b.x, s: b.s!, site });
  });
  cands.sort((a, b) => a.ta - b.ta);   // stable, as Python's sort on the arrival
  const use = cands.slice(0, Math.min(C.K, kmax));
  const X = new Float32Array(C.K * D), S = new Float32Array(C.K * 3), M = Array(C.K).fill(false);
  use.forEach((c, k) => { X.set(c.x, k * D); S.set(c.s, k * 3); M[k] = true; });
  return { X, S, M, inputs: use.map((c) => c.site), ta: use.map((c) => c.ta), passed: cands.map((c) => c.site) };
}

/** Lawson-Hanson non-negative least squares (as scipy.optimize.nnls), Householder QR on the passive set, float64. */
export function nnls(A: Float64Array, m: number, n: number, b: Float64Array, maxiter = 500): { x: Float64Array; rnorm: number } {
  const x = new Float64Array(n), P = new Uint8Array(n);
  const resid = () => { const r = Float64Array.from(b); for (let i = 0; i < m; i++) { let s = 0; for (let j = 0; j < n; j++) s += A[i * n + j] * x[j]; r[i] -= s; } return r; };
  const grad = () => { const r = resid(), w = new Float64Array(n); for (let j = 0; j < n; j++) { let s = 0; for (let i = 0; i < m; i++) s += A[i * n + j] * r[i]; w[j] = s; } return w; };
  let anorm = 0;
  for (let i = 0; i < m * n; i++) anorm = Math.max(anorm, Math.abs(A[i]));
  const tol = 10 * 2.220446049250313e-16 * anorm * Math.max(m, n);
  const lsq = (): Float64Array => {   // least squares on the passive columns, zero elsewhere
    const cols = [...Array(n).keys()].filter((j) => P[j]), k = cols.length;
    const Q = new Float64Array(m * k), y = Float64Array.from(b);
    cols.forEach((j, c) => { for (let i = 0; i < m; i++) Q[i * k + c] = A[i * n + j]; });
    for (let c = 0; c < k; c++) {   // Householder on column c
      let nrm = 0;
      for (let i = c; i < m; i++) nrm += Q[i * k + c] ** 2;
      nrm = Math.sqrt(nrm);
      if (nrm === 0) continue;
      const alpha = Q[c * k + c] > 0 ? -nrm : nrm;
      const v = new Float64Array(m);
      v[c] = Q[c * k + c] - alpha;
      for (let i = c + 1; i < m; i++) v[i] = Q[i * k + c];
      let vv = 0;
      for (let i = c; i < m; i++) vv += v[i] * v[i];
      if (vv === 0) continue;
      for (let cc = c; cc < k; cc++) { let s = 0; for (let i = c; i < m; i++) s += v[i] * Q[i * k + cc]; s = (2 * s) / vv; for (let i = c; i < m; i++) Q[i * k + cc] -= s * v[i]; }
      let s = 0;
      for (let i = c; i < m; i++) s += v[i] * y[i];
      s = (2 * s) / vv;
      for (let i = c; i < m; i++) y[i] -= s * v[i];
    }
    const z = new Float64Array(n), zc = new Float64Array(k);
    for (let c = k - 1; c >= 0; c--) { let s = y[c]; for (let cc = c + 1; cc < k; cc++) s -= Q[c * k + cc] * zc[cc]; zc[c] = Q[c * k + c] !== 0 ? s / Q[c * k + c] : 0; }
    cols.forEach((j, c) => { z[j] = zc[c]; });
    return z;
  };
  let it = 0;
  for (;;) {
    const w = grad();
    let t = -1, wm = tol;
    for (let j = 0; j < n; j++) if (!P[j] && w[j] > wm) { wm = w[j]; t = j; }
    if (t < 0) break;
    P[t] = 1;
    for (;;) {
      if (++it > maxiter) throw new Error('nnls: maximum number of iterations reached');
      const z = lsq();
      let ok = true;
      for (let j = 0; j < n; j++) if (P[j] && z[j] <= 0) ok = false;
      if (ok) { x.set(z); break; }
      let a = Infinity;
      for (let j = 0; j < n; j++) if (P[j] && z[j] <= 0) a = Math.min(a, x[j] / (x[j] - z[j]));
      for (let j = 0; j < n; j++) { x[j] += a * (z[j] - x[j]); if (P[j] && Math.abs(x[j]) <= tol) { P[j] = 0; x[j] = 0; } }
    }
  }
  const r = resid();
  let rn = 0;
  for (let i = 0; i < m; i++) rn += r[i] * r[i];
  return { x, rnorm: Math.sqrt(rn) };
}

/** nnls_features: the SIFT-style NNLS on the input windows -> 23 features (the physics anchor). */
export function nnlsFeatures(X: Float32Array, M: boolean[], C: TConst): Float64Array {
  const NW = C.WIN1 - C.WIN0, R = 2 * C.NCOL, D = (2 + R) * NW;
  const rows: number[][] = [], bs: number[] = [];
  M.forEach((on, k) => {
    if (!on) return;
    const o = k * D;
    for (let t = 0; t < NW; t++) {
      if (!(X[o + NW + t] > 0)) continue;
      const row = new Array(R);
      for (let u = 0; u < R; u++) row[u] = X[o + (2 + u) * NW + t];
      rows.push(row); bs.push(X[o + t] * 10.0);
    }
  });
  const out = new Float64Array(23);
  if (!rows.length) return out;
  const m = rows.length, A = new Float64Array(m * R), b = Float64Array.from(bs);
  rows.forEach((r, i) => A.set(r, i * R));
  const { x: s, rnorm } = nnls(A, m, R, b);
  const tot = s.reduce((a, v) => a + v, 0);
  if (tot <= 0) { out[0] = -1.5; out[3] = 1.0; out[4] = -1.0; return out; }
  let cen = 0, deep = 0, bn = 0;
  for (let i = 0; i < R; i++) { cen += ((i % C.NCOL) - C.HALF) * s[i]; if (i >= C.NCOL) deep += s[i]; }
  for (const v of b) bn += v * v;
  out[0] = (Math.log10(C.MU_RIG * C.UNIT_AREA * tot) - 9.1) / 1.5 - 8.3;
  out[1] = cen / tot; out[2] = deep / tot; out[3] = rnorm / (Math.sqrt(bn) + 1e-9); out[4] = Math.log10(tot + 0.1);
  for (let i = 0; i < R; i++) out[5 + i] = s[i] / tot;
  return out;
}

/** TsunamiNet.context: per-station CNN, masked mean/max over stations, the count, the NNLS anchor -> 128 numbers. */
export function context(W: Pack<TMeta>, ev: Ev): Float32Array {
  const t = W.t, m = W.meta, C = m.const, NW = C.WIN1 - C.WIN0, D = (2 + 2 * C.NCOL) * NW;
  const E: Float32Array[] = [];
  ev.M.forEach((on, k) => {
    if (!on) return;
    let h: Tensor = { data: ev.X.slice(k * D, (k + 1) * D), shape: [2 + 2 * C.NCOL, NW] };
    m.conv.forEach(([stride, pad], i) => { h = gelu_(conv1d(h, t[`c${i}w`], t[`c${i}b`], stride, pad)); });
    const [Ch, L] = h.shape, f = new Float32Array(2 * Ch + 3);
    for (let c = 0; c < Ch; c++) { let s = 0, mx = -Infinity; for (let l = 0; l < L; l++) { const v = h.data[c * L + l]; s += v; if (v > mx) mx = v; } f[c] = s / L; f[Ch + c] = mx; }
    f.set(ev.S.subarray(k * 3, k * 3 + 3), 2 * Ch);
    E.push(linear(vgelu(linear(f, t.st0w, t.st0b)), t.st1w, t.st1b));
  });
  const Dd = t.st1w.shape[0], n = E.length;
  const c = new Float32Array(t.ctx0w.shape[1]);
  for (let d = 0; d < Dd; d++) { let s = 0, mx = -Infinity; for (const e of E) { s += e[d]; if (e[d] > mx) mx = e[d]; } c[d] = s / Math.max(n, 1); c[Dd + d] = mx; }
  c[2 * Dd] = n / C.K;
  if (c.length > 2 * Dd + 1) c.set(nnlsFeatures(ev.X, ev.M, C), 2 * Dd + 1);
  return linear(vgelu(linear(c, t.ctx0w, t.ctx0b)), t.ctx1w, t.ctx1b);
}

/** TsunamiNet.sample: push normal draws z (n x 4) through the flow -> (n x 4) of Mw, centroid [100 km], deep fraction, log10 L. */
export function sample(W: Pack<TMeta>, c: Float32Array, z0: Float32Array): Float32Array {
  const t = W.t, m = W.meta, n = z0.length / 4;
  const z = Float32Array.from(z0);
  for (let f = m.n_flow - 1; f >= 0; f--) {
    const mk = t[`f${f}m`].data, w0 = t[`f${f}w0`], H = w0.shape[0], I = w0.shape[1];
    // the context part of the first layer is the same for every draw
    const base = new Float64Array(H);
    for (let o = 0; o < H; o++) { let s = t[`f${f}b0`].data[o]; for (let i = 4; i < I; i++) s += w0.data[o * I + i] * c[i - 4]; base[o] = s; }
    const h0 = new Float32Array(H);
    for (let r = 0; r < n; r++) {
      for (let o = 0; o < H; o++) { let s = base[o]; for (let i = 0; i < 4; i++) s += w0.data[o * I + i] * z[r * 4 + i] * mk[i]; h0[o] = s; }
      vgelu(h0);
      const h1 = vgelu(linear(h0, t[`f${f}w1`], t[`f${f}b1`]));
      const o8 = linear(h1, t[`f${f}w2`], t[`f${f}b2`]);
      for (let j = 0; j < 4; j++) {
        if (mk[j]) continue;
        const s = 2.5 * Math.tanh(o8[j] / 2.5);
        z[r * 4 + j] = (z[r * 4 + j] - o8[4 + j]) * Math.exp(-s);
      }
    }
  }
  for (let r = 0; r < n; r++) for (let j = 0; j < 4; j++) z[r * 4 + j] = z[r * 4 + j] * m.sd[j] + m.mu[j];
  return z;
}

/** numpy's percentile (linear interpolation) of a sorted array. */
export function pct(sorted: ArrayLike<number>, q: number): number {
  const x = (q / 100) * (sorted.length - 1), i = Math.floor(x), f = x - i;
  return i + 1 < sorted.length ? sorted[i] + f * (sorted[i + 1] - sorted[i]) : sorted[i];
}

export interface Posterior { mw: number; mw68: [number, number]; mw90: [number, number]; centroid_km: number; centroid_km68: [number, number]; deep_fraction: number; length_km: number; samples: Float32Array }

/** TsunamiNet.posterior's summary: medians and the dev-widened 68 % / 90 % ranges. */
export function summarise(W: Pack<TMeta>, P: Float32Array): Posterior {
  const n = P.length / 4, wf = W.meta.widen;
  const col = (k: number) => Float64Array.from({ length: n }, (_, r) => P[r * 4 + k]).sort();
  const cols = [0, 1, 2, 3].map(col), med = cols.map((s) => pct(s, 50));
  const rng = (k: number, q: number): [number, number] => {
    const lo = pct(cols[k], 50 - q / 2), hi = pct(cols[k], 50 + q / 2), f = wf[String(k)] ?? 1;
    return [med[k] - f * (med[k] - lo), med[k] + f * (hi - med[k])];
  };
  const c68 = rng(1, 68);
  return { mw: med[0], mw68: rng(0, 68), mw90: rng(0, 90), centroid_km: 100 * med[1], centroid_km68: [100 * c68[0], 100 * c68[1]],
    deep_fraction: Math.min(1, Math.max(0, med[2])), length_km: 10 ** med[3], samples: P };
}

/** GreensFunctions.theta_slip: a source (Mw, centroid, deep fraction, length) -> unit sources and slips (m). */
export function thetaSlip(ev: TEvent, th: ArrayLike<number>, C: TConst): { units: number[]; slips: number[] } {
  const mw = th[0], sc = th[1] * 100, fd = Math.min(1, Math.max(0, th[2])), L = 10 ** th[3];
  const s = ev.cols.map((c) => c.s - ev.frame.s0);
  const xs = Array.from({ length: 48 }, (_, i) => sc - L / 2 + (i * L) / 47);
  const w = xs.map((_, i) => Math.max(0, Math.sin((Math.PI * (xs[i] - xs[0])) / L)) ** 0.7 + 1e-3);
  const colw = s.map((sk) => { let a = 0; xs.forEach((x, i) => { if (x >= sk - 50 && x < sk + 50) a += w[i]; }); return a; });
  let tot = colw.reduce((a, v) => a + v, 0);
  if (tot <= 0) { let k = 0; s.forEach((sk, i) => { if (Math.abs(sk - sc) < Math.abs(s[k] - sc)) k = i; }); colw[k] = 1; tot = 1; }
  const units: number[] = [], mom: number[] = [];
  colw.forEach((v, jj) => { const cw = v / tot; if (cw > 1e-4) { units.push(ev.cols[jj].b, ev.cols[jj].a); mom.push(cw * (1 - fd), cw * fd); } });
  const ms = mom.reduce((a, v) => a + v, 0), m0 = 10 ** (1.5 * mw + 9.1);
  return { units, slips: mom.map((v) => ((v / ms) * m0) / (C.MU_RIG * C.UNIT_AREA)) };
}

/** GreensFunctions.wave: sea level (m) at a site for a slip pattern, delayed by `delay` minutes (linear interpolation). */
export function wave(bank: Bank, site: number, units: number[], slips: number[], delay = 0): Float64Array {
  const w = new Float64Array(N);
  units.forEach((u, k) => { const g = bank.series(site, u), s = slips[k]; for (let i = 0; i < N; i++) w[i] += s * g[i]; });
  for (let i = 0; i < N; i++) w[i] /= 1000.0;
  if (!delay) return w;
  const o = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const x = i - delay;
    if (x < 0) continue;
    const j = Math.floor(x), f = x - j;
    o[i] = j + 1 < N ? w[j] * (1 - f) + w[j + 1] * f : w[N - 1];
  }
  return o;
}

/** log10 of the calibrated peak |sea level| (m) at a site in minutes [a, b] (observed minutes only), per draw. */
export function peaks(W: Pack<TMeta>, bank: Bank, ev: TEvent, draws: Float32Array, site: number, a: number, b: number, mask: ArrayLike<number>): number[] {
  const C = W.meta.const, ta = bank.arrival(site, centre(ev, C)) ?? 0, out: number[] = [];
  for (let r = 0; r < draws.length / 4; r++) {
    const { units, slips } = thetaSlip(ev, draws.subarray(r * 4, r * 4 + 4), C);
    const w = wave(bank, site, units, slips, ta * W.meta.delay_frac);
    let mx = 0;
    for (let i = a; i <= b; i++) if (mask[i]) mx = Math.max(mx, Math.abs(w[i]));
    out.push(Math.log10(Math.max(W.meta.amp_gain * mx, 1e-6)));
  }
  return out;
}

/** GreensFunctions.forecast: median and 68 % range of the peak (m), from n_use draws spread through the posterior. */
export function forecast(W: Pack<TMeta>, bank: Bank, ev: TEvent, P: Float32Array, site: number, a: number, b: number, mask: ArrayLike<number>, nUse = 100) {
  const n = P.length / 4, pick = new Float32Array(nUse * 4);
  for (let k = 0; k < nUse; k++) { const r = Math.floor((k * (n - 1)) / (nUse - 1)); pick.set(P.subarray(r * 4, r * 4 + 4), k * 4); }
  const lg = peaks(W, bank, ev, pick, site, a, b, mask);
  const sorted = Float64Array.from(lg).sort(), m = pct(sorted, 50);
  const mean = lg.reduce((s, v) => s + v, 0) / lg.length, sd0 = Math.sqrt(lg.reduce((s, v) => s + (v - mean) ** 2, 0) / lg.length);
  const sd = Math.sqrt((W.meta.widen.amp * sd0) ** 2 + W.meta.amp_model_sd ** 2);
  return { median: 10 ** m, lo68: 10 ** (m - sd), hi68: 10 ** (m + sd) };
}

/** The site's records as the instrument changes them: scaled in amplitude, observed only until `tObs` minutes. */
export function records(X: Pack<TEvent[]>, e: number, amp = 1, tObs = Infinity): Record_[] {
  const eta = X.t[`eta${e}`].data, mask = X.t[`mask${e}`].data, ns = X.meta[e].sites.length;
  return Array.from({ length: ns }, (_, s) => {
    const r = { eta: new Float32Array(N), mask: new Uint8Array(N) };
    for (let i = 0; i < N; i++) { r.eta[i] = fr(eta[s * N + i] * amp); r.mask[i] = i <= tObs ? mask[s * N + i] : 0; }
    return r;
  });
}
