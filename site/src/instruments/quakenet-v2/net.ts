// QuakeNet v2 in the browser: a port of models/quakenet-v2/quakenet2.py. QuakeNet v1.2 reads every station (its network
// is QuakeNet's own port, ../quakenet/net.ts, on v2's copy of the weights); the readings are combined classically into
// an anchor (least squares on the sphere, inverse-variance Mw and depth, origin time from ak135 P times); a graph network
// over the stations corrects the anchor and gives the error bars. No DOM.
// Parity cases: site/public/instruments/quakenet-v2/reference.json (models/quakenet-v2/web/export_instrument.py).
import { erf } from '../../lib/nn/ops.ts';
import type { Pack } from '../../lib/nn/pack.ts';
import type { Tensor } from '../../lib/nn/tensor.ts';
import { forward as v12forward, type QMeta } from '../quakenet/net.ts';

export interface GMeta {
  rounds: number; h: number; use_emb: boolean; use_cc: boolean; use_time: boolean; params: number;
  sigma_factor: { epi: number; z: number; mw: number; t0: number }; chi2_68: number;
  v12_factor: { mw: number; dist: number; logz: number; baz: number };
}
export interface QStation { code: string; lat: number; lon: number; t_start: number; pick: number; ls: number; peak: number; dist: number }
export interface QEvent { id: string; place: string; time: number; lat: number; lon: number; depth: number; mw: number; magType: string; stations: QStation[] }
export interface Readings { mw: number; mw_sig: number; dist: number; dist_sig: number; logz: number; logz_sig: number; baz: number; kappa: number }
export interface Read { R: Readings; ls: number; peak: number; raw: Float32Array }

const R2D = 180 / Math.PI, D2R = Math.PI / 180;
export const KM = (Math.PI * 6371.0) / 180;
export const L = 2460;

// ---------------------------------------------------------------- geometry and ak135 travel times
export function gcDist(lat1: number, lon1: number, lat2: number, lon2: number) {
  const a = lat1 * D2R, b = lat2 * D2R, dl = (lon2 - lon1) * D2R;
  const c = Math.sin(a) * Math.sin(b) + Math.cos(a) * Math.cos(b) * Math.cos(dl);
  const s = Math.hypot(Math.cos(b) * Math.sin(dl), Math.cos(a) * Math.sin(b) - Math.sin(a) * Math.cos(b) * Math.cos(dl));
  return Math.atan2(s, c) * R2D;
}
const mod = (a: number, n: number) => ((a % n) + n) % n;
export function azimuth(lat1: number, lon1: number, lat2: number, lon2: number) {
  const a = lat1 * D2R, b = lat2 * D2R, dl = (lon2 - lon1) * D2R;
  return mod(Math.atan2(Math.sin(dl) * Math.cos(b), Math.cos(a) * Math.sin(b) - Math.sin(a) * Math.cos(b) * Math.cos(dl)) * R2D, 360);
}
export function destination(lat: number, lon: number, az: number, d: number): [number, number] {
  const a = lat * D2R, l = lon * D2R, t = az * D2R, dd = d * D2R;
  const b = Math.asin(Math.sin(a) * Math.cos(dd) + Math.cos(a) * Math.sin(dd) * Math.cos(t));
  const l2 = l + Math.atan2(Math.sin(t) * Math.sin(dd) * Math.cos(a), Math.cos(dd) - Math.sin(a) * Math.sin(b));
  return [b * R2D, mod(l2 * R2D + 180, 360) - 180];
}
export const angdiff = (a: number, b: number) => mod(a - b + 180, 360) - 180;

export interface TT { dep: Float32Array; P: Float32Array; nd: number }
export const ttTable = (p: Pack): TT => ({ dep: p.t.depths.data, P: p.t.P.data, nd: p.t.P.shape[1] });
/** ak135 P time (s), bilinear in distance (0.25 deg steps) and depth, as tt() in quakenet2.py. */
export function ttP(T: TT, dist: number, depth: number) {
  const d = Math.min(Math.max(dist, 0), 100), z = Math.min(Math.max(depth, 2), 700), D = T.dep, nd = T.nd;
  const fj = d / 0.25, j = Math.min(Math.max(Math.floor(fj), 0), nd - 2), wj = fj - j;
  let s = 0;
  while (s < D.length && D[s] < z) s++;   // np.searchsorted(depths, z)
  const i = Math.min(Math.max(s - 1, 0), D.length - 2), wi = (z - D[i]) / (D[i + 1] - D[i]);
  const P = (r: number, c: number) => T.P[r * nd + c];
  return (P(i, j) * (1 - wj) + P(i, j + 1) * wj) * (1 - wi) + (P(i + 1, j) * (1 - wj) + P(i + 1, j + 1) * wj) * wi;
}
const slowness = (T: TT, d: number, z: number) => (ttP(T, d + 0.25, z) - ttP(T, d - 0.25, z)) / 0.5;

// ---------------------------------------------------------------- QuakeNet v1.2 per station
/** v1.2's raw outputs on one window and the readings v2 takes from them (read_station: no widening factors). */
export function readStation(S: Pack<QMeta>, x: Tensor, ls: number, peak: number): Read {
  const o = v12forward(S, x, [(ls + 6) / 2, Math.log10(Math.max(peak, 1))]);
  const { mu_y: mu, sd_y: sd } = S.meta;
  const sg = (k: number) => Math.exp(Math.min(3, Math.max(-6, o[3 + k]))) * sd[k];
  return {
    R: { mw: o[0] * sd[0] + mu[0], mw_sig: sg(0), dist: o[1] * sd[1] + mu[1], dist_sig: sg(1), logz: o[2] * sd[2] + mu[2], logz_sig: sg(2),
      baz: mod(Math.atan2(o[6], o[7]) * R2D, 360), kappa: Math.hypot(o[6], o[7]) },
    ls, peak, raw: o,
  };
}

// ---------------------------------------------------------------- the classical combination (the anchor)
/** Levenberg-Marquardt on (lat, lon) with a forward-difference Jacobian, run to tight convergence
 *  (scipy's least_squares(method='lm') converges to the same minimum from the same start). */
function lm(res: (p: number[]) => number[], x0: number[], maxIter = 200) {
  let x = [...x0], r = res(x), cost = 0.5 * r.reduce((s, v) => s + v * v, 0), lam = 1e-3;
  for (let it = 0; it < maxIter; it++) {
    const J = r.map(() => [0, 0]);
    for (let k = 0; k < 2; k++) {
      const h = 1.4901161193847656e-8 * Math.max(Math.abs(x[k]), 1), q = [...x];
      q[k] += h;
      const dx = q[k] - x[k];
      res(q).forEach((v, m) => { J[m][k] = (v - r[m]) / dx; });
    }
    let a = 0, b = 0, d = 0, g0 = 0, g1 = 0;
    J.forEach((j, m) => { a += j[0] * j[0]; b += j[0] * j[1]; d += j[1] * j[1]; g0 += j[0] * r[m]; g1 += j[1] * r[m]; });
    let moved = false, small = false;
    for (let t = 0; t < 30; t++) {
      const A = a + lam * a, D = d + lam * d, det = A * D - b * b;
      if (!(det > 0)) { lam *= 10; continue; }
      const s0 = -(D * g0 - b * g1) / det, s1 = -(A * g1 - b * g0) / det, q = [x[0] + s0, x[1] + s1];
      const rq = res(q), cq = 0.5 * rq.reduce((s, v) => s + v * v, 0);
      if (cq <= cost) {
        small = Math.abs(s0) <= 1e-12 * (Math.abs(x[0]) + 1e-9) && Math.abs(s1) <= 1e-12 * (Math.abs(x[1]) + 1e-9);
        const done = small || cost - cq <= 1e-16 * cost;
        x = q; r = rq; cost = cq; lam = Math.max(lam / 10, 1e-12); moved = true;
        if (done) small = true;
        break;
      }
      lam *= 10;
    }
    if (!moved || small) break;
  }
  return { x, cost };
}

export interface Anchor { lat: number; lon: number; mw: number; mw_sig: number; logz: number; logz_sig: number; depth: number; t0: number }

/** combine_v12: v1.2's readings combined classically. tp: P pick times (s) relative to the earliest. */
export function combine(T: TT, F: GMeta['v12_factor'], slat: number[], slon: number[], R: Readings[], tp: number[]): Anchor {
  const K = R.length;
  const sd = R.map((r) => r.dist_sig * F.dist);
  const sb = R.map((r) => Math.max(R2D * (1 / Math.sqrt(Math.max(r.kappa, 1e-3))) * F.baz, 0.5));
  const res = (p: number[]) => [
    ...R.map((r, i) => (gcDist(p[0], p[1], slat[i], slon[i]) - r.dist) / sd[i]),
    ...R.map((r, i) => angdiff(azimuth(slat[i], slon[i], p[0], p[1]), r.baz) / sb[i]),
  ];
  const c0 = R.map((r, i) => destination(slat[i], slon[i], r.baz, r.dist));
  let ux = 0, uy = 0, uz = 0;
  c0.forEach(([la, lo], i) => { const w = 1 / (sd[i] * sb[i]), a = la * D2R, l = lo * D2R; ux += w * Math.cos(a) * Math.cos(l); uy += w * Math.cos(a) * Math.sin(l); uz += w * Math.sin(a); });
  const n = Math.hypot(ux, uy, uz);
  const starts: number[][] = [...c0, [Math.asin(uz / n) * R2D, Math.atan2(uy, ux) * R2D]];
  const cost = starts.map((s) => res(s).reduce((a, v) => a + v * v, 0));
  const order = cost.map((c, i) => [c, i]).sort((p, q) => p[0] - q[0]).slice(0, 2).map((p) => p[1]);
  let best: { x: number[]; cost: number } | null = null;
  for (const i of order) { const r = lm(res, starts[i]); if (!best || r.cost < best.cost) best = r; }
  const lat = Math.min(Math.max(best!.x[0], -90), 90), lon = mod(best!.x[1] + 180, 360) - 180;
  let wm = 0, sm = 0, wz = 0, sz = 0;
  R.forEach((r) => { const a = 1 / (r.mw_sig * F.mw) ** 2, b = 1 / (r.logz_sig * F.logz) ** 2; wm += a; sm += a * r.mw; wz += b; sz += b * r.logz; });
  const lz = sz / wz;
  let t0 = 0;
  for (let i = 0; i < K; i++) t0 += tp[i] - ttP(T, gcDist(lat, lon, slat[i], slon[i]), 10 ** lz);
  return { lat, lon, mw: sm / wm, mw_sig: 1 / Math.sqrt(wm), logz: lz, logz_sig: 1 / Math.sqrt(wz), depth: 10 ** lz, t0: t0 / K };
}

// ---------------------------------------------------------------- the graph network
/** features(): node (K, 16) and edge (K, K, 6) features in the anchor's frame, and the anchor's origin time. */
export function features(T: TT, m: GMeta, slat: number[], slon: number[], rd: Read[], tp: number[], A: Anchor) {
  const K = rd.length, zA = 10 ** A.logz, f32 = Math.fround;
  const dA = slat.map((la, i) => gcDist(A.lat, A.lon, la, slon[i]));
  const azA = slat.map((la, i) => azimuth(A.lat, A.lon, la, slon[i]) * D2R);
  const base = tp.map((t, i) => t - ttP(T, dA[i], zA)), t0 = base.reduce((s, v) => s + v, 0) / K;
  const r = base.map((b) => (m.use_time ? Math.min(Math.max((b - t0) / 10, -10), 10) : 0));
  const xn = new Float32Array(K * 16), xe = new Float32Array(K * K * 6);
  const fin = (v: number) => (Number.isFinite(v) ? v : 0);
  rd.forEach(({ R, ls, peak }, i) => {
    const toA = azimuth(slat[i], slon[i], A.lat, A.lon), sb = R2D * (1 / Math.sqrt(Math.max(R.kappa, 1e-3)));
    const p = m.use_time ? slowness(T, dA[i], zA) / 10 : 0;
    [(R.dist - dA[i]) / 10, Math.log(R.dist_sig), angdiff(R.baz, toA) / 30, Math.log(sb), R.mw - A.mw, Math.log(R.mw_sig), R.logz - A.logz,
      Math.log(R.logz_sig), (ls + 6) / 2, Math.log10(Math.max(peak, 1)), dA[i] / 90, Math.sin(azA[i]), Math.cos(azA[i]), r[i], p, K / 10]
      .forEach((v, k) => { xn[i * 16 + k] = f32(fin(v)); });
  });
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
    const daz = azA[j] - azA[i], o = (i * K + j) * 6;
    [r[j] - r[i], gcDist(slat[i], slon[i], slat[j], slon[j]) / 90, Math.sin(daz), Math.cos(daz), (dA[j] - dA[i]) / 30, 0].forEach((v, k) => { xe[o + k] = f32(fin(v)); });
  }
  return { xn, xe, t0 };
}

/** rows x in -> rows x out through an MLP of n layers (GELU between), PyTorch layout. */
function mlp(W: Pack<GMeta>, name: string, x: Float32Array, n: number): Float32Array {
  let cur = x;
  for (let j = 0; j < n; j++) {
    const w = W.t[`${name}_${j}_w`], b = W.t[`${name}_${j}_b`], [O, I] = w.shape, rows = cur.length / I, out = new Float32Array(rows * O);
    for (let q = 0; q < rows; q++) for (let o = 0; o < O; o++) {
      let s = b.data[o];
      for (let i = 0; i < I; i++) s += w.data[o * I + i] * cur[q * I + i];
      out[q * O + o] = j < n - 1 ? 0.5 * s * (1 + erf(s * 0.7071067811865476)) : s;
    }
    cur = out;
  }
  return cur;
}

/** GraphNet.__call__: stations are nodes, station pairs edges; 3 rounds of message passing; mean + max readout -> 11. */
export function graph(W: Pack<GMeta>, xn: Float32Array, xe: Float32Array, K: number): Float32Array {
  const H = W.meta.h, cnt = Math.max(K - 1, 1);
  let h = mlp(W, 'enc', xn, 2);
  for (let rd = 0; rd < W.meta.rounds; rd++) {
    const D = 2 * H + 6, inp = new Float32Array(K * K * D);
    for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
      const o = (i * K + j) * D;
      inp.set(h.subarray(i * H, (i + 1) * H), o); inp.set(h.subarray(j * H, (j + 1) * H), o + H); inp.set(xe.subarray((i * K + j) * 6, (i * K + j + 1) * 6), o + 2 * H);
    }
    const msg = mlp(W, `msg${rd}`, inp, 2), cat = new Float32Array(K * 2 * H);
    for (let i = 0; i < K; i++) {
      cat.set(h.subarray(i * H, (i + 1) * H), i * 2 * H);
      for (let k = 0; k < H; k++) { let s = 0; for (let j = 0; j < K; j++) if (j !== i) s += msg[(i * K + j) * H + k]; cat[i * 2 * H + H + k] = s / cnt; }
    }
    const up = mlp(W, `upd${rd}`, cat, 2), nh = new Float32Array(K * H);
    for (let q = 0; q < K * H; q++) nh[q] = h[q] + up[q];
    h = nh;
  }
  const pool = new Float32Array(2 * H);
  for (let k = 0; k < H; k++) { let s = 0, mx = -Infinity; for (let i = 0; i < K; i++) { s += h[i * H + k]; mx = Math.max(mx, h[i * H + k]); } pool[k] = s / K; pool[H + k] = mx; }
  return mlp(W, 'out', pool, 3);
}

export interface Location {
  lat: number; lon: number; cov: [number, number, number]; epi_sig_km: number; ellipse: { major: number; minor: number; azimuth: number };
  depth: number; logz: number; logz_sig: number; mw: number; mw_sig: number; t0: number; t0_sig: number; anchor: Anchor; raw: Float32Array; ref: number;
}

/** locate_read: slat/slon (deg), tpick (s, any common clock), v1.2's readings per station. */
export function locate(W: Pack<GMeta>, T: TT, slat: number[], slon: number[], tpick: number[], rd: Read[]): Location {
  const K = rd.length;
  if (K < 2 || K > 10) throw new Error('QuakeNet v2 reads 2 to 10 stations');
  const ref = Math.min(...tpick), tp = tpick.map((t) => t - ref), m = W.meta, f = m.sigma_factor;
  const A = combine(T, m.v12_factor, slat, slon, rd.map((r) => r.R), tp);
  const { xn, xe, t0 } = features(T, m, slat, slon, rd, tp, A);
  const o = graph(W, xn, xe, K);
  const cl = (v: number, a: number, b: number) => Math.min(Math.max(v, a), b);
  const a = Math.exp(cl(o[5], -5, 4)) * 100 * f.epi, b = Math.exp(cl(o[6], -5, 4)) * 100 * f.epi, off = o[7] * 100 * f.epi;
  const cnn = a * a, cne = a * off, cee = off * off + b * b;   // C = L L^T in (north, east) km
  const n = o[0] * 100, e = o[1] * 100;
  const [lat, lon] = destination(A.lat, A.lon, mod(Math.atan2(e, n) * R2D, 360), Math.hypot(n, e) / KM);
  // eigen-decomposition of the 2x2 covariance: the 68 % ellipse (chi-square, 2 dof)
  const tr = cnn + cee, det = cnn * cee - cne * cne, disc = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
  const l1 = tr / 2 + disc, l0 = tr / 2 - disc;
  const az = mod(Math.abs(cne) > 1e-12 ? Math.atan2(l1 - cnn, cne) * R2D : cnn >= cee ? 0 : 90, 180);
  const s = [8, 9, 10].map((k) => Math.exp(cl(o[k], -6, 3)));
  const logz = A.logz + o[2];
  return {
    lat, lon, cov: [cnn, cne, cee], epi_sig_km: Math.sqrt(tr / 2),
    ellipse: { major: Math.sqrt(l1 * m.chi2_68), minor: Math.sqrt(Math.max(l0, 0) * m.chi2_68), azimuth: az },
    depth: 10 ** logz, logz, logz_sig: s[0] * f.z, mw: A.mw + o[3], mw_sig: s[1] * f.mw, t0: ref + t0 + 10 * o[4], t0_sig: 10 * s[2] * f.t0,
    anchor: { ...A, t0: ref + A.t0 }, raw: o, ref,
  };
}
