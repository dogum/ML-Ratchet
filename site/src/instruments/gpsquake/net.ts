// Pure TypeScript port of models/gpsquake/gpsquake.py (Physics-Kernel Gaussian Process).
// No DOM imports: Node runs site/tests/parity.test.ts directly against this file.
import type { Pack } from '../../lib/nn/pack.ts';

export const CLASSES = ['seasonal', 'earthquake', 'slow_slip'] as const;
export type GpsClass = (typeof CLASSES)[number];

export const YEAR_DAYS = 365.25;
export const TWO_PI = 2 * Math.PI;
export const SQRT3 = Math.sqrt(3);
export const RHO_UTC = 1 / Math.sqrt(12);

export const EQ_CENTER_TIMES = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
export const EQ_OFF_TIMES = [-12.0, -8.0, -5.0, 5.0, 8.0, 12.0];
export const EQ_TIMES = [...EQ_CENTER_TIMES, ...EQ_OFF_TIMES];
export const EQ_IS_CENTER = [...EQ_CENTER_TIMES.map(() => true), ...EQ_OFF_TIMES.map(() => false)];

export const EQ_INT_CENTER = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
export const EQ_INT_TIMES = [...EQ_INT_CENTER, ...EQ_OFF_TIMES];
export const EQ_INT_IS_CENTER = [...EQ_INT_CENTER.map(() => true), ...EQ_OFF_TIMES.map(() => false)];

export const EQ_POST_TAUS = [6.0, 22.0];
export const SSE_TIMES = [-18.0, -14.0, -10.0, -6.0, -2.0, 2.0, 6.0, 10.0, 14.0, 18.0];
export const SSE_TAUS = [4.0, 7.5, 13.0, 22.0];

export interface GQMeta {
  version?: string;
  config: {
    version?: string;
    use_colored_kernel?: boolean;
    use_quasi_periodic?: boolean;
    use_eb_noise_scale?: boolean;
    use_postseismic?: boolean;
    use_utc_marginal?: boolean;
    post_min_scale_idx?: number;
    use_spike_guard?: boolean;
    use_svgp_head?: boolean;
    spike_kappa?: number;
    gamma_eq_u: number;
    gamma_sse_u: number;
    rho_post: number;
    r_sp: number;
    logit_p_post: number;
    log_eq_off_weight: number;
    bf_temp: number;
  };
}

export interface GQExample {
  idx: number;
  id: string;
  station: string;
  event: string;
  event_date: string;
  class_id: number;
  truth_label: string;
  truth_mm: [number, number, number] | null;
  truth_horiz_mm: number | null;
  has_truth: boolean;
  n_obs: number;
  source: string;
  note: string;
  python?: {
    probs: [number, number, number];
    disp_mm: [number, number, number];
    sigma_mm: [number, number, number];
    horiz_mm: number;
    horiz_sigma_mm: number;
  };
}

export interface GQDecomposition {
  tNodes: Float64Array;
  yNodes: Float64Array[]; // 3 x M
  sigNodes: Float64Array[]; // 3 x M
  bgSeasonal: Float64Array[]; // 3 x M
  bgTotal: Float64Array[]; // 3 x M
  bgStd: Float64Array[]; // 3 x M
  tectonicMean: Float64Array[]; // 3 x M
}

export interface GQReading {
  label: GpsClass;
  class_id: number;
  probs: [number, number, number]; // [seasonal, earthquake, slow_slip]
  disp_mm: [number, number, number];
  sigma_mm: [number, number, number];
  horiz_mm: number;
  horiz_sigma_mm: number;
  postseismic_60d_mm: [number, number, number];
  onset_day: number;
  slow_slip_tau_days: number;
  log_bf_eq: number;
  log_bf_sse: number;
  noise_scale: [number, number, number];
  decomposition?: GQDecomposition;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = vals.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return (s.length & 1) === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function logSumExp(arr: Float64Array): number {
  let mx = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += Math.exp(arr[i] - mx);
  return mx + Math.log(sum);
}

function logSoftmax(arr: ArrayLike<number>): Float64Array {
  const n = arr.length;
  const out = new Float64Array(n);
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (arr[i] > mx) mx = arr[i];
  let sum = 0;
  for (let i = 0; i < n; i++) sum += Math.exp(arr[i] - mx);
  const lse = mx + Math.log(sum);
  for (let i = 0; i < n; i++) out[i] = arr[i] - lse;
  return out;
}

function guardIsolatedSpikes(
  t: Float64Array,
  y: Float64Array[], // 3 x N
  sig: Float64Array[], // 3 x N
  kappa: number,
): Float64Array[] {
  const n = t.length;
  const sigEff = [new Float64Array(sig[0]), new Float64Array(sig[1]), new Float64Array(sig[2])];
  if (n < 7) return sigEff;

  for (let c = 0; c < 3; c++) {
    const yc = y[c];
    const sc = sigEff[c];
    const diffs: number[] = [];
    for (let i = 0; i < n - 1; i++) {
      if (t[i + 1] - t[i] <= 3.0) diffs.push(Math.abs(yc[i + 1] - yc[i]));
    }
    const madD = diffs.length > 0 ? (median(diffs) * 1.4826) / Math.SQRT2 : 1.5;
    const floorC = Math.max(madD, c < 2 ? 0.6 : 2.0);

    // Pass 1: crisp 1-day spikes
    for (let i = 1; i < n - 1; i++) {
      if (t[i] - t[i - 1] <= 5.0 && t[i + 1] - t[i] <= 5.0) {
        const dPrev = Math.abs(yc[i] - yc[i - 1]);
        const dNext = Math.abs(yc[i] - yc[i + 1]);
        const dSpan = Math.abs(yc[i + 1] - yc[i - 1]);
        const thr = kappa * Math.max(sc[i], floorC);
        const mn = Math.min(dPrev, dNext);
        if (mn > thr && dSpan < 0.45 * mn) {
          const exc = 0.5 * (dPrev + dNext);
          if (4.0 * exc > sc[i]) sc[i] = 4.0 * exc;
        }
      }
    }

    // Pass 2: 2-to-5-day isolated GNSS ambiguity blunders
    const baseThr = c < 2 ? 12.0 : 30.0;
    for (let i = 0; i < n; i++) {
      const ti = t[i];
      const leftVals: number[] = [];
      const rightVals: number[] = [];
      for (let j = 0; j < n; j++) {
        const dt = t[j] - ti;
        if (dt >= -14.0 && dt <= -3.0) leftVals.push(yc[j]);
        else if (dt >= 3.0 && dt <= 14.0) rightVals.push(yc[j]);
      }
      if (leftVals.length >= 3 && rightVals.length >= 3) {
        const ml = median(leftVals);
        const mr = median(rightVals);
        const dL = Math.abs(yc[i] - ml);
        const dR = Math.abs(yc[i] - mr);
        const dSpan = Math.abs(mr - ml);
        const thr = Math.max(kappa * Math.max(sc[i], floorC), baseThr);
        const mn = Math.min(dL, dR);
        if (mn > thr && dSpan < 0.35 * mn) {
          const exc = 0.5 * (dL + dR);
          if (4.0 * exc > sc[i]) sc[i] = 4.0 * exc;
        }
      } else if (i < 5 || i >= n - 5) {
        const nearVals: number[] = [];
        for (let j = 0; j < n; j++) {
          const adt = Math.abs(t[j] - ti);
          if (adt >= 3.0 && adt <= 15.0) nearVals.push(yc[j]);
        }
        if (nearVals.length >= 4) {
          const exc = Math.abs(yc[i] - median(nearVals));
          if (exc > Math.max(20.0 * floorC, 80.0)) {
            if (4.0 * exc > sc[i]) sc[i] = 4.0 * exc;
          }
        }
      }
    }
  }
  return sigEff;
}

function compressObservations(
  tIn: ArrayLike<number>,
  yIn: ArrayLike<number>, // flattened [N, 3]
  sigIn: ArrayLike<number>, // flattened [N, 3]
  useSpikeGuard: boolean,
  spikeKappa: number,
) {
  const n = tIn.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => tIn[a] - tIn[b]);
  const t = new Float64Array(n);
  const y: Float64Array[] = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
  let s: Float64Array[] = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];

  for (let i = 0; i < n; i++) {
    const k = order[i];
    t[i] = tIn[k];
    for (let c = 0; c < 3; c++) {
      y[c][i] = yIn[k * 3 + c];
      const sv = sigIn[k * 3 + c];
      s[c][i] = Math.min(50.0, Math.max(0.25, sv));
    }
  }

  // Center by pre-event median (t <= -15)
  let preCnt = 0;
  for (let i = 0; i < n; i++) if (t[i] <= -15.0) preCnt++;
  for (let c = 0; c < 3; c++) {
    const vals: number[] = [];
    for (let i = 0; i < n; i++) {
      if (preCnt >= 10 ? t[i] <= -15.0 : true) vals.push(y[c][i]);
    }
    const med = median(vals);
    for (let i = 0; i < n; i++) y[c][i] -= med;
  }

  if (useSpikeGuard) {
    s = guardIsolatedSpikes(t, y, s, spikeKappa);
  }

  const tList: number[] = [];
  const yList: [number[], number[], number[]] = [[], [], []];
  const vList: [number[], number[], number[]] = [[], [], []];
  const nList: number[] = [];

  // Pre-event wing: 5-day precision-weighted bins for t < -35
  const bins = new Map<number, number[]>();
  const binKeys: number[] = [];
  for (let i = 0; i < n; i++) {
    if (t[i] < -35.0) {
      const bid = Math.floor((t[i] + 365.0) / 5.0);
      let arr = bins.get(bid);
      if (!arr) {
        arr = [];
        bins.set(bid, arr);
        binKeys.push(bid);
      }
      arr.push(i);
    }
  }
  binKeys.sort((a, b) => a - b);
  for (const bid of binKeys) {
    const idxs = bins.get(bid)!;
    const nb = idxs.length;
    let tSum = 0;
    for (let j = 0; j < nb; j++) tSum += t[idxs[j]];
    tList.push(tSum / nb);
    nList.push(nb);
    for (let c = 0; c < 3; c++) {
      let pSum = 0;
      let pySum = 0;
      for (let j = 0; j < nb; j++) {
        const idx = idxs[j];
        const prec = 1.0 / (s[c][idx] * s[c][idx]);
        pSum += prec;
        pySum += prec * y[c][idx];
      }
      yList[c].push(pySum / pSum);
      vList[c].push(1.0 / pSum);
    }
  }

  // Central event zone: exact 1-day nodes for t >= -35
  for (let i = 0; i < n; i++) {
    if (t[i] >= -35.0) {
      tList.push(t[i]);
      nList.push(1.0);
      for (let c = 0; c < 3; c++) {
        yList[c].push(y[c][i]);
        vList[c].push(s[c][i] * s[c][i]);
      }
    }
  }

  return {
    tNodes: Float64Array.from(tList),
    yNodes: [Float64Array.from(yList[0]), Float64Array.from(yList[1]), Float64Array.from(yList[2])],
    varObs: [Float64Array.from(vList[0]), Float64Array.from(vList[1]), Float64Array.from(vList[2])],
    counts: Float64Array.from(nList),
  };
}

/** Lower Cholesky factorization A = L L^T for symmetric positive-definite m x m matrix. */
function cholesky(A: Float64Array, m: number): Float64Array {
  const L = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    const iRow = i * m;
    for (let j = 0; j <= i; j++) {
      const jRow = j * m;
      let sum = A[iRow + j];
      for (let k = 0; k < j; k++) sum -= L[iRow + k] * L[jRow + k];
      if (i === j) {
        L[iRow + j] = Math.sqrt(Math.max(sum, 1e-12));
      } else {
        L[iRow + j] = sum / L[jRow + j];
      }
    }
  }
  return L;
}

/** Solve L x = b for lower-triangular m x m matrix L. */
function solveLowerVec(L: Float64Array, b: Float64Array, m: number): Float64Array {
  const x = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    const row = i * m;
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[row + k] * x[k];
    x[i] = sum / L[row + i];
  }
  return x;
}

/** Solve L^T x = b for upper-triangular transpose of lower-triangular m x m matrix L. */
function solveUpperVec(L: Float64Array, b: Float64Array, m: number): Float64Array {
  const x = new Float64Array(m);
  for (let i = m - 1; i >= 0; i--) {
    let sum = b[i];
    for (let k = i + 1; k < m; k++) sum -= L[k * m + i] * x[k];
    x[i] = sum / L[i * m + i];
  }
  return x;
}

/** Solve L X = B where B is stored row-major [m, P]. Returns X [m, P]. */
function solveLowerMat(L: Float64Array, B: Float64Array, m: number, P: number): Float64Array {
  const X = new Float64Array(m * P);
  for (let i = 0; i < m; i++) {
    const lRow = i * m;
    const xRow = i * P;
    for (let j = 0; j < P; j++) X[xRow + j] = B[xRow + j];
    for (let k = 0; k < i; k++) {
      const lik = L[lRow + k];
      if (lik === 0) continue;
      const kRow = k * P;
      for (let j = 0; j < P; j++) X[xRow + j] -= lik * X[kRow + j];
    }
    const invD = 1.0 / L[lRow + i];
    for (let j = 0; j < P; j++) X[xRow + j] *= invD;
  }
  return X;
}

function buildBasisMatrix(tNodes: Float64Array, usePost: boolean, useUtc: boolean) {
  const m = tNodes.length;
  const eqTimes = useUtc ? EQ_INT_TIMES : EQ_TIMES;
  const nEq = eqTimes.length;
  const nUtc = useUtc ? nEq : 0;
  const nPt = usePost ? EQ_POST_TAUS.length : 0;
  const nPost = nEq * nPt;
  const nSse = SSE_TIMES.length * SSE_TAUS.length;
  const P = nEq + nUtc + nPost + nSse;

  const phiAll = new Float64Array(m * P);
  const offUtc = nEq;
  const offPost = nEq + nUtc;
  const offSse = offPost + nPost;

  for (let i = 0; i < m; i++) {
    const ti = tNodes[i];
    const row = i * P;
    for (let j = 0; j < nEq; j++) {
      const dt = ti - eqTimes[j];
      phiAll[row + j] = dt > 0.25 ? 1.0 : dt < -0.25 ? 0.0 : 0.5;
      if (useUtc) {
        phiAll[row + offUtc + j] = Math.abs(dt) <= 0.25 ? 1.0 : 0.0;
      }
      if (usePost && dt > 0.25) {
        for (let k = 0; k < nPt; k++) {
          const tp = EQ_POST_TAUS[k];
          phiAll[row + offPost + j * nPt + k] = Math.log1p(dt / tp) / Math.log1p(60.0 / tp);
        }
      }
    }
    let idx = 0;
    for (let j = 0; j < SSE_TIMES.length; j++) {
      const dt = ti - SSE_TIMES[j];
      for (let k = 0; k < SSE_TAUS.length; k++) {
        phiAll[row + offSse + idx++] = 0.5 * (1.0 + Math.tanh(dt / SSE_TAUS[k]));
      }
    }
  }
  return { phiAll, P, nEq, nUtc, nPt, nPost, nSse, offUtc, offPost, offSse };
}

function extractSvgpFeatures(
  logBfEq: number,
  logBfSse: number,
  logBfStepOnly: number,
  logBfStepPost: number,
  dispEq: Float64Array,
  dispSse: Float64Array,
  sigEq: Float64Array,
  sigSse: Float64Array,
  post60d: Float64Array,
  onsetEq: number,
  onsetSse: number,
  tauSseEst: number,
  noiseScales: Float64Array,
  postObsFrac: number,
): Float64Array {
  const hEq = Math.hypot(dispEq[0], dispEq[1]);
  const hSse = Math.hypot(dispSse[0], dispSse[1]);
  const snEq = hEq / (Math.hypot(sigEq[0], sigEq[1]) + 1e-3);
  const snSse = hSse / (Math.hypot(sigSse[0], sigSse[1]) + 1e-3);
  const vhEq = Math.abs(dispEq[2]) / (hEq + 1.0);
  const vhSse = Math.abs(dispSse[2]) / (hSse + 1.0);
  const postH = Math.hypot(post60d[0], post60d[1]);
  const postRatio = postH / (hEq + 1.0);
  return Float64Array.from([
    Math.asinh(logBfEq / 5.0),
    Math.asinh(logBfSse / 5.0),
    Math.asinh((logBfEq - logBfSse) / 5.0),
    Math.asinh((logBfStepPost - logBfStepOnly) / 3.0),
    Math.log1p(hEq),
    Math.log1p(hSse),
    Math.log1p(snEq),
    Math.log1p(snSse),
    vhEq,
    vhSse,
    postRatio,
    onsetEq / 10.0,
    onsetSse / 15.0,
    Math.log(Math.max(tauSseEst, 1.0) / 10.0),
    Math.log(Math.max(noiseScales[0], 0.1)),
    Math.log(Math.max(noiseScales[1], 0.1)),
    Math.log(Math.max(noiseScales[2], 0.1)),
    postObsFrac,
  ]);
}

export function predict(
  W: Pack<GQMeta>,
  tDays: ArrayLike<number>,
  yFlat: ArrayLike<number>, // [N, 3] row-major
  sigFlat: ArrayLike<number>, // [N, 3] row-major
  returnCurves = false,
): GQReading {
  const cfg = W.meta.config;
  const T = W.t;

  const useColored = Boolean(cfg.use_colored_kernel ?? true);
  const useQp = Boolean(cfg.use_quasi_periodic ?? false);
  const useEbCfg = Boolean(cfg.use_eb_noise_scale ?? true);
  const usePost = Boolean(cfg.use_postseismic ?? true);
  const useUtc = Boolean(cfg.use_utc_marginal ?? false);
  const postMinS = Number(cfg.post_min_scale_idx ?? 0);
  const useSpike = Boolean(cfg.use_spike_guard ?? false);
  const spikeKappa = Number(cfg.spike_kappa ?? 5.5);
  const useSvgp = Boolean(cfg.use_svgp_head ?? false);

  const sig0 = T.sig_0.data;
  const sigV = T.sig_v.data;
  const sigA1 = T.sig_a1.data;
  const sigA2 = T.sig_a2.data;
  const ellQp = T.ell_qp.data;
  const sigFl1 = T.sig_fl1.data;
  const ellFl1 = T.ell_fl1.data;
  const sigFl2 = T.sig_fl2.data;
  const ellFl2 = T.ell_fl2.data;
  const sigRw = T.sig_rw.data;
  const ellRw = T.ell_rw.data;
  const sigFloor = T.sig_floor.data;
  const alphaObs = T.alpha_obs.data;
  const nu0Arr = T.nu0.data;
  const tauEqH = T.tau_eq_h.data;
  const eqScaleLogits = T.eq_scale_logits.data;
  const tauSseH = T.tau_sse_h.data;
  const sseScaleLogits = T.sse_scale_logits.data;
  const sseTauLogits = T.sse_tau_logits.data;
  const classLp = T.class_log_prior.data;
  const widen = T.widen_mm ? T.widen_mm.data : [1, 1, 1];

  const gammaEqU = Number(cfg.gamma_eq_u);
  const gammaSseU = Number(cfg.gamma_sse_u);
  const rhoPost = Number(cfg.rho_post);
  const rSp = Math.max(-0.9, Math.min(0.9, Number(cfg.r_sp)));
  const logitPPost = Number(cfg.logit_p_post);
  const logEqOffW = Number(cfg.log_eq_off_weight);
  const bfTemp = Math.max(Number(cfg.bf_temp ?? 1.0), 0.1);

  const { tNodes, yNodes, varObs, counts } = compressObservations(tDays, yFlat, sigFlat, useSpike, spikeKappa);
  const m = tNodes.length;
  const eqTimes = useUtc ? EQ_INT_TIMES : EQ_TIMES;
  const eqIsCenter = useUtc ? EQ_INT_IS_CENTER : EQ_IS_CENTER;
  const basis = buildBasisMatrix(tNodes, usePost, useUtc);
  const { phiAll, P, nEq, nPt, nPost, nSse, offUtc, offPost, offSse } = basis;

  let mPre = 0;
  for (let i = 0; i < m; i++) if (tNodes[i] <= -25.0) mPre++;
  const useEb = useEbCfg && mPre >= 16;

  const eqScaleLw = logSoftmax(eqScaleLogits);
  const nEqS = eqScaleLw.length;
  const eqTimeRaw = new Float64Array(nEq);
  for (let j = 0; j < nEq; j++) eqTimeRaw[j] = eqIsCenter[j] ? 0.0 : logEqOffW;
  const eqTimeLw = logSoftmax(eqTimeRaw);

  const pPost = usePost ? 1.0 / (1.0 + Math.exp(-logitPPost)) : 0.0;
  const logWPureS = new Float64Array(nEqS);
  const logWPostS = new Float64Array(nEqS);
  logWPostS.fill(-1e9);
  if (usePost) {
    for (let s = 0; s < nEqS; s++) {
      if (s >= postMinS) {
        logWPureS[s] = Math.log(Math.max(1.0 - pPost, 1e-6));
        logWPostS[s] = Math.log(Math.max(pPost, 1e-6)) - Math.log(nPt);
      }
    }
  }

  const sseScaleLw = logSoftmax(sseScaleLogits);
  const nSseS = sseScaleLw.length;
  const sseTauLw = logSoftmax(sseTauLogits);
  const sseGridLw = new Float64Array(nSse);
  const negLogNs = -Math.log(SSE_TIMES.length);
  for (let j = 0; j < SSE_TIMES.length; j++) {
    for (let k = 0; k < SSE_TAUS.length; k++) {
      sseGridLw[j * SSE_TAUS.length + k] = negLogNs + sseTauLw[k];
    }
  }

  const nPureFlat = nEqS * nEq;
  const nPostFlat = nEqS * nPost;
  const nSseFlat = nSseS * nSse;

  const lbfEqPure = new Float64Array(nPureFlat);
  const muEqPure = [new Float64Array(nPureFlat), new Float64Array(nPureFlat), new Float64Array(nPureFlat)];
  const varEqPure = [new Float64Array(nPureFlat), new Float64Array(nPureFlat), new Float64Array(nPureFlat)];
  const muEqPureU = [new Float64Array(nPureFlat), new Float64Array(nPureFlat), new Float64Array(nPureFlat)];

  const lbfEqPost = new Float64Array(nPostFlat);
  const muEqPostS = [new Float64Array(nPostFlat), new Float64Array(nPostFlat), new Float64Array(nPostFlat)];
  const varEqPostS = [new Float64Array(nPostFlat), new Float64Array(nPostFlat), new Float64Array(nPostFlat)];
  const muEqPostP = [new Float64Array(nPostFlat), new Float64Array(nPostFlat), new Float64Array(nPostFlat)];
  const muEqPostU = [new Float64Array(nPostFlat), new Float64Array(nPostFlat), new Float64Array(nPostFlat)];

  const lbfSse = new Float64Array(nSseFlat);
  const muSse = [new Float64Array(nSseFlat), new Float64Array(nSseFlat), new Float64Array(nSseFlat)];
  const varSse = [new Float64Array(nSseFlat), new Float64Array(nSseFlat), new Float64Array(nSseFlat)];

  const noiseScales = new Float64Array([1, 1, 1]);
  const cholCache: { L: Float64Array; kMean: Float64Array; kColS: Float64Array; dwS: Float64Array }[] = [];

  // Precompute pairwise u, du, dt, cos1, cos2
  const u = new Float64Array(m);
  for (let i = 0; i < m; i++) u[i] = tNodes[i] / YEAR_DAYS;

  for (let c = 0; c < 3; c++) {
    const s0sq = sig0[c] * sig0[c];
    const svsq = sigV[c] * sigV[c];
    const sa1sq = sigA1[c] * sigA1[c];
    const sa2sq = sigA2[c] * sigA2[c];
    const invEllQp2 = 1.0 / (ellQp[c] * ellQp[c]);
    const sfl1sq = sigFl1[c] * sigFl1[c];
    const invEllFl1 = 1.0 / ellFl1[c];
    const sfl2sq = sigFl2[c] * sigFl2[c];
    const invEllFl2 = 1.0 / ellFl2[c];
    const srwsq = sigRw[c] * sigRw[c];
    const sqrt3InvRw = SQRT3 / ellRw[c];
    const sflSq = sigFloor[c] * sigFloor[c];
    const aObsSq = alphaObs[c] * alphaObs[c];

    const kMean = new Float64Array(m * m);
    const kColor = new Float64Array(m * m);
    const dw = new Float64Array(m);

    for (let i = 0; i < m; i++) {
      dw[i] = sflSq / counts[i] + aObsSq * varObs[c][i] + 1e-5;
      const ui = u[i];
      const ti = tNodes[i];
      const iRow = i * m;
      for (let j = 0; j <= i; j++) {
        const du = ui - u[j];
        let ks = sa1sq * Math.cos(TWO_PI * du) + sa2sq * Math.cos(2 * TWO_PI * du);
        if (useQp) ks *= Math.exp(-0.5 * du * du * invEllQp2);
        const km = s0sq + svsq * ui * u[j] + ks;
        kMean[iRow + j] = km;
        kMean[j * m + i] = km;

        if (useColored) {
          const dt = Math.abs(ti - tNodes[j]);
          const z = sqrt3InvRw * dt;
          const kc =
            sfl1sq * Math.exp(-dt * invEllFl1) +
            sfl2sq * Math.exp(-dt * invEllFl2) +
            srwsq * (1.0 + z) * Math.exp(-z);
          kColor[iRow + j] = kc;
          kColor[j * m + i] = kc;
        }
      }
    }

    let s2 = 1.0;
    if (useEb) {
      const kPre = new Float64Array(mPre * mPre);
      for (let i = 0; i < mPre; i++) {
        for (let j = 0; j <= i; j++) {
          const v = kMean[i * m + j] + kColor[i * m + j] + (i === j ? dw[i] : 0.0);
          kPre[i * mPre + j] = v;
          kPre[j * mPre + i] = v;
        }
      }
      const Lpre = cholesky(kPre, mPre);
      const yPre = yNodes[c].subarray(0, mPre);
      const alphaPre = solveLowerVec(Lpre, yPre, mPre);
      let qPre = 0;
      for (let i = 0; i < mPre; i++) qPre += alphaPre[i] * alphaPre[i];
      const nu0 = nu0Arr[c];
      const dof = Math.max(mPre - 6, 10);
      s2 = Math.min(16.0, Math.max(0.25, (nu0 + qPre) / (nu0 + dof)));
      noiseScales[c] = Math.sqrt(s2);
    }

    const kTot = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      const iRow = i * m;
      for (let j = 0; j < m; j++) {
        kTot[iRow + j] = kMean[iRow + j] + s2 * kColor[iRow + j];
      }
      kTot[iRow + i] += s2 * dw[i];
    }
    const Lc = cholesky(kTot, m);

    if (returnCurves) {
      const kColS = new Float64Array(m * m);
      for (let idx = 0; idx < m * m; idx++) kColS[idx] = s2 * kColor[idx];
      const dwS = new Float64Array(m);
      for (let i = 0; i < m; i++) dwS[i] = s2 * dw[i];
      cholCache.push({ L: Lc, kMean, kColS, dwS });
    }

    const yTilde = solveLowerVec(Lc, yNodes[c], m);
    const WAll = solveLowerMat(Lc, phiAll, m, P);

    const tauEqC2 = new Float64Array(nEqS);
    const gEq = c === 2 ? gammaEqU : 1.0;
    for (let s = 0; s < nEqS; s++) {
      const v = tauEqH[s] * gEq;
      tauEqC2[s] = v * v;
    }
    const tauSseC2 = new Float64Array(nSseS);
    const gSse = c === 2 ? gammaSseU : 1.0;
    for (let s = 0; s < nSseS; s++) {
      const v = tauSseH[s] * gSse;
      tauSseC2[s] = v * v;
    }

    // Column dot products for step, utc, post, sse
    const aStep = new Float64Array(nEq);
    const qStep = new Float64Array(nEq);
    const aUtc = new Float64Array(nEq);
    const qUtc = new Float64Array(nEq);
    const aSu = new Float64Array(nEq);

    for (let j = 0; j < nEq; j++) {
      let as = 0, qs = 0, au = 0, qu = 0, asu = 0;
      for (let i = 0; i < m; i++) {
        const ws = WAll[i * P + j];
        const yt = yTilde[i];
        as += ws * ws;
        qs += ws * yt;
        if (useUtc) {
          const wu = WAll[i * P + offUtc + j];
          au += wu * wu;
          qu += wu * yt;
          asu += ws * wu;
        }
      }
      aStep[j] = as;
      qStep[j] = qs;
      aUtc[j] = au;
      qUtc[j] = qu;
      aSu[j] = asu;
    }

    // 1a. Pure earthquake step
    for (let s = 0; s < nEqS; s++) {
      const t2 = tauEqC2[s];
      for (let j = 0; j < nEq; j++) {
        const idx = s * nEq + j;
        if (useUtc) {
          const s00 = t2;
          const s11 = t2 * RHO_UTC * RHO_UTC;
          const m00 = 1.0 + s00 * aStep[j];
          const m01 = s00 * aSu[j];
          const m10 = s11 * aSu[j];
          const m11 = 1.0 + s11 * aUtc[j];
          const det = Math.max(m00 * m11 - m01 * m10, 1e-12);
          const invD = 1.0 / det;
          const v00 = (m11 * s00) * invD;
          const v01 = (-m01 * s11) * invD;
          const v11 = (m00 * s11) * invD;
          const mu0 = v00 * qStep[j] + v01 * qUtc[j];
          const mu1 = v01 * qStep[j] + v11 * qUtc[j];
          const quad = qStep[j] * mu0 + qUtc[j] * mu1;
          lbfEqPure[idx] += 0.5 * (quad - Math.log(det));
          muEqPure[c][idx] = mu0;
          varEqPure[c][idx] = Math.max(v00, 0.0);
          muEqPureU[c][idx] = mu1;
        } else {
          const denom = 1.0 + t2 * aStep[j];
          const v0 = t2 / denom;
          const m0 = v0 * qStep[j];
          lbfEqPure[idx] += 0.5 * (qStep[j] * m0 - Math.log(denom));
          muEqPure[c][idx] = m0;
          varEqPure[c][idx] = v0;
        }
      }
    }

    // 1b. Earthquake step + postseismic log relaxation
    if (usePost) {
      const a11Arr = new Float64Array(nPost);
      const q1Arr = new Float64Array(nPost);
      const a01Arr = new Float64Array(nPost);
      const a12Arr = new Float64Array(nPost);
      for (let j = 0; j < nEq; j++) {
        for (let k = 0; k < nPt; k++) {
          const h = j * nPt + k;
          const colP = offPost + h;
          let a11 = 0, q1 = 0, a01 = 0, a12 = 0;
          for (let i = 0; i < m; i++) {
            const row = i * P;
            const wp = WAll[row + colP];
            const ws = WAll[row + j];
            a11 += wp * wp;
            q1 += wp * yTilde[i];
            a01 += ws * wp;
            if (useUtc) a12 += wp * WAll[row + offUtc + j];
          }
          a11Arr[h] = a11;
          q1Arr[h] = q1;
          a01Arr[h] = a01;
          a12Arr[h] = a12;
        }
      }

      for (let s = 0; s < nEqS; s++) {
        const s00 = tauEqC2[s];
        const s01 = s00 * (rSp * rhoPost);
        const s11 = s00 * (rhoPost * rhoPost);
        const s22 = s00 * (RHO_UTC * RHO_UTC);
        for (let j = 0; j < nEq; j++) {
          const a00 = aStep[j];
          const q0 = qStep[j];
          const a22 = aUtc[j];
          const q2 = qUtc[j];
          const a02 = aSu[j];
          for (let k = 0; k < nPt; k++) {
            const h = j * nPt + k;
            const idx = s * nPost + h;
            const a01 = a01Arr[h];
            const a11 = a11Arr[h];
            const q1 = q1Arr[h];
            if (useUtc) {
              const a12 = a12Arr[h];
              const m00 = 1.0 + s00 * a00 + s01 * a01;
              const m01 = s00 * a01 + s01 * a11;
              const m02 = s00 * a02 + s01 * a12;
              const m10 = s01 * a00 + s11 * a01;
              const m11 = 1.0 + s01 * a01 + s11 * a11;
              const m12 = s01 * a02 + s11 * a12;
              const m20 = s22 * a02;
              const m21 = s22 * a12;
              const m22 = 1.0 + s22 * a22;

              const c00 = m11 * m22 - m12 * m21;
              const c01 = -(m10 * m22 - m12 * m20);
              const c02 = m10 * m21 - m11 * m20;
              const c10 = -(m01 * m22 - m02 * m21);
              const c11 = m00 * m22 - m02 * m20;
              const c20 = m01 * m12 - m02 * m11;
              const c21 = -(m00 * m12 - m02 * m10);
              const c22 = m00 * m11 - m01 * m10;

              const det = Math.max(m00 * c00 + m01 * c01 + m02 * c02, 1e-12);
              const invD = 1.0 / det;
              const i00 = c00 * invD, i01 = c10 * invD, i02 = c20 * invD;
              const i10 = c01 * invD, i11 = c11 * invD, i12 = c21 * invD;
              const i22 = c22 * invD;

              const v00 = i00 * s00 + i01 * s01;
              const v01 = i00 * s01 + i01 * s11;
              const v02 = i02 * s22;
              const v11 = i10 * s01 + i11 * s11;
              const v12 = i12 * s22;
              const v22 = i22 * s22;

              const mu0 = v00 * q0 + v01 * q1 + v02 * q2;
              const mu1 = v01 * q0 + v11 * q1 + v12 * q2;
              const mu2 = v02 * q0 + v12 * q1 + v22 * q2;
              const quad = q0 * mu0 + q1 * mu1 + q2 * mu2;
              lbfEqPost[idx] += 0.5 * (quad - Math.log(det));
              muEqPostS[c][idx] = mu0;
              varEqPostS[c][idx] = Math.max(v00, 0.0);
              muEqPostP[c][idx] = mu1;
              muEqPostU[c][idx] = mu2;
            } else {
              const m00 = 1.0 + s00 * a00 + s01 * a01;
              const m01 = s00 * a01 + s01 * a11;
              const m10 = s01 * a00 + s11 * a01;
              const m11 = 1.0 + s01 * a01 + s11 * a11;
              const det = Math.max(m00 * m11 - m01 * m10, 1e-12);
              const invD = 1.0 / det;
              const v00 = (m11 * s00 - m01 * s01) * invD;
              const v01 = (m11 * s01 - m01 * s11) * invD;
              const v11 = (-m10 * s01 + m00 * s11) * invD;
              const mu0 = v00 * q0 + v01 * q1;
              const mu1 = v01 * q0 + v11 * q1;
              const quad = q0 * mu0 + q1 * mu1;
              lbfEqPost[idx] += 0.5 * (quad - Math.log(det));
              muEqPostS[c][idx] = mu0;
              varEqPostS[c][idx] = Math.max(v00, 0.0);
              muEqPostP[c][idx] = mu1;
            }
          }
        }
      }
    }

    // 2. Slow-slip tanh ramp (rank-1)
    for (let h = 0; h < nSse; h++) {
      let as = 0, qs = 0;
      const col = offSse + h;
      for (let i = 0; i < m; i++) {
        const w = WAll[i * P + col];
        as += w * w;
        qs += w * yTilde[i];
      }
      for (let s = 0; s < nSseS; s++) {
        const t2 = tauSseC2[s];
        const denom = 1.0 + t2 * as;
        const v0 = t2 / denom;
        const m0 = v0 * qs;
        const idx = s * nSse + h;
        lbfSse[idx] += 0.5 * (qs * m0 - Math.log(denom));
        muSse[c][idx] = m0;
        varSse[c][idx] = v0;
      }
    }
  }

  // Combine hypothesis marginal likelihoods
  const lpEqPure = new Float64Array(nPureFlat);
  const lpStepOnly = new Float64Array(nPureFlat);
  for (let s = 0; s < nEqS; s++) {
    for (let j = 0; j < nEq; j++) {
      const idx = s * nEq + j;
      lpStepOnly[idx] = lbfEqPure[idx] + eqScaleLw[s] + eqTimeLw[j];
      lpEqPure[idx] = lpStepOnly[idx] + logWPureS[s];
    }
  }

  let logBfEq: number;
  let logBfStepOnly = logSumExp(lpStepOnly);
  let logBfStepPost = logBfStepOnly;
  let eqAllLpost: Float64Array;

  if (usePost) {
    const lpEqPost = new Float64Array(nPostFlat);
    const lpPostOnly = new Float64Array(nPostFlat);
    const maskedScale = new Float64Array(nEqS);
    for (let s = 0; s < nEqS; s++) maskedScale[s] = s >= postMinS ? eqScaleLw[s] : -1e9;
    const postScaleLw = logSoftmax(maskedScale);
    const negLogPt = -Math.log(nPt);
    for (let s = 0; s < nEqS; s++) {
      for (let j = 0; j < nEq; j++) {
        for (let k = 0; k < nPt; k++) {
          const h = j * nPt + k;
          const idx = s * nPost + h;
          lpEqPost[idx] = lbfEqPost[idx] + eqScaleLw[s] + eqTimeLw[j] + logWPostS[s];
          lpPostOnly[idx] = lbfEqPost[idx] + postScaleLw[s] + eqTimeLw[j] + negLogPt;
        }
      }
    }
    logBfStepPost = logSumExp(lpPostOnly);
    eqAllLpost = new Float64Array(nPureFlat + nPostFlat);
    eqAllLpost.set(lpEqPure, 0);
    eqAllLpost.set(lpEqPost, nPureFlat);
    logBfEq = logSumExp(eqAllLpost);
  } else {
    eqAllLpost = lpEqPure;
    logBfEq = logBfStepOnly;
  }

  const sseAllLpost = new Float64Array(nSseFlat);
  for (let s = 0; s < nSseS; s++) {
    for (let h = 0; h < nSse; h++) {
      const idx = s * nSse + h;
      sseAllLpost[idx] = lbfSse[idx] + sseScaleLw[s] + sseGridLw[h];
    }
  }
  const logBfSse = logSumExp(sseAllLpost);

  // Within-class posterior weights & conditional displacement moments
  const wEq = new Float64Array(eqAllLpost.length);
  for (let i = 0; i < eqAllLpost.length; i++) wEq[i] = Math.exp(eqAllLpost[i] - logBfEq);

  const dispEq = new Float64Array(3);
  const varEq = new Float64Array(3);
  const post60dEq = new Float64Array(3);
  let onsetEq = 0;

  for (let s = 0; s < nEqS; s++) {
    for (let j = 0; j < nEq; j++) {
      const idx = s * nEq + j;
      const w = wEq[idx];
      onsetEq += w * eqTimes[j];
      for (let c = 0; c < 3; c++) dispEq[c] += w * muEqPure[c][idx];
    }
  }
  if (usePost) {
    for (let s = 0; s < nEqS; s++) {
      for (let j = 0; j < nEq; j++) {
        for (let k = 0; k < nPt; k++) {
          const h = j * nPt + k;
          const idx = s * nPost + h;
          const w = wEq[nPureFlat + idx];
          onsetEq += w * eqTimes[j];
          for (let c = 0; c < 3; c++) {
            dispEq[c] += w * muEqPostS[c][idx];
            post60dEq[c] += w * muEqPostP[c][idx];
          }
        }
      }
    }
  }
  for (let c = 0; c < 3; c++) {
    let v = 0;
    const d = dispEq[c];
    for (let i = 0; i < nPureFlat; i++) {
      const diff = muEqPure[c][i] - d;
      v += wEq[i] * (varEqPure[c][i] + diff * diff);
    }
    if (usePost) {
      for (let i = 0; i < nPostFlat; i++) {
        const diff = muEqPostS[c][i] - d;
        v += wEq[nPureFlat + i] * (varEqPostS[c][i] + diff * diff);
      }
    }
    varEq[c] = v;
  }

  const wSse = new Float64Array(nSseFlat);
  for (let i = 0; i < nSseFlat; i++) wSse[i] = Math.exp(sseAllLpost[i] - logBfSse);

  const dispSse = new Float64Array(3);
  const varSseC = new Float64Array(3);
  let onsetSse = 0;
  let tauSseEst = 0;
  for (let s = 0; s < nSseS; s++) {
    for (let j = 0; j < SSE_TIMES.length; j++) {
      for (let k = 0; k < SSE_TAUS.length; k++) {
        const idx = s * nSse + j * SSE_TAUS.length + k;
        const w = wSse[idx];
        onsetSse += w * SSE_TIMES[j];
        tauSseEst += w * SSE_TAUS[k];
        for (let c = 0; c < 3; c++) dispSse[c] += w * muSse[c][idx];
      }
    }
  }
  for (let c = 0; c < 3; c++) {
    let v = 0;
    const d = dispSse[c];
    for (let i = 0; i < nSseFlat; i++) {
      const diff = muSse[c][i] - d;
      v += wSse[i] * (varSse[c][i] + diff * diff);
    }
    varSseC[c] = v;
  }

  // Class logits & optional SVGP readout
  const invTemp = 1.0 / bfTemp;
  const rawLogits = Float64Array.from([
    classLp[0],
    classLp[1] + invTemp * logBfEq,
    classLp[2] + invTemp * logBfSse,
  ]);

  let postObsCnt = 0;
  for (let i = 0; i < m; i++) if (tNodes[i] >= 0.0) postObsCnt++;
  const postObsFrac = postObsCnt / 61.0;

  const dispScaleMult = new Float64Array([1, 1, 1]);
  if (useSvgp) {
    const sigEq = Float64Array.from([
      Math.sqrt(Math.max(varEq[0], 1e-8)),
      Math.sqrt(Math.max(varEq[1], 1e-8)),
      Math.sqrt(Math.max(varEq[2], 1e-8)),
    ]);
    const sigSse = Float64Array.from([
      Math.sqrt(Math.max(varSseC[0], 1e-8)),
      Math.sqrt(Math.max(varSseC[1], 1e-8)),
      Math.sqrt(Math.max(varSseC[2], 1e-8)),
    ]);
    const feat = extractSvgpFeatures(
      logBfEq, logBfSse, logBfStepOnly, logBfStepPost,
      dispEq, dispSse, sigEq, sigSse, post60dEq,
      onsetEq, onsetSse, tauSseEst, noiseScales, postObsFrac,
    );
    const xm = T.svgp_x_mean.data;
    const xs = T.svgp_x_std.data;
    const Z = T.svgp_Z.data;
    const Mu = T.svgp_Z.shape[0];
    const D = T.svgp_Z.shape[1];
    const ell = T.svgp_ell.data;
    const aCls = T.svgp_alpha_cls.data;
    const bCls = T.svgp_b_cls.data;
    const aDisp = T.svgp_alpha_disp.data;
    const bDisp = T.svgp_b_disp.data;

    const zf = new Float64Array(D);
    for (let d = 0; d < D; d++) zf[d] = (feat[d] - xm[d]) / xs[d];
    const kxz = new Float64Array(Mu);
    for (let uIdx = 0; uIdx < Mu; uIdx++) {
      let sq = 0;
      const uRow = uIdx * D;
      for (let d = 0; d < D; d++) {
        const df = (zf[d] - Z[uRow + d]) / ell[d];
        sq += df * df;
      }
      kxz[uIdx] = Math.exp(-0.5 * sq);
    }
    for (let c = 0; c < 3; c++) {
      let dl = bCls[c];
      let ds = bDisp[c];
      for (let uIdx = 0; uIdx < Mu; uIdx++) {
        dl += kxz[uIdx] * aCls[uIdx * 3 + c];
        ds += kxz[uIdx] * aDisp[uIdx * 3 + c];
      }
      rawLogits[c] += dl;
      dispScaleMult[c] = Math.exp(Math.max(-0.5, Math.min(0.5, ds)));
    }
  }

  const logProbs = logSoftmax(rawLogits);
  const p0 = Math.exp(logProbs[0]);
  const p1 = Math.exp(logProbs[1]);
  const p2 = Math.exp(logProbs[2]);

  const dispBma = new Float64Array(3);
  const sigmaBma = new Float64Array(3);
  for (let c = 0; c < 3; c++) {
    const de = dispEq[c] * dispScaleMult[c];
    const ds = dispSse[c] * dispScaleMult[c];
    const dm = p1 * de + p2 * ds;
    dispBma[c] = dm;
    const multSq = dispScaleMult[c] * dispScaleMult[c];
    const vb =
      p0 * dm * dm +
      p1 * (varEq[c] * multSq + (de - dm) * (de - dm)) +
      p2 * (varSseC[c] * multSq + (ds - dm) * (ds - dm));
    sigmaBma[c] = Math.sqrt(Math.max(vb, 1e-6)) * widen[c];
  }

  const horizMm = Math.hypot(dispBma[0], dispBma[1]);
  const horizSig =
    horizMm > 0.25
      ? Math.hypot(dispBma[0] * sigmaBma[0], dispBma[1] * sigmaBma[1]) / horizMm
      : Math.hypot(sigmaBma[0], sigmaBma[1]) / Math.SQRT2;

  const pEv = p1 + p2;
  const onsetDay = pEv > 1e-4 ? (p1 * onsetEq + p2 * onsetSse) / Math.max(pEv, 1e-6) : 0.0;
  const cid = p1 >= p0 && p1 >= p2 ? 1 : p2 >= p0 && p2 >= p1 ? 2 : 0;

  const reading: GQReading = {
    label: CLASSES[cid],
    class_id: cid,
    probs: [p0, p1, p2],
    disp_mm: [dispBma[0], dispBma[1], dispBma[2]],
    sigma_mm: [sigmaBma[0], sigmaBma[1], sigmaBma[2]],
    horiz_mm: horizMm,
    horiz_sigma_mm: horizSig,
    postseismic_60d_mm: [p1 * post60dEq[0], p1 * post60dEq[1], p1 * post60dEq[2]],
    onset_day: onsetDay,
    slow_slip_tau_days: tauSseEst,
    log_bf_eq: logBfEq,
    log_bf_sse: logBfSse,
    noise_scale: [noiseScales[0], noiseScales[1], noiseScales[2]],
  };

  if (returnCurves) {
    const bgSeasonal = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];
    const bgTotal = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];
    const bgStd = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];
    const tectonicMean = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];
    const sigNodes = [new Float64Array(m), new Float64Array(m), new Float64Array(m)];

    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < m; i++) sigNodes[c][i] = Math.sqrt(varObs[c][i]);

      // Sum weighted coefficients per basis column
      const cStep = new Float64Array(nEq);
      const cUtc = new Float64Array(nEq);
      const cPost = new Float64Array(nPost);
      const cSse = new Float64Array(nSse);

      for (let s = 0; s < nEqS; s++) {
        for (let j = 0; j < nEq; j++) {
          const idx = s * nEq + j;
          const w = wEq[idx];
          cStep[j] += w * muEqPure[c][idx];
          if (useUtc) cUtc[j] += w * muEqPureU[c][idx];
        }
      }
      if (usePost) {
        for (let s = 0; s < nEqS; s++) {
          for (let j = 0; j < nEq; j++) {
            for (let k = 0; k < nPt; k++) {
              const h = j * nPt + k;
              const idx = s * nPost + h;
              const w = wEq[nPureFlat + idx];
              cStep[j] += w * muEqPostS[c][idx];
              cPost[h] += w * muEqPostP[c][idx];
              if (useUtc) cUtc[j] += w * muEqPostU[c][idx];
            }
          }
        }
      }
      for (let s = 0; s < nSseS; s++) {
        for (let h = 0; h < nSse; h++) {
          const idx = s * nSse + h;
          cSse[h] += wSse[idx] * muSse[c][idx];
        }
      }

      const rVec = new Float64Array(m);
      for (let i = 0; i < m; i++) {
        const row = i * P;
        let fEq = 0;
        for (let j = 0; j < nEq; j++) {
          fEq += phiAll[row + j] * cStep[j];
          if (useUtc) fEq += phiAll[row + offUtc + j] * cUtc[j];
        }
        if (usePost) {
          for (let h = 0; h < nPost; h++) fEq += phiAll[row + offPost + h] * cPost[h];
        }
        let fSse = 0;
        for (let h = 0; h < nSse; h++) fSse += phiAll[row + offSse + h] * cSse[h];
        const fTec = (p1 * fEq + p2 * fSse) * dispScaleMult[c];
        tectonicMean[c][i] = fTec;
        rVec[i] = yNodes[c][i] - fTec;
      }

      const { L, kMean, kColS, dwS } = cholCache[c];
      const alphaR = solveUpperVec(L, solveLowerVec(L, rVec, m), m);
      for (let i = 0; i < m; i++) {
        const row = i * m;
        let bs = 0, bt = 0;
        for (let j = 0; j < m; j++) {
          const a = alphaR[j];
          bs += kMean[row + j] * a;
          bt += (kMean[row + j] + kColS[row + j]) * a;
        }
        bgSeasonal[c][i] = bs;
        bgTotal[c][i] = bt;
      }

      // diag(D - D K^{-1} D) via solving L X = I
      const eye = new Float64Array(m * m);
      for (let i = 0; i < m; i++) eye[i * m + i] = 1.0;
      const Linv = solveLowerMat(L, eye, m, m);
      for (let j = 0; j < m; j++) {
        let kInvDiag = 0;
        for (let i = j; i < m; i++) {
          const v = Linv[i * m + j];
          kInvDiag += v * v;
        }
        const postVar = Math.max(dwS[j] - dwS[j] * dwS[j] * kInvDiag, 1e-6);
        bgStd[c][j] = Math.sqrt(postVar);
      }
    }

    reading.decomposition = {
      tNodes,
      yNodes,
      sigNodes,
      bgSeasonal,
      bgTotal,
      bgStd,
      tectonicMean,
    };
  }

  return reading;
}
