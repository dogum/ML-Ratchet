// Parity hook for site/tests/parity.test.ts: run one reference case and return raw outputs.
import { predict, type GQMeta, type GQExample } from './net.ts';
import type { Pack } from '../../lib/nn/pack.ts';

let W: Pack<GQMeta> | null = null;
let X: Pack<GQExample[]> | null = null;

export async function run(c: { example: number; variant: string }, load: (name: string) => Pack<any>) {
  W ??= load('weights');
  X ??= load('examples');
  const i = c.example;
  const tRaw = X.t[`e${i}_t`].data;
  const yRaw = X.t[`e${i}_y`].data;
  const sRaw = X.t[`e${i}_sig`].data;

  let tArr: number[] = [];
  let yArr: number[] = [];
  let sArr: number[] = [];

  if (c.variant === 'truncate_14d') {
    for (let k = 0; k < tRaw.length; k++) {
      if (tRaw[k] <= 14.0) {
        tArr.push(tRaw[k]);
        yArr.push(yRaw[k * 3], yRaw[k * 3 + 1], yRaw[k * 3 + 2]);
        sArr.push(sRaw[k * 3], sRaw[k * 3 + 1], sRaw[k * 3 + 2]);
      }
    }
  } else {
    tArr = Array.from(tRaw);
    yArr = Array.from(yRaw);
    sArr = Array.from(sRaw);
    if (c.variant === 'spike_60mm') {
      // Inject a 60 mm 1-day East GNSS ambiguity glitch near t = -10 days
      let bestK = -1;
      let bestDist = Infinity;
      for (let k = 0; k < tArr.length; k++) {
        const d = Math.abs(tArr[k] - -10.0);
        if (d < bestDist) {
          bestDist = d;
          bestK = k;
        }
      }
      if (bestK >= 0) yArr[bestK * 3] += 60.0;
    }
  }

  const r = predict(W, tArr, yArr, sArr, false);
  return [
    r.probs[0],
    r.probs[1],
    r.probs[2],
    r.disp_mm[0],
    r.disp_mm[1],
    r.disp_mm[2],
    r.sigma_mm[0],
    r.sigma_mm[1],
    r.sigma_mm[2],
    r.log_bf_eq,
    r.log_bf_sse,
  ];
}
