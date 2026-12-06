// Parity hook for site/tests/parity.test.ts: one real exam tsunami (as recorded, observed only until the first input
// arrival + 45 min, with one DART, or at twice the amplitude) -> [NNLS features, context, flow draws for fixed z,
// log10 forecast peak per draw at the first held-out DART].
import { Bank, context, event, nnlsFeatures, peaks, records, sample, type TEvent, type TMeta } from './net.ts';
import type { Pack } from '../../lib/nn/pack.ts';

let W: Pack<TMeta> | null = null;
let X: Pack<TEvent[]> | null = null;

export async function run(c: { example: number; variant: string; first: number; inputs: string[]; z: number[] }, load: (name: string) => Pack<any>) {
  W ??= load('weights');
  X ??= load('examples');
  const C = W.meta.const, e = c.example, ev = X.meta[e], bank = new Bank(X, e, C);
  const recs = records(X, e, c.variant === 'amp2' ? 2 : 1, c.variant === 'early' ? c.first + 45 : Infinity);
  const sel = event(bank, ev, recs, C, c.variant === 'k1' ? 1 : C.K);
  const got = sel.inputs.map((s) => ev.sites[s].site).join(',');
  if (got !== c.inputs.join(',')) throw new Error(`tsunaminet ${e}/${c.variant}: inputs ${got}, Python ${c.inputs.join(',')}`);
  const f = nnlsFeatures(sel.X, sel.M, C);
  const ctx = context(W, sel);
  const P = sample(W, ctx, Float32Array.from(c.z));
  let amps: number[] = [];
  if (ev.targets.length) {
    const t = ev.targets[0], s = ev.sites.findIndex((q) => q.site === t.site);
    amps = peaks(W, bank, ev, P, s, t.a, t.b, X.t[`mask${e}`].data.subarray(s * 1441, (s + 1) * 1441));
  }
  return [...f, ...ctx, ...P, ...amps];
}
