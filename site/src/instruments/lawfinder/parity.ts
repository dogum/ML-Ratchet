// Parity hook for site/tests/parity.test.ts: one real exam row (as recorded or nudged) -> [law, textbook rival].
import { nudge, predict, textbook, type LawsMeta, type Row } from './net.ts';
import type { Pack } from '../../lib/nn/pack.ts';

let W: Pack<LawsMeta> | null = null;
let X: Pack<Row[]> | null = null;

export async function run(c: { example: number; variant: string }, load: (name: string) => Pack<any>) {
  W ??= load('weights');
  X ??= load('examples');
  const row = X.meta[c.example];
  const law = W.meta.laws[row.law];
  const x = c.variant === 'nudge' ? nudge(law, row.x) : row.x;
  return [predict(law, x), textbook(law, x, W.meta.ros)];
}
