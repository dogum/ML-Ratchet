// Parity hook for site/tests/parity.test.ts: one airfoil (as tested, at 3x Reynolds number, 20 % thicker, or with
// its camber removed) at eight angles -> the raw ensemble [mean Cl, ln Cd, Cm per angle..., spread per angle...].
import { features, forward, reshape, type AExample, type AMeta } from './net.ts';
import type { Pack } from '../../lib/nn/pack.ts';

let W: Pack<AMeta> | null = null;
let X: Pack<AExample[]> | null = null;

export async function run(c: { example: number; variant: string; Re: number; alphas: number[] }, load: (name: string) => Pack<any>) {
  W ??= load('weights');
  X ??= load('examples');
  const e = X.meta[c.example];
  const p = c.variant === 'thick120' ? reshape(e.p, 1.2, 1) : c.variant === 'camber0' ? reshape(e.p, 1, 0) : e.p;
  const F = features(p, c.Re);
  const mu: number[] = [], sd: number[] = [];
  for (const a of c.alphas) { const r = forward(W, F, a); mu.push(...r.mu); sd.push(...r.sd); }
  return [...mu, ...sd];
}
