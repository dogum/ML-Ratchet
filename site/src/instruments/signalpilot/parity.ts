// Parity hook for site/tests/parity.test.ts: one example hour's first seconds (as recorded, or with loop d5 dead) through
// the network from a zero state; returns the 6 logits and the value every 10 s, as the exporter's numpy run does.
// The simulator, the actuated port and the network in closed loop are checked bit for bit in signalpilot.test.ts.
import { loadNet, Policy, type Net, type WMeta } from './net.ts';
import type { Pack } from '../../lib/nn/pack.ts';

let net: Net | null = null;
let X: Pack<{ prefix_s: number }> | null = null;
const DEAD = 4;   // d5

export async function run(c: { example: number; variant: string }, load: (name: string) => Pack<any>) {
  net ??= loadNet(load('weights') as Pack<WMeta>);
  X ??= load('examples') as Pack<{ prefix_s: number }>;
  const x = X.t[`x${c.example}`], n = net.nIn, T = x.shape[0];
  const pol = new Policy(net);
  const out: number[] = [];
  for (let k = 0; k < T; k++) {
    const o = x.data.slice(k * n, (k + 1) * n);
    if (c.variant === 'd5_dead') o.set([0, 1, 1, 0, 0, 0], 6 * DEAD);
    const r = pol.forward(o);
    if (k % 10 === 9) out.push(...r.logits, r.value);
  }
  return out;
}
