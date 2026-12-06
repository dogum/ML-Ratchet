// Parity hook for site/tests/parity.test.ts: one real exam earthquake (all 10 stations, the first 2 or 5, a 10 s clock
// error at the first station, or the first 3 records cut 900 s after the window starts) -> [v1.2's raw outputs per station,
// the anchor (lat, lon, Mw, log10 depth, origin s), the graph network's 11 raw outputs, the final lat, lon, log10 depth,
// Mw and origin (s after the earliest pick)].
import { L, locate, readStation, ttTable, type GMeta, type QEvent, type Read, type TT } from './net.ts';
import type { QMeta } from '../quakenet/net.ts';
import type { Pack } from '../../lib/nn/pack.ts';

let W: Pack<GMeta> | null = null;
let S: Pack<QMeta> | null = null;
let X: Pack<QEvent[]> | null = null;
let T: TT | null = null;
const seen = new Map<string, Read>();

export async function run(c: { example: number; variant: string; stations: number[]; shift: number }, load: (name: string) => Pack<any>) {
  W ??= load('weights');
  S ??= load('station');
  X ??= load('examples');
  T ??= ttTable(load('tt'));
  const ev = X.meta[c.example], x = X.t[`x${c.example}`].data;
  const cut = c.variant === 'cut900';
  const rd = c.stations.map((k) => {
    const key = `${c.example}:${k}:${cut}`;   // the variants share v1.2's readings of the same records
    let r = seen.get(key);
    if (!r) {
      const data = x.slice(k * 3 * L, (k + 1) * 3 * L);
      if (cut) for (let ch = 0; ch < 3; ch++) data.fill(0, ch * L + 900, (ch + 1) * L);
      r = readStation(S!, { data, shape: [3, L] }, ev.stations[k].ls, ev.stations[k].peak);
      seen.set(key, r);
    }
    return r;
  });
  const st = c.stations.map((k) => ev.stations[k]);
  const tpick = st.map((s, i) => s.t_start + s.pick + (i === 0 ? c.shift : 0));
  const r = locate(W, T, st.map((s) => s.lat), st.map((s) => s.lon), tpick, rd);
  const A = r.anchor;
  return [...rd.flatMap((q) => [...q.raw]), A.lat, A.lon, A.mw, A.logz, A.t0 - r.ref, ...r.raw, r.lat, r.lon, r.logz, r.mw, r.t0 - r.ref];
}
