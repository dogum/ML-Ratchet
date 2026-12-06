// QuakeNet v2 live instrument: four real exam earthquakes, each seen by 10 seismometers. QuakeNet v1.2 reads every record
// in your browser, its readings are combined classically (the anchor), and the graph network corrects the anchor and
// gives the error bars. Switch stations off, give one station a clock error or noise, and watch the epicentre move.
import type { InstrumentContext } from '../types.ts';
import { fetchPack } from '../../lib/nn/pack.ts';
import type { QMeta } from '../quakenet/net.ts';
import { KM, L, azimuth, gcDist, locate, readStation, ttTable, type GMeta, type Location, type QEvent, type Read } from './net.ts';
import { button, canvas, gauges, gridLines, h, label, picker, rng, scheduler, shell, slider, SCOPE, type Canvas2D } from '../kit.ts';

const short = (place: string) => place.replace(/^.* of /, '');   // '101 km N of Palu, Indonesia' -> 'Palu, Indonesia'

export async function mount(ctx: InstrumentContext) {
  const [W, S, X, TP] = await Promise.all([
    fetchPack<GMeta>(`${ctx.base}weights`), fetchPack<QMeta>(`${ctx.base}station`),
    fetchPack<QEvent[]>(`${ctx.base}examples`), fetchPack(`${ctx.base}tt`),
  ]);
  const T = ttTable(TP), evs = X.meta;
  const ui = shell(ctx.root, {
    title: 'QuakeNet v2',
    subtitle: 'ten seismometers, one earthquake — real records, never used in training',
    params: `${W.meta.params.toLocaleString('en')} graph weights on QuakeNet v1.2 · matches Python to 2e-4`,
  });
  ctx.root.append(h('style', {}, `
    .q2-st { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 4px; align-items: center; font-family: var(--mono); font-size: 10px; color: var(--scr-3ink); }
    .q2-st button { padding: 3px 7px; border-radius: 3px; border: 1px solid var(--scr-rule); background: transparent; color: var(--scr-3ink); font: inherit; cursor: pointer; text-decoration: line-through; }
    .q2-st button[aria-pressed='true'] { color: var(--scr); background: var(--c); border-color: var(--c); text-decoration: none; }
    .q2-st button.focus { box-shadow: 0 0 0 2px var(--scr-ink); }
    .q2-note { margin: 0; font-size: 12px; line-height: 1.5; color: var(--scr-2ink); }
    .q2-note b { font-weight: 500; color: var(--scr-ink); }
  `));

  const st = { e: 1, on: Array(10).fill(true) as boolean[], focus: 0, noise: 0, clock: 0, seed: 7 };
  type Snap = typeof st;
  // A run reads records across animation frames, so it works on a copy of the controls and stops if they change.
  const snap = (): Snap => ({ ...st, on: [...st.on] });
  const same = (a: Snap) => a.e === st.e && a.focus === st.focus && a.noise === st.noise && a.clock === st.clock
    && a.seed === st.seed && a.on.length === st.on.length && a.on.every((v, k) => v === st.on[k]);
  const cache = new Map<string, Read>();
  let view: { s: Snap; loc: Location | null; x: Float32Array | null } = { s: snap(), loc: null, x: null };

  picker(ui.picker, evs.map((e, i) => ({ label: short(e.place), sub: `M${e.mw.toFixed(1)} · ${Math.round(e.depth)} km deep · ${e.stations.length} stations`, value: i })),
    (i) => { st.e = i; st.on = Array(evs[i].stations.length).fill(true); st.focus = 0; buildChips(); go(); }, st.e);
  const plot = canvas(ui.screen, ctx.compact ? 1.9 : 1.45, (c) => draw(c));
  ui.screen.querySelector('canvas')?.setAttribute('aria-label', 'Stations around the earthquake, the located epicentre with its error ellipse, and one station record');

  const chips = h('div', { class: 'q2-st', role: 'group', 'aria-label': 'Stations used' });
  ui.controls.append(chips);
  function buildChips() {
    chips.innerHTML = '';
    chips.append('stations');
    evs[st.e].stations.forEach((s, k) => {
      const b = h('button', { type: 'button', 'aria-pressed': String(st.on[k]), title: `${s.code}, ${s.dist.toFixed(0)}° away` }, s.code.split('.')[1]);
      b.addEventListener('click', () => {
        if (st.on[k] && st.on.filter(Boolean).length <= 2) return;   // v2 reads 2 to 10 stations
        st.on[k] = !st.on[k];
        if (st.on[k]) st.focus = k;
        else if (st.focus === k) st.focus = st.on.indexOf(true);
        paintChips(); go();
      });
      chips.append(b);
    });
    paintChips();
  }
  function paintChips() {
    chips.querySelectorAll('button').forEach((b, k) => { b.setAttribute('aria-pressed', String(st.on[k])); b.classList.toggle('focus', k === st.focus); });
    const code = evs[st.e].stations[st.focus].code;
    sN?.input.parentElement?.querySelector('.inst-sl-top span')?.replaceChildren(`Noise at ${code}`);
    sC.input.parentElement?.querySelector('.inst-sl-top span')?.replaceChildren(`Clock error at ${code}`);
  }
  const sC = slider(ui.controls, { label: 'Clock error', min: -20, max: 20, step: 1, value: 0, fmt: (v) => (v === 0 ? 'none' : `${v > 0 ? '+' : ''}${v} s`),
    hint: 'shifts that station’s P arrival', onInput: (v) => { st.clock = v; go(); } });
  const sN = ctx.compact ? null : slider(ui.controls, { label: 'Noise', min: 0, max: 1.5, step: 0.05, value: 0, fmt: (v) => (v === 0 ? 'none' : `σ ${v.toFixed(2)}`),
    hint: 'v1.2 reads that record again', onInput: (v) => { st.noise = v; go(); } });
  button(ui.controls, 'Next station', () => {
    const on = st.on.map((v, k) => (v ? k : -1)).filter((k) => k >= 0);
    st.focus = on[(on.indexOf(st.focus) + 1) % on.length];
    paintChips(); go();
  });
  if (!ctx.compact) button(ui.controls, 'New noise draw', () => { st.seed++; go(); });
  buildChips();
  const note = h('p', { class: 'q2-note' });

  /** v1.2's reading of station k (with noise at the focus station), cached. */
  function input(s: Snap, k: number): Float32Array {
    const x = X.t[`x${s.e}`].data.slice(k * 3 * L, (k + 1) * 3 * L);
    if (k === s.focus && s.noise > 0) { const r = rng(s.seed * 131 + s.e * 17 + k); for (let i = 0; i < x.length; i++) x[i] += s.noise * r.n(); }
    return x;
  }
  const key = (s: Snap, k: number) => `${s.e}:${k}:${k === s.focus && s.noise > 0 ? `${s.noise}:${s.seed}` : 'clean'}`;
  function reading(s: Snap, k: number): { r: Read; fresh: boolean } {
    let r = cache.get(key(s, k));
    if (r) return { r, fresh: false };
    const sta = evs[s.e].stations[k];
    r = readStation(S, { data: input(s, k), shape: [3, L] }, sta.ls, sta.peak);
    cache.set(key(s, k), r);
    return { r, fresh: true };
  }

  async function run() {
    ui.setBusy(true);
    const s = snap(), ev = evs[s.e], ks = s.on.map((v, k) => (v ? k : -1)).filter((k) => k >= 0);
    const t0 = performance.now();
    let read = 0;
    const rd: Read[] = [];
    for (const k of ks) {
      if (!cache.has(key(s, k))) {
        ui.setStatus(`<span class="ok">●</span> QuakeNet v1.2 is reading ${ev.stations[k].code} in your browser…`);
        await new Promise((r) => requestAnimationFrame(r));
        if (!same(s)) return;   // the controls changed; the run they scheduled replaces this one
      }
      const q = reading(s, k);
      rd.push(q.r);
      if (q.fresh) read++;
    }
    const sts = ks.map((k) => ev.stations[k]);
    const tpick = sts.map((sta, i) => sta.t_start + sta.pick + (ks[i] === s.focus ? s.clock : 0));
    const loc = locate(W, T, sts.map((sta) => sta.lat), sts.map((sta) => sta.lon), tpick, rd);
    const ms = performance.now() - t0;
    view = { s, loc, x: input(s, s.focus) };
    plot.redraw();
    const miss = gcDist(ev.lat, ev.lon, loc.lat, loc.lon) * KM, A = loc.anchor, amiss = gcDist(ev.lat, ev.lon, A.lat, A.lon) * KM;
    gauges(ui.readout, [
      { label: 'Epicentre · miss from USGS', unit: 'km', value: miss, truth: amiss, truthLabel: 'v1.2 combined', range: [0, 1000], digits: 0 },
      { label: 'Depth', unit: 'km', value: loc.depth, lo: 10 ** (loc.logz - loc.logz_sig), hi: 10 ** (loc.logz + loc.logz_sig), truth: ev.depth, truthLabel: 'USGS', range: [5, 800], digits: 0, log: true },
      { label: 'Magnitude (Mw)', value: loc.mw, lo: loc.mw - loc.mw_sig, hi: loc.mw + loc.mw_sig, truth: ev.mw, truthLabel: `USGS ${ev.magType}`, range: [5, 8] },
      { label: 'Origin time vs USGS', unit: 's', value: loc.t0 - ev.time, lo: loc.t0 - ev.time - loc.t0_sig, hi: loc.t0 - ev.time + loc.t0_sig, truth: 0, truthLabel: 'USGS', range: [-40, 40], digits: 1 },
    ]);
    // is the USGS epicentre inside the 68 % ellipse? (Mahalanobis distance in north-east km)
    const d = gcDist(loc.lat, loc.lon, ev.lat, ev.lon) * KM, az = (azimuth(loc.lat, loc.lon, ev.lat, ev.lon) * Math.PI) / 180;
    const n = d * Math.cos(az), e = d * Math.sin(az), [a, b, c] = loc.cov, det = a * c - b * b;
    const inside = (c * n * n - 2 * b * n * e + a * e * e) / det <= W.meta.chi2_68;
    note.innerHTML = `USGS epicentre is <b>${inside ? 'inside' : 'outside'}</b> the 68% ellipse (${Math.round(loc.ellipse.major)} × ${Math.round(loc.ellipse.minor)} km). `
      + `v1.2’s readings combined classically: depth ${Math.round(A.depth)} km, Mw ${A.mw.toFixed(2)}, origin ${(A.t0 - ev.time).toFixed(1)} s.`;
    ui.readout.append(note);
    ui.stamp(ms, `${read ? `v1.2 read ${read} record${read > 1 ? 's' : ''}, then ` : ''}anchor and graph network on ${ks.length} stations · ${ev.place}`);
    ui.setBusy(false);
  }
  const go = scheduler(run, 30);

  function draw(c: Canvas2D) {
    const { ctx: g, w, h: hh } = c;
    g.fillStyle = SCOPE.bg;
    g.fillRect(0, 0, w, hh);
    const vs = view.s, ev = evs[vs.e], loc = view.loc, pad = 10;
    const recH = ctx.compact ? 0 : Math.round(hh * 0.26);
    const side = Math.min((w - 3 * pad) / 2, hh - recH - 2 * pad - (recH ? 14 : 0));
    // ---- the world from the epicentre: azimuthal equidistant, 0-100 degrees
    const cx = pad + side / 2, cy = pad + side / 2, R = side / 2 - 4;
    const P = (dist: number, az: number) => [cx + (dist / 100) * R * Math.sin((az * Math.PI) / 180), cy - (dist / 100) * R * Math.cos((az * Math.PI) / 180)];
    g.strokeStyle = SCOPE.grid; g.lineWidth = 1;
    for (const r of [30, 60, 90]) { g.beginPath(); g.arc(cx, cy, (r / 100) * R, 0, 7); g.stroke(); label(c, `${r}°`, cx + 3, cy - (r / 100) * R + 7, SCOPE.faint, 'left', 8.5); }
    g.beginPath(); g.moveTo(cx, cy - R); g.lineTo(cx, cy + R); g.moveTo(cx - R, cy); g.lineTo(cx + R, cy); g.stroke();
    label(c, 'N', cx, pad + 2, SCOPE.faint, 'center', 9);
    label(c, 'stations, seen from the quake', pad + 2, pad + side - 4, SCOPE.faint, 'left', 9);
    ev.stations.forEach((s, k) => {
      const [x, y] = P(s.dist, azimuth(ev.lat, ev.lon, s.lat, s.lon));
      g.beginPath(); g.arc(x, y, 4, 0, 7);
      if (vs.on[k]) { g.fillStyle = ctx.accent; g.fill(); } else { g.strokeStyle = SCOPE.faint; g.stroke(); }
      if (k === vs.focus) { g.strokeStyle = SCOPE.ink; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, 7.5, 0, 7); g.stroke(); g.lineWidth = 1; }
      label(c, s.code.split('.')[1], x + 7, y - 6, vs.on[k] ? SCOPE.text : SCOPE.faint, 'left', 8.5);
    });
    g.strokeStyle = SCOPE.ink; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(cx - 5, cy - 5); g.lineTo(cx + 5, cy + 5); g.moveTo(cx + 5, cy - 5); g.lineTo(cx - 5, cy + 5); g.stroke(); g.lineWidth = 1;
    // ---- zoom on the epicentre (km east and north of USGS)
    const zx0 = pad * 2 + side, zx = zx0 + side / 2, zy = cy;
    if (loc) {
      const A = loc.anchor;
      const off = (lat: number, lon: number) => { const d = gcDist(ev.lat, ev.lon, lat, lon) * KM, az = (azimuth(ev.lat, ev.lon, lat, lon) * Math.PI) / 180; return [d * Math.sin(az), d * Math.cos(az)]; };
      const [vx, vy] = off(loc.lat, loc.lon), [ax, ay] = off(A.lat, A.lon);
      const span = Math.min(2500, Math.max(250, 1.25 * Math.max(Math.hypot(vx, vy) + loc.ellipse.major, Math.hypot(ax, ay))));
      const k = (side / 2 - 6) / span, Z = (x: number, y: number) => [zx + x * k, zy - y * k];
      g.strokeStyle = SCOPE.grid; g.strokeRect(zx0 + 0.5, pad + 0.5, side - 1, side - 1);
      const step = span > 1200 ? 500 : span > 600 ? 250 : 100;
      label(c, `${step} km grid`, zx0 + side - 4, pad + side - 6, SCOPE.faint, 'right', 8.5);
      g.save(); g.beginPath(); g.rect(zx0, pad, side, side); g.clip();
      g.strokeStyle = SCOPE.grid;
      for (let t = -Math.floor(span / step) * step; t <= span; t += step) { const [p] = Z(t, 0), [, q] = Z(0, t); g.beginPath(); g.moveTo(p, pad); g.lineTo(p, pad + side); g.moveTo(zx0, q); g.lineTo(zx0 + side, q); g.stroke(); }
      // the 68 % ellipse
      const e = loc.ellipse, th = (e.azimuth * Math.PI) / 180, [ex, ey] = Z(vx, vy);
      g.beginPath();
      for (let i = 0; i <= 72; i++) {
        const t = (i / 72) * 2 * Math.PI, a = e.major * Math.cos(t), b = e.minor * Math.sin(t);
        const xe = a * Math.sin(th) - b * Math.cos(th), ye = a * Math.cos(th) + b * Math.sin(th);
        const [px, py] = Z(vx + xe, vy + ye);
        if (i) g.lineTo(px, py); else g.moveTo(px, py);
      }
      g.fillStyle = ctx.accent; g.globalAlpha = 0.16; g.fill(); g.globalAlpha = 1; g.strokeStyle = ctx.accent; g.stroke();
      const [px, py] = Z(ax, ay);
      g.strokeStyle = SCOPE.text; g.lineWidth = 1.4; g.beginPath(); g.arc(px, py, 5, 0, 7); g.stroke();
      const right = px > zx0 + side - 90;
      label(c, 'v1.2 combined', right ? px - 8 : px + 8, py, SCOPE.text, right ? 'right' : 'left', 9);
      g.fillStyle = ctx.accent; g.shadowColor = ctx.accent; g.shadowBlur = 10; g.beginPath(); g.arc(ex, ey, 5, 0, 7); g.fill(); g.shadowBlur = 0;
      label(c, 'v2', ex + 8, ey, ctx.accent, 'left', 10);
      g.restore();
      g.strokeStyle = SCOPE.ink; g.lineWidth = 2;
      g.beginPath(); g.moveTo(zx - 6, zy - 6); g.lineTo(zx + 6, zy + 6); g.moveTo(zx + 6, zy - 6); g.lineTo(zx - 6, zy + 6); g.stroke(); g.lineWidth = 1;
      label(c, 'USGS', zx + 9, zy + 10, SCOPE.ink, 'left', 9);
      label(c, 'epicentre, 68% ellipse', zx0 + 4, pad + 8, SCOPE.faint, 'left', 9);
    }
    // ---- the focus station's record as v1.2 reads it (vertical component)
    if (recH && view.x) {
      const s = ev.stations[vs.focus], y0 = hh - recH - 4, x0 = pad + 26, iw = w - x0 - pad;
      gridLines(c, x0, y0, iw, recH - 14, 8, 2);
      label(c, s.code.split('.')[1], pad, y0 + (recH - 14) / 2, ctx.accent, 'left', 9);
      // a three-component trace would crowd the strip; Z carries the P wave the picks come from
      let mx = 0;
      for (let i = 0; i < L; i++) mx = Math.max(mx, Math.abs(view.x[i]));
      const sc = mx ? 1 / mx : 1;
      g.strokeStyle = ctx.accent; g.lineWidth = 1;
      g.beginPath();
      const cols = Math.floor(iw), mid = y0 + (recH - 14) / 2, half = (recH - 14) / 2;
      for (let px = 0; px < cols; px++) {
        const a = Math.floor((px / cols) * L), b = Math.max(a + 1, Math.floor(((px + 1) / cols) * L));
        let lo = Infinity, hi = -Infinity;
        for (let i = a; i < b; i++) { lo = Math.min(lo, view.x[i]); hi = Math.max(hi, view.x[i]); }
        g.moveTo(x0 + px + 0.5, mid - hi * sc * half); g.lineTo(x0 + px + 0.5, Math.max(mid - lo * sc * half, mid - hi * sc * half + 0.8));
      }
      g.stroke();
      const xP = x0 + (60 / L) * iw;
      g.strokeStyle = SCOPE.ink; g.globalAlpha = 0.6; g.beginPath(); g.moveTo(xP + 0.5, y0); g.lineTo(xP + 0.5, y0 + recH - 14); g.stroke(); g.globalAlpha = 1;
      label(c, `P${vs.clock ? ` ${vs.clock > 0 ? '+' : ''}${vs.clock} s` : ''}`, xP + 4, y0 + 7, SCOPE.text, 'left', 9);
      for (let m = 0; m <= 40; m += 10) label(c, m === 0 ? '' : `${m} min`, x0 + ((60 + m * 60) / L) * iw, hh - 6, SCOPE.faint, 'center', 8.5);
      label(c, `${s.code} · ${s.dist.toFixed(0)}° away · vertical, as v1.2 reads it`, x0 + iw, y0 + 7, SCOPE.faint, 'right', 8.5);
    }
  }

  await run();
}
