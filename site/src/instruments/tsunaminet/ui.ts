// TsunamiNet live instrument: four real exam tsunamis. The first deep-ocean buoys (DARTs) to see the wave go into the
// network; a normalizing flow gives the source (Mw, where along the trench), and the posterior is pushed through the
// Green's functions to forecast buoys that were held out. Watch less time, fewer buoys or a scaled wave, and the
// whole chain reruns in your browser: buoy selection, NNLS anchor, context network, flow, forecasts.
import type { InstrumentContext } from '../types.ts';
import { fetchPack } from '../../lib/nn/pack.ts';
import { Bank, context, event, forecast, records, sample, summarise, type Ev, type Posterior, type TEvent, type TMeta } from './net.ts';
import { button, canvas, gauges, gridLines, h, label, picker, rng, scheduler, shell, slider, SCOPE, type Canvas2D } from '../kit.ts';

const N_DRAW = 500;     // posterior draws in the browser (Python's posterior() takes 2,000)
const T_ALL = 360;      // every input window ends by 290 + 70 minutes
const N = 1441;

function short(name: string) {
  const [date, ...place] = name.split(' ');
  return `${place.join(' ').replace('Northern', 'N.')} ${date.slice(0, 4)}`;
}
const code = (site: string) => site.split('_')[0];
const cm = (m: number) => m * 100;

export async function mount(ctx: InstrumentContext) {
  const [W, X] = await Promise.all([fetchPack<TMeta>(`${ctx.base}weights`), fetchPack<TEvent[]>(`${ctx.base}examples`)]);
  const C = W.meta.const, evs = X.meta;
  const ui = shell(ctx.root, {
    title: 'TsunamiNet',
    subtitle: 'the tsunami source from the first deep-ocean buoys, and what the next buoys will see',
    params: `${W.meta.params.toLocaleString('en')} weights · ${N_DRAW} posterior draws · matches Python to 1e-5`,
  });
  ctx.root.append(h('style', {}, `
    .ts-note { margin: 0; font-size: 12px; line-height: 1.5; color: var(--scr-2ink); }
    .ts-note b { font-weight: 500; color: var(--scr-ink); }
    .ts-h { margin: 2px 0 -6px; }
  `));
  const st = { e: 2, tObs: T_ALL, k: C.K, amp: 0, seed: 1 };
  let bank = new Bank(X, st.e, C);
  let view: { sel: Ev | null; post: Posterior | null } = { sel: null, post: null };

  picker(ui.picker, evs.map((e, i) => ({ label: short(e.name), sub: `USGS Mw ${e.mw.toFixed(1)} · ${e.interface ? 'interface thrust' : 'not an interface thrust'}`, value: i })),
    (i) => { st.e = i; bank = new Bank(X, i, C); go(); }, st.e);
  const plot = canvas(ui.screen, ctx.compact ? 1.5 : 1.35, (c) => draw(c));
  ui.screen.querySelector('canvas')?.setAttribute('aria-label', 'DART records with the input windows, and the posterior of magnitude and centroid');

  slider(ui.controls, { label: 'Minutes since the earthquake', min: 20, max: T_ALL, step: 5, value: T_ALL,
    fmt: (v) => (v >= T_ALL ? 'all input windows' : `${v} min`), hint: 'a buoy joins once half of its 90-minute window is in',
    onInput: (v) => { st.tObs = v; go(); } });
  slider(ui.controls, { label: 'Buoys used, at most', min: 1, max: C.K, step: 1, value: C.K, fmt: (v) => `${v} DART${v > 1 ? 's' : ''}`,
    hint: 'the first to see the wave', onInput: (v) => { st.k = v; go(); } });
  if (!ctx.compact) {
    slider(ui.controls, { label: 'Wave height at the buoys', min: -0.5, max: 0.5, step: 0.05, value: 0, fmt: (v) => (v === 0 ? 'as recorded' : `×${(10 ** v).toPrecision(2)}`),
      hint: 'twice the wave is 4× the moment: +0.2 in Mw', onInput: (v) => { st.amp = v; go(); } });
    button(ui.controls, 'New posterior draw', () => { st.seed++; go(); });
  }
  const note = h('p', { class: 'ts-note' });
  const fnote = h('p', { class: 'ts-note' });
  const fhead = h('div', { class: 'ig-l ts-h' }, 'Forecast at held-out buoys · peak sea level');

  async function run() {
    ui.setBusy(true);
    await new Promise((r) => requestAnimationFrame(r));
    const ev = evs[st.e];
    const t0 = performance.now();
    const recs = records(X, st.e, 10 ** st.amp, st.tObs >= T_ALL ? Infinity : st.tObs);
    const sel = event(bank, ev, recs, C, st.k);
    view = { sel, post: null };
    const n = ev.targets.length;
    if (!sel.M.some(Boolean)) {
      plot.redraw();
      gauges(ui.readout, []);
      fhead.remove(); fnote.remove();
      note.innerHTML = 'No buoy has enough data yet: each needs at least 45 of the 90 minutes around its predicted arrival.';
      fnote.textContent = '';
      ui.readout.append(note);
      ui.setStatus(`<span class="ok">●</span> waiting for the first buoy · ${ev.name}`);
      ui.setBusy(false);
      return;
    }
    const c = context(W, sel);
    const r = rng(st.seed * 7919 + st.e), z = new Float32Array(N_DRAW * 4);
    for (let i = 0; i < z.length; i++) z[i] = r.n();
    const post = summarise(W, sample(W, c, z));
    view.post = post;
    const shown = ctx.compact ? 2 : 3;
    const fc = ev.targets.map((t) => {
      const s = ev.sites.findIndex((q) => q.site === t.site);
      return { t, f: forecast(W, bank, ev, post.samples, s, t.a, t.b, X.t[`mask${st.e}`].data.subarray(s * N, (s + 1) * N)) };
    });
    const ms = performance.now() - t0;
    plot.redraw();
    const gs = [
      { label: 'Magnitude Mw', value: post.mw, lo: post.mw68[0], hi: post.mw68[1], truth: ev.mw, truthLabel: 'USGS W-phase', range: [7, 9.2] as [number, number] },
      ...(ev.ffm_s100 != null ? [{ label: 'Centroid along the trench', unit: 'km', value: post.centroid_km, lo: post.centroid_km68[0], hi: post.centroid_km68[1], truth: 100 * ev.ffm_s100, truthLabel: 'USGS finite fault', range: [-400, 400] as [number, number], digits: 0 }] : []),
    ];
    gauges(ui.readout, [...gs, ...fc.slice(0, shown).map(({ t, f }) => ({
      label: `DART ${code(t.site)} · ${t.a}–${t.b} min`, unit: 'cm', value: cm(f.median), lo: cm(f.lo68), hi: cm(f.hi68), truth: cm(t.obs), truthLabel: 'recorded',
      range: [0.1, 30] as [number, number], digits: 1, log: true }))]);
    const inside = fc.filter(({ t, f }) => t.obs >= f.lo68 && t.obs <= f.hi68).length;
    if (n) {
      ui.readout.querySelectorAll('.inst-gauge')[gs.length]?.before(fhead);   // the heading between source and forecasts
      fnote.innerHTML = `<b>${inside} of ${n}</b> held-out buoy${n > 1 ? 's' : ''} inside the 68% range${n > shown ? ` (${shown} shown)` : ''}. Forecasts use 100 of the draws, the dev-fitted gain (×${W.meta.amp_gain}) and widening.`;
    } else {
      fhead.remove();
      fnote.innerHTML = 'No held-out buoy recorded this tsunami inside its forecast window, so there is nothing to forecast here.';
    }
    const ins = sel.inputs.map((s, i) => `${code(ev.sites[s].site)} (${sel.ta[i]} min)`).join(', ');
    note.innerHTML = `Inputs: <b>${ins}</b>. Deep share ${(post.deep_fraction * 100).toFixed(0)}%, rupture length ${Math.round(post.length_km)} km. ${ev.interface ? '' : 'This quake was not a subduction-interface thrust, which is all TsunamiNet simulates.'}`;
    ui.readout.append(fnote, note);
    ui.stamp(ms, `${sel.inputs.length} buoy${sel.inputs.length > 1 ? 's' : ''} in · NNLS, context network, flow${n ? ` and ${n} forecast${n === 1 ? '' : 's'}` : ''} · ${ev.name}`);
    ui.setBusy(false);
  }
  const go = scheduler(run, 40);

  function draw(c: Canvas2D) {
    const { ctx: g, w, h: hh } = c;
    g.fillStyle = SCOPE.bg;
    g.fillRect(0, 0, w, hh);
    const ev = evs[st.e], sel = view.sel;
    const padL = 64, padR = 12, top = 12;
    const iw = w - padL - padR;
    // ---- buoy records: every candidate that could see the wave within 290 min, first to arrive on top
    const cand = ev.sites.map((s, i) => ({ ...s, i })).filter((s) => s.cand && s.ta != null).sort((a, b) => (a.ta! - b.ta!)).slice(0, 5);
    const traceH = Math.round(hh * 0.56), rowH = traceH / Math.max(cand.length, 1);
    const T1 = 420, TX = (t: number) => padL + (t / T1) * iw;
    gridLines(c, padL, top, iw, traceH, 14, Math.max(cand.length, 1));
    const eta = X.t[`eta${st.e}`].data, mask = X.t[`mask${st.e}`].data;
    cand.forEach((s, r) => {
      const y0 = top + r * rowH, mid = y0 + rowH / 2, k = sel ? sel.inputs.indexOf(s.i) : -1, used = k >= 0;
      const ta = s.ta!;
      if (used) { g.fillStyle = ctx.accent; g.globalAlpha = 0.13; g.fillRect(TX(ta + C.WIN0), y0 + 1, TX(ta + C.WIN1) - TX(ta + C.WIN0), rowH - 2); g.globalAlpha = 1; }
      let mx = 0;
      for (let t = 0; t < T1; t++) if (mask[s.i * N + t]) mx = Math.max(mx, Math.abs(eta[s.i * N + t]));
      const sc = mx > 0 ? (rowH * 0.42) / mx : 0;
      g.strokeStyle = used ? ctx.accent : SCOPE.ink; g.globalAlpha = used ? 1 : 0.45; g.lineWidth = 1.1;
      g.beginPath();
      let pen = false;
      for (let t = 0; t < T1; t++) {
        if (!mask[s.i * N + t]) { pen = false; continue; }
        const y = mid - eta[s.i * N + t] * 10 ** st.amp * sc;
        if (pen) g.lineTo(TX(t), y); else { g.moveTo(TX(t), y); pen = true; }
      }
      g.stroke(); g.globalAlpha = 1;
      g.strokeStyle = SCOPE.faint; g.setLineDash([2, 3]);
      g.beginPath(); g.moveTo(TX(ta) + 0.5, y0 + 3); g.lineTo(TX(ta) + 0.5, y0 + rowH - 3); g.stroke(); g.setLineDash([]);
      label(c, code(s.site), 6, mid - 6, used ? ctx.accent : SCOPE.text, 'left', 10);
      const why = used ? `input ${k + 1}` : sel?.passed.includes(s.i) ? `not used (${st.k} max)` : st.tObs < ta + 25 ? 'not in yet' : 'too little data';
      label(c, why, 6, mid + 7, SCOPE.faint, 'left', 8.5);
      label(c, `${(mx * 100 * 10 ** st.amp).toFixed(mx * 100 >= 1 ? 1 : 2)} cm`, padL + iw - 4, y0 + 8, SCOPE.faint, 'right', 8.5);
    });
    if (st.tObs < T_ALL) {
      g.fillStyle = 'rgba(0,0,0,0.6)';
      g.fillRect(TX(st.tObs), top, padL + iw - TX(st.tObs), traceH);
      g.strokeStyle = ctx.accent; g.beginPath(); g.moveTo(TX(st.tObs) + 0.5, top); g.lineTo(TX(st.tObs) + 0.5, top + traceH); g.stroke();
      label(c, 'now', TX(st.tObs) + 4, top + traceH - 8, ctx.accent, 'left', 9);
    }
    for (let t = 0; t <= 6; t++) label(c, `${t} h`, TX(t * 60), top + traceH + 10, SCOPE.text, t ? 'center' : 'left', 9);
    // ---- the posterior: Mw and the centroid along the trench
    const post = view.post, py = top + traceH + 26, ph = hh - py - 22, gap = 40, pw = (w - padL - padR - gap) / 2;
    const hist = (x0: number, lo: number, hi: number, k: number, scale: number, band: [number, number] | null, truth: number | null, title: string, ticks: number[], tf: (v: number) => string) => {
      gridLines(c, x0, py, pw, ph, 6, 2);
      label(c, title, x0 + 4, py + 8, SCOPE.faint, 'left', 9);
      const PX = (v: number) => x0 + ((v - lo) / (hi - lo)) * pw;
      for (const t of ticks) label(c, tf(t), PX(t), py + ph + 10, SCOPE.text, 'center', 9);
      if (!post) { label(c, 'no posterior yet', x0 + pw / 2, py + ph / 2, SCOPE.faint, 'center', 10); return; }
      const nb = 40, bins = new Float64Array(nb);
      for (let r = 0; r < post.samples.length / 4; r++) { const v = post.samples[r * 4 + k] * scale; const b = Math.floor(((v - lo) / (hi - lo)) * nb); if (b >= 0 && b < nb) bins[b]++; }
      const top_ = Math.max(...bins) || 1;
      if (band) { g.fillStyle = ctx.accent; g.globalAlpha = 0.14; g.fillRect(PX(band[0]), py, PX(band[1]) - PX(band[0]), ph); g.globalAlpha = 1; }
      g.fillStyle = ctx.accent;
      for (let b = 0; b < nb; b++) { const hgt = (bins[b] / top_) * (ph - 16); g.fillRect(x0 + (b / nb) * pw + 0.5, py + ph - hgt, pw / nb - 1, hgt); }
      if (truth != null) {
        g.strokeStyle = SCOPE.ink; g.lineWidth = 2;
        g.beginPath(); g.moveTo(PX(truth), py + 2); g.lineTo(PX(truth), py + ph); g.stroke();
        label(c, 'USGS', PX(truth) + 4, py + 24, SCOPE.ink, 'left', 9);
      }
    };
    hist(padL, 7, 9.2, 0, 1, post ? post.mw68 : null, ev.mw, 'Mw · posterior, 68% band dev-widened', [7, 7.5, 8, 8.5, 9], (v) => v.toFixed(1));
    hist(padL + pw + gap, -400, 400, 1, 100, post ? post.centroid_km68 : null, ev.ffm_s100 != null ? 100 * ev.ffm_s100 : null, 'centroid along the trench (km)', [-400, -200, 0, 200, 400], (v) => String(v));
  }

  await run();
}
