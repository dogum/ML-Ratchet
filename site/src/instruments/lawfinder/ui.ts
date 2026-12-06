// LawFinder live instrument: six one-line laws read off the collection's simulators, each on five real exam rows it
// never saw. Move any input and the law (and its textbook rival) is re-evaluated in the browser; the plot sweeps one
// input with the others held where the sliders are, so you can see what the simulator believes and where it breaks.
import type { InstrumentContext } from '../types.ts';
import { fetchPack } from '../../lib/nn/pack.ts';
import { outOfRange, predict, textbook, type Law, type LawsMeta, type Row } from './net.ts';
import { button, canvas, gauges, gridLines, h, label, picker, scheduler, shell, slider, SCOPE, type Canvas2D } from '../kit.ts';

const DIGITS: Record<string, number> = { water: 2, fire: 2, grid_inertia: 0, grid_nadir: 3, bldg: 0, road: 2 };

/** Plain numbers: no exponents, about three significant digits. */
function num(v: number): string {
  if (!Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
}

/** Round tick values and their labels (decimals follow the step). */
function ticks(a: number, b: number, n: number): { v: number; s: string }[] {
  const span = b - a, raw = span / Math.max(1, n), p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const out: { v: number; s: string }[] = [];
  for (let t = Math.ceil(a / step) * step; t <= b + step * 1e-9; t += step) { const v = Math.abs(t) < step * 1e-9 ? 0 : t; out.push({ v, s: v.toFixed(dec) }); }
  return out;
}

export async function mount(ctx: InstrumentContext) {
  const [W, X] = await Promise.all([fetchPack<LawsMeta>(`${ctx.base}weights`), fetchPack<Row[]>(`${ctx.base}examples`)]);
  const { laws, ros } = W.meta;
  const rows = X.meta;
  const nConst = laws.reduce((s, l) => s + l.consts.length, 0);
  const ui = shell(ctx.root, {
    title: 'LawFinder',
    subtitle: 'one-line laws read off six simulators, checked on real exam rows they never saw',
    params: `${laws.length} laws · ${nConst} fitted constants`,
  });
  ctx.root.append(h('style', {}, `
    .lf-eq { padding: 10px 12px 2px; font-family: var(--mono); font-variation-settings: 'wdth' 87.5; font-size: 13px; color: var(--scr-ink); line-height: 1.45; }
    .lf-eq small { display: block; font-size: 10px; color: var(--scr-3ink); letter-spacing: 0.04em; margin-top: 2px; }
    .lf-axes { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; padding: 6px 12px 0; font-family: var(--mono); font-size: 10px; color: var(--scr-3ink); }
    .lf-axes button { padding: 2px 7px; border-radius: 3px; border: 1px solid var(--scr-rule); background: transparent; color: var(--scr-2ink); font: inherit; cursor: pointer; }
    .lf-axes button[aria-pressed='true'] { color: var(--scr); background: var(--c); border-color: var(--c); }
    .lf-rows { grid-column: 1 / -1; margin: 0; }
    .lf-note { margin: 0; font-size: 12px; line-height: 1.5; color: var(--scr-2ink); }
    .lf-note b { font-weight: 500; color: var(--scr-ink); }
    .lf-note.warn { color: #ffb4a8; }
    .lf-read { margin: 0; padding: 0 12px 10px; font-size: 12px; line-height: 1.5; color: var(--scr-3ink); }
  `));

  const st = { li: 0, ri: 0, xv: '', x: {} as Record<string, number> };
  let law: Law = laws[0];
  let lawRows: Row[] = [];
  let ext: Record<string, [number, number]> = {};
  const setters: Record<string, (v: number) => void> = {};

  const eq = h('div', { class: 'lf-eq' });
  const axes = h('div', { class: 'lf-axes', role: 'group', 'aria-label': 'Input on the x-axis' });
  ui.screen.append(eq, axes);
  const plot = canvas(ui.screen, ctx.compact ? 1.9 : 1.75, (c) => draw(c));
  const reading = h('p', { class: 'lf-read' });
  if (!ctx.compact) ui.screen.append(reading);
  const cmp = h('p', { class: 'lf-note' });
  const warn = h('p', { class: 'lf-note warn' });
  ui.readout.append(cmp, warn);


  const isChoice = (v: string) => v === 'h' || v === 'e' || v === 'R0';
  const groups = [...ros.groups].sort((a, b) => ros.r0[a] - ros.r0[b]);
  const isLog = (v: string) => law.xlog.includes(v);
  const toPos = (v: string, x: number) => {
    const [a, b] = ext[v];
    return isLog(v) ? (Math.log(x) - Math.log(a)) / (Math.log(b) - Math.log(a)) : (x - a) / (b - a);
  };
  const fromPos = (v: string, t: number) => {
    const [a, b] = ext[v];
    return isLog(v) ? Math.exp(Math.log(a) + t * (Math.log(b) - Math.log(a))) : a + t * (b - a);
  };
  const asRecorded = () => law.vars.every((v) => Math.abs(st.x[v] - lawRows[st.ri].x[v]) <= 1e-9 * Math.max(1, Math.abs(st.x[v])));

  picker(ui.picker, laws.map((l, i) => ({ label: l.title, sub: `${l.platform} · ${l.target.symbol}`, value: i })), (i) => setLaw(i), 0);

  function setLaw(i: number) {
    st.li = i;
    law = laws[i];
    lawRows = rows.filter((r) => r.law === i);
    ext = {};
    for (const v of law.vars) {
      const [lo, hi] = law.var_info[v].range;
      const xs = lawRows.map((r) => r.x[v]);
      ext[v] = [Math.min(lo, ...xs), Math.max(hi, ...xs)];
    }
    st.xv = law.xdef;
    st.ri = 0;
    st.x = { ...lawRows[0].x };
    eq.innerHTML = `${law.target.symbol} = ${law.text}<small>released rung ${law.rung} · 68% bar ± ${num(law.sigma)}${law.target.unit ? ` ${law.target.unit}` : ''} ${law.sigma > law.sigma_sim * 1.001 ? `(widened on real dev from ± ${num(law.sigma_sim)} on simulations)` : '(simulation residual; dev did not widen it)'} · rival: ${law.textbook.label}</small>`;
    reading.textContent = law.reading;
    axes.innerHTML = '';
    axes.append('x-axis');
    for (const v of law.vars.filter((q) => !isChoice(q))) {
      const b = h('button', { type: 'button', 'aria-pressed': String(v === st.xv), title: law.var_info[v].label }, law.var_info[v].symbol);
      b.addEventListener('click', () => { st.xv = v; axes.querySelectorAll('button').forEach((q) => q.setAttribute('aria-pressed', String(q === b))); go(); });
      axes.append(b);
    }
    buildControls();
    go();
  }

  function buildControls() {
    ui.controls.innerHTML = '';
    const rp = h('div', { class: 'inst-picker lf-rows', role: 'group', 'aria-label': 'Real exam row' });
    ui.controls.append(rp);
    picker(rp, lawRows.map((r, i) => ({ label: `row ${i + 1}`, sub: r.id.length > 22 ? `${r.id.slice(0, 21)}…` : r.id, value: i })), (i) => { st.ri = i; reset(); }, st.ri);
    const shown = ctx.compact ? law.vars.slice(0, 4) : law.vars;
    for (const v of shown) {
      const info = law.var_info[v];
      const unit = info.unit && info.unit !== '-' ? ` ${info.unit}` : '';
      const hint = `${info.label} · fitted on ${num(info.range[0])}–${num(info.range[1])}${unit}`;
      if (v === 'R0') {
        const idx = (x: number) => groups.reduce((b, g, k) => (Math.abs(ros.r0[g] - x) < Math.abs(ros.r0[groups[b]] - x) ? k : b), 0);
        const s = slider(ui.controls, { label: `${info.symbol} fuel group`, min: 0, max: groups.length - 1, step: 1, value: idx(st.x[v]),
          fmt: (k) => `${groups[k]} · ${ros.r0[groups[k]].toFixed(2)} m/min`, hint: info.label, onInput: (k) => { st.x[v] = ros.r0[groups[k]]; go(); } });
        setters[v] = (x) => s.set(idx(x));
      } else if (v === 'h' || v === 'e') {
        const s = slider(ui.controls, { label: info.symbol, min: 0, max: 1, step: 1, value: st.x[v], fmt: (k) => (k ? 'yes' : 'no'), hint: info.label, onInput: (k) => { st.x[v] = k; go(); } });
        setters[v] = (x) => s.set(x);
      } else {
        const s = slider(ui.controls, { label: `${info.symbol}`, min: 0, max: 1000, step: 1, value: Math.round(1000 * toPos(v, st.x[v])),
          fmt: (t) => `${num(fromPos(v, t / 1000))}${unit}`, hint, onInput: (t) => { st.x[v] = fromPos(v, t / 1000); go(); } });
        // show the recorded value exactly, not the nearest slider step
        setters[v] = (x) => { s.set(Math.round(1000 * toPos(v, x))); const o = s.input.parentElement?.querySelector('output'); if (o) o.textContent = `${num(x)}${unit}`; };
        setters[v](st.x[v]);
      }
    }
    button(ui.controls, 'Back to the real row', () => reset());
  }

  function reset() {
    st.x = { ...lawRows[st.ri].x };
    for (const v of law.vars) setters[v]?.(st.x[v]);
    go();
  }

  function draw(c: Canvas2D) {
    const { ctx: g, w, h: hh } = c;
    g.fillStyle = SCOPE.bg;
    g.fillRect(0, 0, w, hh);
    if (!lawRows.length) return;
    const padL = 48, padR = 12, top = 12, bot = 34;
    const iw = w - padL - padR, ih = hh - top - bot;
    const xv = st.xv, [xa, xb] = ext[xv], lg = isLog(xv);
    const row = lawRows[st.ri];
    const mu = predict(law, st.x);
    let [ya, yb] = law.yrange;
    for (const y of [row.truth, mu]) if (Number.isFinite(y)) { ya = Math.min(ya, y); yb = Math.max(yb, y); }
    const X = (x: number) => padL + (lg ? (Math.log(x) - Math.log(xa)) / (Math.log(xb) - Math.log(xa)) : (x - xa) / (xb - xa)) * iw;
    const Y = (y: number) => top + (1 - (y - ya) / (yb - ya)) * ih;
    gridLines(c, padL, top, iw, ih, 8, 4);
    for (const t of ticks(ya, yb, 4)) label(c, t.s, padL - 6, Y(t.v), SCOPE.text, 'right', 9);
    const xt = lg ? [0.5, 1, 2, 5, 10, 20, 50, 100].filter((t) => t >= xa && t <= xb).map((v) => ({ v, s: String(v) })) : ticks(xa, xb, 5);
    for (const t of xt) label(c, t.s, X(t.v), hh - bot + 12, SCOPE.text, 'center', 9);
    const info = law.var_info[xv];
    label(c, `${info.symbol} · ${info.label}${info.unit && info.unit !== '-' ? ` (${info.unit})` : ''}`, padL + iw / 2, hh - 8, SCOPE.faint, 'center', 9);
    label(c, `${law.target.symbol}${law.target.unit ? ` (${law.target.unit})` : ''}`, padL + 4, top + 8, SCOPE.faint, 'left', 9);
    g.save();
    g.beginPath(); g.rect(padL, top, iw, ih); g.clip();
    // outside the range the simulator bank spanned
    const [lo, hi] = info.range;
    g.fillStyle = 'rgba(0,0,0,0.45)';
    if (xa < lo) g.fillRect(padL, top, X(lo) - padL, ih);
    if (xb > hi) g.fillRect(X(hi), top, padL + iw - X(hi), ih);
    // sweep the x-axis input with the others where the sliders are
    const N = 180, xs: number[] = [], ys: number[] = [], ts: number[] = [];
    for (let i = 0; i <= N; i++) {
      const x = lg ? Math.exp(Math.log(xa) + (i / N) * (Math.log(xb) - Math.log(xa))) : xa + (i / N) * (xb - xa);
      const p = { ...st.x, [xv]: x };
      xs.push(x); ys.push(predict(law, p)); ts.push(textbook(law, p, ros));
    }
    const s = law.sigma;
    g.fillStyle = ctx.accent; g.globalAlpha = 0.14;
    for (let i = 0; i < N; i++) {
      if (!Number.isFinite(ys[i]) || !Number.isFinite(ys[i + 1])) continue;
      g.beginPath();
      g.moveTo(X(xs[i]), Y(ys[i] + s)); g.lineTo(X(xs[i + 1]), Y(ys[i + 1] + s));
      g.lineTo(X(xs[i + 1]), Y(ys[i + 1] - s)); g.lineTo(X(xs[i]), Y(ys[i] - s)); g.closePath(); g.fill();
    }
    g.globalAlpha = 1;
    const line = (vs: number[], color: string, width: number, dash: number[]) => {
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
      let pen = false;
      vs.forEach((v, i) => { if (!Number.isFinite(v)) { pen = false; return; } if (pen) g.lineTo(X(xs[i]), Y(v)); else { g.moveTo(X(xs[i]), Y(v)); pen = true; } });
      g.stroke(); g.setLineDash([]);
    };
    line(ts, 'rgba(235,230,216,0.6)', 1.2, [4, 4]);
    line(ys, ctx.accent, 2, []);
    // the other real rows of this law (their other inputs differ, so they are context only)
    g.lineWidth = 1;
    for (const r of lawRows) {
      if (r === row) continue;
      g.strokeStyle = SCOPE.faint;
      g.beginPath(); g.arc(X(r.x[xv]), Y(r.truth), 3.5, 0, 7); g.stroke();
    }
    // this row's real truth and the law at the current inputs
    const rec = asRecorded();
    g.strokeStyle = SCOPE.ink; g.lineWidth = 2; g.globalAlpha = rec ? 1 : 0.45;
    const tx = X(row.x[xv]), ty = Y(row.truth);
    g.beginPath(); g.arc(tx, ty, 6, 0, 7); g.stroke();
    g.globalAlpha = 1;
    if (Number.isFinite(mu)) {
      g.fillStyle = ctx.accent; g.shadowColor = ctx.accent; g.shadowBlur = 10;
      g.beginPath(); g.arc(X(st.x[xv]), Y(mu), 4.5, 0, 7); g.fill(); g.shadowBlur = 0;
    }
    g.restore();
    label(c, rec ? 'truth' : 'truth (at the real inputs)', tx + 9, ty, SCOPE.ink, 'left', 9);
    // legend
    const ly = top + 8;
    g.strokeStyle = ctx.accent; g.lineWidth = 2; g.beginPath(); g.moveTo(w - padR - 168, ly); g.lineTo(w - padR - 152, ly); g.stroke();
    label(c, 'law ± 68%', w - padR - 148, ly, SCOPE.text, 'left', 9);
    g.strokeStyle = 'rgba(235,230,216,0.6)'; g.lineWidth = 1.2; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(w - padR - 84, ly); g.lineTo(w - padR - 68, ly); g.stroke(); g.setLineDash([]);
    label(c, 'textbook', w - padR - 64, ly, SCOPE.text, 'left', 9);
    if (xa < lo || xb > hi) label(c, 'shaded: outside the simulated range', padL + iw - 4, top + ih - 8, SCOPE.faint, 'right', 9);
  }

  function run() {
    const t0 = performance.now();
    const row = lawRows[st.ri];
    const mu = predict(law, st.x);
    const tb = textbook(law, st.x, ros);
    plot.redraw();   // the sweep: the law and its rival at 181 values of the x-axis input
    const ms = performance.now() - t0;
    const rec = asRecorded();
    const d = DIGITS[law.id] ?? 2;
    const unit = law.target.unit;
    const [ya, yb] = law.yrange;
    const range: [number, number] = [Math.min(ya, row.truth, Number.isFinite(mu) ? mu : ya), Math.max(yb, row.truth, Number.isFinite(mu) ? mu : yb)];
    gauges(ui.readout, [
      { label: `Law · ${law.target.label}`, unit, value: mu, lo: mu - law.sigma, hi: mu + law.sigma, truth: rec ? row.truth : null, truthLabel: 'real exam', range, digits: d },
      { label: 'Textbook rival', unit, value: tb, truth: rec ? row.truth : null, truthLabel: 'real exam', range, digits: d },
    ]);
    ui.readout.append(cmp, warn);
    if (rec) {
      const el = Math.abs(mu - row.truth), et = Math.abs(tb - row.truth);
      cmp.innerHTML = `On this real row the law misses by <b>${num(el)}</b>${unit ? ` ${unit}` : ''}, the textbook rival by <b>${num(et)}</b>. ${el < et ? 'The law is closer here.' : 'The rival is closer here.'}`;
    } else {
      cmp.innerHTML = `Inputs moved off the real row, so there is no truth to compare: this is what ${law.platform} believes.`;
    }
    const out = outOfRange(law, st.x);
    warn.textContent = out.length ? `Outside the simulated range: ${out.map((v) => law.var_info[v].symbol).join(', ')}. The law extrapolates there.` : '';
    ui.setStatus(`<span class="ok">●</span> law and rival evaluated ${2 * 181 + 2} times in <b>${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms</b> in your browser · ${law.title} on ${row.id}`);
  }
  const go = scheduler(run, 20);

  setLaw(0);
}
