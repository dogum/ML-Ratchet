// AirfoilNet live instrument: four real exam airfoils from the UIUC wind tunnel, read from their shape alone. Change the
// Reynolds number, or make the section thicker, thinner, more or less cambered, and the three-member network sweeps the
// angle of attack again in your browser: lift, drag and their 68 % bars, next to what the tunnel measured.
import type { InstrumentContext } from '../types.ts';
import { fetchPack } from '../../lib/nn/pack.ts';
import { cst, polar, reshape, type AExample, type AMeta, type Polar } from './net.ts';
import { button, canvas, gauges, gridLines, h, label, picker, scheduler, shell, slider, SCOPE, type Canvas2D } from '../kit.ts';

const RE_LO = 4e4, RE_HI = 6e5;   // the range the network was trained on
const reFmt = (re: number) => `${Math.round(re / 1e3)}k`;

/** The tunnel's up-sweep (until the largest angle), as the demo grades it. */
function upsweep(lift: (number | null)[][]) {
  let k = 0;
  lift.forEach((r, i) => { if ((r[0] as number) > (lift[k][0] as number)) k = i; });
  return lift.slice(0, k + 1).filter((r) => r[1] != null) as number[][];
}

export async function mount(ctx: InstrumentContext) {
  const [W, X] = await Promise.all([fetchPack<AMeta>(`${ctx.base}weights`), fetchPack<AExample[]>(`${ctx.base}examples`)]);
  const ex = X.meta;
  const ui = shell(ctx.root, {
    title: 'AirfoilNet',
    subtitle: 'an airfoil’s polar from its shape alone, against the wind tunnel',
    params: `${W.meta.params.toLocaleString('en')} weights in ${W.meta.n_members} members · matches Python to 1e-6`,
  });
  ctx.root.append(h('style', {}, `
    .af-note { margin: 0; font-size: 12px; line-height: 1.5; color: var(--scr-2ink); }
    .af-note b { font-weight: 500; color: var(--scr-ink); }
    .af-src { margin: 0; font-size: 10.5px; line-height: 1.45; color: var(--scr-3ink); }
  `));
  const st = { i: 0, re: ex[0].Re, thick: 1, camber: 1 };
  let pol: Polar | null = null;
  let p: number[] = ex[0].p;

  picker(ui.picker, ex.map((e, i) => ({ label: e.airfoil, sub: `tunnel · Re ${reFmt(e.Re)}`, value: i })), (i) => { st.i = i; reset(); }, 0);
  const plot = canvas(ui.screen, ctx.compact ? 1.55 : 1.45, (c) => draw(c));
  ui.screen.querySelector('canvas')?.setAttribute('aria-label', 'The airfoil shape, lift against angle of attack, and drag against angle of attack');

  const toRe = (t: number) => 10 ** (Math.log10(RE_LO) + t * (Math.log10(RE_HI) - Math.log10(RE_LO)));
  const fromRe = (re: number) => (Math.log10(re) - Math.log10(RE_LO)) / (Math.log10(RE_HI) - Math.log10(RE_LO));
  const sRe = slider(ui.controls, { label: 'Reynolds number', min: 0, max: 1, step: 0.005, value: fromRe(st.re), fmt: (t) => reFmt(toRe(t)),
    hint: 'the tunnel measured one; trained on 40k–600k', onInput: (t) => { st.re = toRe(t); go(); } });
  const sT = slider(ui.controls, { label: 'Thickness', min: 0.6, max: 1.5, step: 0.02, value: 1, fmt: (v) => (v === 1 ? 'as built' : `×${v.toFixed(2)}`),
    hint: 'scales the CST thickness about the camber line', onInput: (v) => { st.thick = v; go(); } });
  const sC = ctx.compact ? null : slider(ui.controls, { label: 'Camber', min: 0, max: 2, step: 0.05, value: 1, fmt: (v) => (v === 1 ? 'as built' : v === 0 ? 'none (symmetric)' : `×${v.toFixed(2)}`),
    hint: 'scales the camber line', onInput: (v) => { st.camber = v; go(); } });
  button(ui.controls, 'Back to the tested airfoil', () => reset());
  const note = h('p', { class: 'af-note' });
  const src = h('p', { class: 'af-src' });

  function reset() {
    const e = ex[st.i];
    st.re = e.Re; st.thick = 1; st.camber = 1;
    sRe.set(fromRe(e.Re)); sRe.input.parentElement!.querySelector('output')!.textContent = reFmt(e.Re);
    sT.set(1); sC?.set(1);
    go();
  }
  const asTested = () => Math.abs(st.re / ex[st.i].Re - 1) < 0.01 && st.thick === 1 && st.camber === 1;

  async function run() {
    ui.setBusy(true);
    await new Promise((r) => requestAnimationFrame(r));
    const e = ex[st.i];
    const t0 = performance.now();
    p = reshape(e.p, st.thick, st.camber);
    pol = polar(W, p, st.re);
    const ms = performance.now() - t0;
    plot.redraw();
    const L = upsweep(e.lift);
    const km = L.reduce((b, r, i) => (r[1] > L[b][1] ? i : b), 0);
    const D = e.drag;
    const dm = D.reduce((b, r, i) => (r[2] < D[b][2] ? i : b), 0);
    const k = pol.alpha.indexOf(pol.alpha_stall);
    let cdMin = Infinity, kd = 0;
    pol.cd.forEach((v, i) => { if (v < cdMin) { cdMin = v; kd = i; } });
    const fd = Math.exp(pol.lncd_sd[kd]);
    const rec = asTested();
    gauges(ui.readout, [
      { label: 'Maximum lift Cl max', value: pol.clmax, lo: pol.clmax - pol.cl_sd[k], hi: pol.clmax + pol.cl_sd[k], truth: rec ? L[km][1] : null, truthLabel: 'tunnel', range: [0.4, 2.0] },
      { label: 'Stall angle', unit: '°', value: pol.alpha_stall, truth: rec ? L[km][0] : null, truthLabel: 'tunnel', range: [0, 20], digits: 1 },
      { label: 'Minimum drag Cd', value: cdMin, lo: cdMin / fd, hi: cdMin * fd, truth: rec ? D[dm][2] : null, truthLabel: 'tunnel', range: [0.004, 0.08], digits: 4, log: true },
    ]);
    if (rec) {
      // mean |Cl error| before stall, at the tunnel's own angles (the exam's lift metric)
      const pre = L.filter((r) => r[0] <= L[km][0]);
      const P = polar(W, p, st.re, pre.map((r) => r[0]));
      const err = pre.reduce((s, r, i) => s + Math.abs(P.cl[i] - r[1]), 0) / pre.length;
      note.innerHTML = `Before stall the network’s lift misses the tunnel by <b>${err.toFixed(3)}</b> on average over ${pre.length} measured angles (exam mean for AirfoilNet: 0.091).`;
    } else {
      note.innerHTML = `The tunnel measured this airfoil only as built, at Re ${reFmt(e.Re)}: there is no truth for this input, only what the simulations taught the network.${st.re < RE_LO || st.re > RE_HI ? ' This Reynolds number is outside the training range.' : ''}`;
    }
    src.textContent = `${e.airfoil}: ${e.source}. CST fit to the coordinates, rms ${(e.cst_rms * 1000).toFixed(2)} ‰ chord.`;
    ui.readout.append(note, src);
    ui.stamp(ms, `${pol.alpha.length} angles × ${W.meta.n_members} members · ${e.airfoil} at Re ${reFmt(st.re)}`);
    ui.setBusy(false);
  }
  const go = scheduler(run, 30);

  function draw(c: Canvas2D) {
    const { ctx: g, w, h: hh } = c;
    g.fillStyle = SCOPE.bg;
    g.fillRect(0, 0, w, hh);
    if (!pol) return;
    const e = ex[st.i];
    const pad = 10;
    // ---- the shape the network reads (CST), the published coordinates faint behind it
    const shapeH = Math.round(hh * 0.2);
    const sx0 = pad + 30, sw = w - 2 * pad - 60;
    const SX = (x: number) => sx0 + x * sw, SY = (y: number) => pad + shapeH / 2 - y * sw;
    const xy = X.t[`xy${st.i}`].data;
    g.strokeStyle = SCOPE.faint; g.lineWidth = 1;
    g.beginPath();
    for (let k = 0; k < xy.length / 2; k++) { const x = SX(xy[2 * k]), y = SY(xy[2 * k + 1]); if (k) g.lineTo(x, y); else g.moveTo(x, y); }
    g.stroke();
    const n = 120, up: [number, number][] = [], lo: [number, number][] = [];
    for (let k = 0; k <= n; k++) { const x = 0.5 * (1 - Math.cos((Math.PI * k) / n)); const [yu, yl] = cst(p, x); up.push([x, yu]); lo.push([x, yl]); }
    g.beginPath();
    up.forEach(([x, y], k) => (k ? g.lineTo(SX(x), SY(y)) : g.moveTo(SX(x), SY(y))));
    for (let k = n; k >= 0; k--) g.lineTo(SX(lo[k][0]), SY(lo[k][1]));
    g.closePath();
    g.fillStyle = ctx.accent; g.globalAlpha = 0.25; g.fill(); g.globalAlpha = 1;
    g.strokeStyle = ctx.accent; g.lineWidth = 1.4; g.stroke();
    label(c, asTested() ? 'shape as built' : 'shape the network reads now', w - pad, pad + 6, SCOPE.text, 'right', 9);
    // ---- two panels: lift and drag against angle of attack
    const top = pad + shapeH + 10, bot = 26, gap = 46, padL = 40;
    const pw = (w - padL - gap - pad) / 2, ph = hh - top - bot;
    const A0 = -6, A1 = 20;
    const panel = (x0: number, title: string, yl: number, yh: number, log: boolean, ticksY: number[], fmtY: (v: number) => string,
      val: number[], loB: number[], hiB: number[], pts: number[][]) => {
      gridLines(c, x0, top, pw, ph, 13, 4);
      const PX = (a: number) => x0 + ((a - A0) / (A1 - A0)) * pw;
      const PY = (v: number) => { const t = log ? (Math.log10(v) - Math.log10(yl)) / (Math.log10(yh) - Math.log10(yl)) : (v - yl) / (yh - yl); return top + (1 - t) * ph; };
      for (const t of ticksY) label(c, fmtY(t), x0 - 5, PY(t), SCOPE.text, 'right', 9);
      for (const a of [-5, 0, 5, 10, 15, 20]) label(c, `${a}°`, PX(a), top + ph + 11, SCOPE.text, 'center', 9);
      label(c, title, x0 + 4, top + 8, SCOPE.faint, 'left', 9);
      g.save(); g.beginPath(); g.rect(x0, top, pw, ph); g.clip();
      g.beginPath();
      pol!.alpha.forEach((a, i) => (i ? g.lineTo(PX(a), PY(hiB[i])) : g.moveTo(PX(a), PY(hiB[i]))));
      for (let i = pol!.alpha.length - 1; i >= 0; i--) g.lineTo(PX(pol!.alpha[i]), PY(loB[i]));
      g.closePath(); g.fillStyle = ctx.accent; g.globalAlpha = 0.16; g.fill(); g.globalAlpha = 1;
      g.beginPath();
      pol!.alpha.forEach((a, i) => (i ? g.lineTo(PX(a), PY(val[i])) : g.moveTo(PX(a), PY(val[i]))));
      g.strokeStyle = ctx.accent; g.lineWidth = 2; g.stroke();
      g.strokeStyle = SCOPE.ink; g.lineWidth = 1.3; g.globalAlpha = asTested() ? 0.95 : 0.4;
      for (const [a, v] of pts) { g.beginPath(); g.arc(PX(a), PY(v), 3, 0, 7); g.stroke(); }
      g.globalAlpha = 1;
      g.restore();
      return { PX, PY };
    };
    const L = upsweep(e.lift);
    const cl = pol.cl, s = pol.cl_sd;
    const { PX } = panel(padL, 'lift Cl', -1, 2, false, [-1, -0.5, 0, 0.5, 1, 1.5, 2], (v) => v.toFixed(1),
      cl, cl.map((v, i) => v - s[i]), cl.map((v, i) => v + s[i]), L.map((r) => [r[0], r[1]]));
    // predicted stall
    g.strokeStyle = ctx.accent; g.setLineDash([3, 3]); g.globalAlpha = 0.7;
    g.beginPath(); g.moveTo(PX(pol.alpha_stall) + 0.5, top); g.lineTo(PX(pol.alpha_stall) + 0.5, top + ph); g.stroke();
    g.setLineDash([]); g.globalAlpha = 1;
    label(c, 'stall', PX(pol.alpha_stall) + 4, top + ph - 8, ctx.accent, 'left', 9);
    const cd = pol.cd, f = pol.lncd_sd.map(Math.exp);
    panel(padL + pw + gap, 'drag Cd (log)', 0.004, 0.3, true, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], (v) => String(v),
      cd, cd.map((v, i) => v / f[i]), cd.map((v, i) => v * f[i]), e.drag.map((r) => [r[0], r[2]]));
    label(c, 'angle of attack', padL + pw / 2, hh - 6, SCOPE.faint, 'center', 9);
    label(c, 'angle of attack', padL + pw + gap + pw / 2, hh - 6, SCOPE.faint, 'center', 9);
    label(c, '○ tunnel    — network ± 68%', w - pad, pad + shapeH, SCOPE.text, 'right', 9);
  }

  await run();
}
