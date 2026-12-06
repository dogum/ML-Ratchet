// GPSQuake live instrument: real held-out NGL daily GNSS exam stations (Noto 2024, Kamchatka 2025,
// Cascadia 2017-2023 ETS, and quiet seasonal stations), running the exact Physics-Kernel Gaussian Process
// live in the browser with honest physical perturbations.
import type { InstrumentContext } from '../types.ts';
import { fetchPack, type Pack } from '../../lib/nn/pack.ts';
import { predict, type GQMeta, type GQExample, type GQReading } from './net.ts';
import { shell, picker, slider, button, scheduler, gauges, probs, canvas, gridLines, label, rng, SCOPE, type Canvas2D } from '../kit.ts';

const COMP_NAMES = ['East', 'North', 'Up'] as const;

export async function mount(ctx: InstrumentContext) {
  const [W, X] = await Promise.all([
    fetchPack<GQMeta>(`${ctx.base}weights`),
    fetchPack<GQExample[]>(`${ctx.base}examples`),
  ]);
  show(ctx, W, X);
}

/** Build the instrument from packs already in memory (the site fetches them; the offline lab embeds them). */
export function show(ctx: InstrumentContext, W: Pack<GQMeta>, X: Pack<GQExample[]>) {
  const ex = X.meta;
  const nParams = Object.values(W.t).reduce((acc, t) => acc + t.data.length, 0);
  const ui = shell(ctx.root, {
    title: 'GPSQuake',
    subtitle: 'daily 3-component GNSS position (NGL IGS20) — held-out real exam stations, never seen in training',
    params: `${nParams} GP parameters · exact Cholesky + Woodbury marginal likelihood · matches Python to <1e-5`,
  });

  const st = { i: 0, postDays: 60, noiseMm: 0, spikeMm: 0, gapDays: 0, seed: 13 };
  let view: {
    t: Float64Array;
    y: Float64Array;
    r: GQReading | null;
  } = {
    t: new Float64Array(0),
    y: new Float64Array(0),
    r: null,
  };

  picker(
    ui.picker,
    ex.map((e, i) => ({
      label: `${e.station} · ${e.event}`,
      sub: e.truth_label,
      value: i,
    })),
    (i) => { st.i = i; run(); },
    st.i,
  );

  const plot = canvas(ui.screen, ctx.compact ? 2.1 : 1.75, (c) => draw(c));

  slider(ui.controls, {
    label: 'Post-event days available',
    min: 7, max: 60, step: 1, value: 60,
    fmt: (v) => `+${v} d`,
    hint: 'truncates daily positions after t = 0 + N days',
    onInput: (v) => { st.postDays = v; go(); },
  });
  slider(ui.controls, {
    label: 'Add daily GNSS noise',
    min: 0, max: 4.0, step: 0.25, value: 0,
    fmt: (v) => (v === 0 ? 'as recorded' : `σ ${v.toFixed(2)} mm`),
    hint: 'white jitter added to E/N (3× on Up); formal σ unchanged',
    onInput: (v) => { st.noiseMm = v; go(); },
  });
  if (!ctx.compact) {
    slider(ui.controls, {
      label: 'Inject 1-day GNSS glitch',
      min: 0, max: 100, step: 5, value: 0,
      fmt: (v) => (v === 0 ? 'none' : `+${v} mm at day −10`),
      hint: 'tests the isolated-blunder precision guard',
      onInput: (v) => { st.spikeMm = v; go(); },
    });
    slider(ui.controls, {
      label: 'Data gap after event',
      min: 0, max: 15, step: 1, value: 0,
      fmt: (v) => (v === 0 ? 'none' : `drop days 0..+${v - 1}`),
      hint: 'simulates telemetry outage right after rupture',
      onInput: (v) => { st.gapDays = v; go(); },
    });
    button(ui.controls, 'New noise draw', () => { st.seed++; go(); });
  }

  function makeInputs() {
    const i = st.i;
    const tRaw = X.t[`e${i}_t`].data;
    const yRaw = X.t[`e${i}_y`].data;
    const sRaw = X.t[`e${i}_sig`].data;
    const gen = rng(st.seed * 137 + i);

    const tList: number[] = [];
    const yList: number[] = [];
    const sList: number[] = [];

    for (let k = 0; k < tRaw.length; k++) {
      const tk = tRaw[k];
      if (tk > st.postDays) continue;
      if (st.gapDays > 0 && tk >= 0 && tk < st.gapDays) continue;
      tList.push(tk);
      let ye = yRaw[k * 3];
      let yn = yRaw[k * 3 + 1];
      let yu = yRaw[k * 3 + 2];
      if (st.noiseMm > 0) {
        ye += st.noiseMm * gen.n();
        yn += st.noiseMm * gen.n();
        yu += 3.0 * st.noiseMm * gen.n();
      }
      yList.push(ye, yn, yu);
      sList.push(sRaw[k * 3], sRaw[k * 3 + 1], sRaw[k * 3 + 2]);
    }

    if (st.spikeMm > 0 && tList.length > 0) {
      let bestK = -1;
      let bestDist = Infinity;
      for (let k = 0; k < tList.length; k++) {
        const d = Math.abs(tList[k] - -10.0);
        if (d < bestDist) {
          bestDist = d;
          bestK = k;
        }
      }
      if (bestK >= 0) yList[bestK * 3] += st.spikeMm;
    }

    return {
      t: Float64Array.from(tList),
      y: Float64Array.from(yList),
      s: Float64Array.from(sList),
    };
  }

  async function run() {
    ui.setBusy(true);
    await new Promise((r) => requestAnimationFrame(r));
    const e = ex[st.i];
    const inp = makeInputs();
    const t0 = performance.now();
    const r = predict(W, inp.t, inp.y, inp.s, true);
    const ms = performance.now() - t0;
    view = { t: inp.t, y: inp.y, r };
    plot.redraw();

    ui.readout.innerHTML = '';
    probs(ui.readout, 'Tectonic class', [
      { label: 'Earthquake step', p: r.probs[1], truth: e.class_id === 1 },
      { label: 'Slow-slip ramp', p: r.probs[2], truth: e.class_id === 2 },
      { label: 'Seasonal / noise only', p: r.probs[0], truth: e.class_id === 0 },
    ]);

    const tHoriz = e.has_truth ? e.truth_horiz_mm : null;
    const tVec = e.has_truth && e.truth_mm ? e.truth_mm : null;
    const maxH = Math.max(25, (r.horiz_mm + r.horiz_sigma_mm) * 1.25, tHoriz != null ? tHoriz * 1.25 : 0);
    const maxC = (c: number) =>
      Math.max(
        18,
        (Math.abs(r.disp_mm[c]) + r.sigma_mm[c]) * 1.35,
        tVec != null ? Math.abs(tVec[c]) * 1.35 : 0,
      );
    const rE = maxC(0);
    const rN = maxC(1);
    const rU = maxC(2);

    gauges(ui.readout, [
      {
        label: 'Horizontal offset', unit: 'mm',
        value: r.horiz_mm,
        lo: Math.max(0, r.horiz_mm - r.horiz_sigma_mm),
        hi: r.horiz_mm + r.horiz_sigma_mm,
        truth: tHoriz,
        truthLabel: e.source,
        range: [0, maxH],
        digits: 1,
      },
      {
        label: 'East offset', unit: 'mm',
        value: r.disp_mm[0],
        lo: r.disp_mm[0] - r.sigma_mm[0],
        hi: r.disp_mm[0] + r.sigma_mm[0],
        truth: tVec ? tVec[0] : null,
        truthLabel: e.source,
        range: [-rE, rE],
        digits: 1,
      },
      {
        label: 'North offset', unit: 'mm',
        value: r.disp_mm[1],
        lo: r.disp_mm[1] - r.sigma_mm[1],
        hi: r.disp_mm[1] + r.sigma_mm[1],
        truth: tVec ? tVec[1] : null,
        truthLabel: e.source,
        range: [-rN, rN],
        digits: 1,
      },
      {
        label: 'Up offset', unit: 'mm',
        value: r.disp_mm[2],
        lo: r.disp_mm[2] - r.sigma_mm[2],
        hi: r.disp_mm[2] + r.sigma_mm[2],
        truth: tVec ? tVec[2] : null,
        truthLabel: e.source,
        range: [-rU, rU],
        digits: 1,
      },
    ]);

    const bfStr = `ln BF eq ${r.log_bf_eq >= 0 ? '+' : ''}${r.log_bf_eq.toFixed(1)} · sse ${r.log_bf_sse >= 0 ? '+' : ''}${r.log_bf_sse.toFixed(1)}`;
    ui.stamp(ms, `${e.station} (${e.event_date}) · ${inp.t.length} d · ${bfStr}`);
    ui.setBusy(false);
  }
  const go = scheduler(run, 35);

  function draw(c: Canvas2D) {
    const { ctx: g, w, h } = c;
    g.fillStyle = SCOPE.bg;
    g.fillRect(0, 0, w, h);

    const padL = 44, padR = 12, top = 16, bot = 22, gapY = 8;
    const iw = w - padL - padR;
    const ih = h - top - bot;
    const rowH = (ih - 2 * gapY) / 3;
    const tMin = -365, tMax = 60;
    const xs = (t: number) => padL + ((t - tMin) / (tMax - tMin)) * iw;

    const dec = view.r?.decomposition;
    if (!dec) return;

    const m = dec.tNodes.length;
    for (let comp = 0; comp < 3; comp++) {
      const y0 = top + comp * (rowH + gapY);
      gridLines(c, padL, y0, iw, rowH, 7, 2);

      // Robust display scale per component (centered on GP decomposition so spikes don't crush trace)
      const vals: number[] = [];
      for (let i = 0; i < m; i++) {
        vals.push(dec.bgTotal[comp][i] + dec.tectonicMean[comp][i]);
        vals.push(dec.bgSeasonal[comp][i]);
        vals.push(dec.yNodes[comp][i]);
      }
      vals.sort((a, b) => a - b);
      const loQ = vals[Math.floor(vals.length * 0.02)] ?? -10;
      const hiQ = vals[Math.floor(vals.length * 0.98)] ?? 10;
      let yMin = Math.min(loQ, 0);
      let yMax = Math.max(hiQ, 0);
      for (let i = 0; i < m; i++) {
        const tot = dec.bgTotal[comp][i] + dec.tectonicMean[comp][i];
        if (tot < yMin) yMin = tot;
        if (tot > yMax) yMax = tot;
      }
      const span = Math.max(yMax - yMin, comp < 2 ? 12 : 24);
      const pad = span * 0.16;
      const vLo = yMin - pad;
      const vHi = yMax + pad;
      const ys = (v: number) => y0 + rowH - ((Math.max(vLo, Math.min(vHi, v)) - vLo) / (vHi - vLo)) * rowH;

      // Vertical day-0 line
      const x0 = xs(0);
      g.strokeStyle = 'rgba(235,230,216,0.32)';
      g.lineWidth = 1;
      g.setLineDash([3, 3]);
      g.beginPath();
      g.moveTo(x0, y0);
      g.lineTo(x0, y0 + rowH);
      g.stroke();
      g.setLineDash([]);

      // Shaded truncation / gap zones
      if (st.postDays < 60) {
        g.fillStyle = 'rgba(235,230,216,0.05)';
        g.fillRect(xs(st.postDays), y0, xs(60) - xs(st.postDays), rowH);
      }

      // GP background +/- 1 sigma uncertainty ribbon around total posterior (bg + tectonic)
      g.fillStyle = 'rgba(235,230,216,0.10)';
      g.beginPath();
      for (let i = 0; i < m; i++) {
        const px = xs(dec.tNodes[i]);
        const py = ys(dec.bgTotal[comp][i] + dec.tectonicMean[comp][i] + dec.bgStd[comp][i]);
        if (i === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      }
      for (let i = m - 1; i >= 0; i--) {
        const px = xs(dec.tNodes[i]);
        const py = ys(dec.bgTotal[comp][i] + dec.tectonicMean[comp][i] - dec.bgStd[comp][i]);
        g.lineTo(px, py);
      }
      g.closePath();
      g.fill();

      // Raw GP observation nodes (muted dots)
      g.fillStyle = 'rgba(235,230,216,0.45)';
      for (let i = 0; i < m; i++) {
        const px = xs(dec.tNodes[i]);
        const py = ys(dec.yNodes[comp][i]);
        g.fillRect(px - 1.1, py - 1.1, 2.2, 2.2);
      }

      // Smooth GP seasonal + trend background (dashed light ink)
      g.strokeStyle = 'rgba(235,230,216,0.58)';
      g.lineWidth = 1.1;
      g.setLineDash([4, 3]);
      g.beginPath();
      for (let i = 0; i < m; i++) {
        const px = xs(dec.tNodes[i]);
        const py = ys(dec.bgSeasonal[comp][i]);
        if (i === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      }
      g.stroke();
      g.setLineDash([]);

      // Full GP posterior (seasonal + colored + separated tectonic step/ramp) in accent color
      g.strokeStyle = ctx.accent;
      g.lineWidth = 1.8;
      g.beginPath();
      for (let i = 0; i < m; i++) {
        const px = xs(dec.tNodes[i]);
        const py = ys(dec.bgTotal[comp][i] + dec.tectonicMean[comp][i]);
        if (i === 0) g.moveTo(px, py);
        else g.lineTo(px, py);
      }
      g.stroke();

      // Axis labels
      label(c, COMP_NAMES[comp], padL + 6, y0 + 10, SCOPE.ink, 'left', 10);
      label(c, `${vHi >= 0 ? '+' : ''}${Math.round(vHi)}`, padL - 5, y0 + 6, SCOPE.faint, 'right', 9);
      label(c, `${vLo >= 0 ? '+' : ''}${Math.round(vLo)}`, padL - 5, y0 + rowH - 5, SCOPE.faint, 'right', 9);
      const dStr = `${view.r!.disp_mm[comp] >= 0 ? '+' : ''}${view.r!.disp_mm[comp].toFixed(1)} ± ${view.r!.sigma_mm[comp].toFixed(1)} mm`;
      label(c, dStr, padL + iw - 5, y0 + 10, ctx.accent, 'right', 10);
    }

    // Bottom time axis
    const ticks = [-360, -270, -180, -90, 0, 60];
    for (const tk of ticks) {
      label(c, tk === 0 ? 't=0' : `${tk}d`, xs(tk), h - 9, tk === 0 ? SCOPE.ink : SCOPE.text, 'center', 9);
    }
    label(c, 'dashed: GP seasonal · solid: GP + tectonic', padL + iw, 8, SCOPE.faint, 'right', 9);
  }

  run();
}
