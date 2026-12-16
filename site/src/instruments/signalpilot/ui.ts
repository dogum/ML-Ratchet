// SignalPilot: "Run the lights". The visitor runs the Zurich junction for one simulated hour, second by second, through
// the same action mask and safety shield as the network. SignalPilot and actuated control run the same hour on
// identical arrivals (three copies of the env, one seed), so the scoreboard compares like with like.
// The simulator is TrafficSim's C compiled to WebAssembly (sp_env.wasm); the network is net.ts; actuated is actuated.ts.
// The hours are simulated from January's hourly averages: the Zurich data's licence keeps the raw logs off the site,
// so the real controller appears only as its published January figure, never as if it ran this hour.
import { fetchPack } from '../../lib/nn/pack.ts';
import type { InstrumentContext } from '../types.ts';
import { shell, picker, slider, button, canvas, h, probs } from '../kit.ts';
import { loadSim, Env, drawVehicles, outside, type SimModule } from './env.ts';
import { loadNet, Policy, probabilities, type Net, type WMeta } from './net.ts';
import { Actuated, type ActuatedParams } from './actuated.ts';
import { Junction, drawChart, STAGE_COLORS, type SiteMeta } from './draw.ts';

interface Score { delay_s: number; vehicles_out: number; tram_delay_s: number; shield_share: number }
interface Jan { delay_s: number; tram_delay_s: number; vehicles: number }
interface ExMeta {
  site: SiteMeta;
  examples: { file: string; stratum: string; seed: number; start_hour: number; weekend: boolean; demand_scale: number; signalpilot: Score; actuated: Score }[];
  january: { what: string; logged: Jan; actuated: Jan; signalpilot: Jan };
  exam: { what: string; logged_inflated_by: string; logged: Jan; actuated: Jan; signalpilot: Jan; webster: Jan;
          max_pressure: Jan; equal_splits: Jan; clairvoyant: Jan };
  actuated: ActuatedParams;
  sandbox: { seed_base: number; rule: string };
  shield: { max_wait_s: number; max_wait_tram_s: number };
  scale_range: [number, number];
}

const HOUR = 3600;
const WHO = ['You', 'SignalPilot', 'Actuated'];
const STAGE_SHORT = ['N–S', 'E–W', 'Trams', 'Walk', 'Tram S'];
const STAGE_LONG = [
  'north–south cars and bikes, the northbound tram, people crossing the west and east legs',
  'east–west cars and bikes, people crossing the north and south legs',
  'both trams, people crossing the west and east legs',
  'people crossing the north, east and south legs',
  'the southbound tram, people crossing the north and east legs',
];
const SPEEDS = [1, 2, 5, 10, 20, 50, 100, 200, 500];
// SPStats fields (env.ts STATS)
const DSUM = 2, NEXIT = 3, TSUM = 4, NTRAM = 5, SHIELD = 8;

export async function mount(ctx: InstrumentContext) {
  const [wasm, weights, ex] = await Promise.all([
    fetch(ctx.base + 'sp_env.wasm').then((r) => { if (!r.ok) throw new Error('could not load sp_env.wasm'); return r.arrayBuffer(); }),
    fetchPack<WMeta>(ctx.base + 'weights'),
    // the page needs only the examples' manifest (its meta); examples.bin holds the parity test's inputs
    fetch(ctx.base + 'examples.json').then((r) => { if (!r.ok) throw new Error('could not load examples.json'); return r.json() as Promise<{ meta: ExMeta }>; }),
  ]);
  show(ctx, await loadSim(wasm), loadNet(weights), ex.meta, (weights.meta as unknown as { n_weights: number }).n_weights);
}

interface Setup { hour: number; weekend: number; scale: number; seed: number; example: number }

/** One simulated hour, three controllers in lockstep on identical arrivals. */
class Hour {
  readonly envs: Env[];
  readonly setup: Setup;
  private pol: Policy;
  private adv: Policy;
  private act: Actuated;
  readonly delay = [0, 1, 2].map(() => new Float32Array(HOUR + 1).fill(NaN));
  readonly stage = [0, 1, 2].map(() => new Int8Array(HOUR).fill(-1));
  t = 0;
  pending: number | null = null;      // the stage the visitor asked for, sent as soon as the mask allows it
  advice: number[] = [1, 0, 0, 0, 0, 0];
  spProbs: number[] = [1, 0, 0, 0, 0, 0];
  shieldAt = -1;                       // when the shield last overrode the visitor
  netMs = 0; stepMs = 0; steps = 0;
  stats: Float64Array[];
  constructor(sim: SimModule, net: Net, params: ActuatedParams, s: Setup) {
    this.setup = s;
    this.envs = [0, 1, 2].map(() => new Env(sim, { hour: s.hour, weekend: s.weekend, scale: s.scale, seed: s.seed }));
    this.envs.forEach((e) => e.reset());
    this.pol = new Policy(net);
    this.adv = new Policy(net);
    this.act = new Actuated(params);
    this.stats = this.envs.map((e) => e.statsArray());
  }
  get over() { return this.t >= HOUR || this.envs[0].done(); }
  destroy() { this.envs.forEach((e) => e.destroy()); }
  step() {
    const [e0, e1, e2] = this.envs;
    const t0 = performance.now();
    const m0 = e0.mask(), m1 = e1.mask(), m2 = e2.mask();
    // your junction: the pending request, once allowed; SignalPilot's advice for it (not applied)
    this.advice = probabilities(this.adv.forward(e0.obs()).logits, m0);
    let a0 = 0;
    if (this.pending !== null) {
      if (e0.target() === this.pending) this.pending = null;
      else if (m0[this.pending + 1]) a0 = this.pending + 1;
    }
    const tn = performance.now();
    const r1 = this.pol.act(e1.obs(), m1);
    this.netMs += performance.now() - tn;
    this.spProbs = probabilities(r1.logits, m1);
    const a2 = this.act.act(e2, m2);
    e0.step(a0); e1.step(r1.action); e2.step(a2);
    if (this.pending !== null && e0.target() === this.pending) this.pending = null;
    for (let k = 0; k < 3; k++) {
      const s = this.envs[k].statsArray();
      if (k === 0 && s[SHIELD] > this.stats[0][SHIELD]) this.shieldAt = this.t;
      this.stats[k] = s;
      this.delay[k][this.t + 1] = s[NEXIT] > 0 ? s[DSUM] / s[NEXIT] : NaN;
      this.stage[k][this.t] = this.envs[k].stage();
    }
    this.t++;
    this.stepMs += performance.now() - t0;
    this.steps++;
  }
}

function show(ctx: InstrumentContext, sim: SimModule, net: Net, M: ExMeta, nWeights: number) {
  const ui = shell(ctx.root, {
    title: 'SignalPilot',
    subtitle: 'run the lights: you, SignalPilot and actuated control on the same simulated hour',
    params: `${nWeights.toLocaleString('en-US')} weights`,
  });
  const accent = ctx.accent;
  const COLORS = ['#ebe6d8', accent, '#9aa5b1'];
  ctx.root.classList.add('sp-lights');
  ctx.root.style.setProperty('--c', accent);
  ctx.root.tabIndex = 0;
  ctx.root.append(h('style', {}, `
    .sp-lights:focus { outline: none; }
    .sp-lights .sp-views { display: flex; gap: 4px; padding: 6px 8px 0; }
    .sp-lights .sp-views button { all: unset; cursor: pointer; padding: 3px 8px; border-radius: 3px; font: 10.5px/1.4 var(--mono, monospace); color: var(--scr-2ink); border: 1px solid var(--scr-rule); }
    .sp-lights .sp-views button[aria-pressed="true"] { color: var(--scr); background: var(--k); border-color: var(--k); }
    .sp-lights .sp-stages { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; }
    .sp-lights .sp-stage { all: unset; box-sizing: border-box; cursor: pointer; padding: 7px 8px 6px; border-radius: 4px; border: 1px solid var(--scr-rule); border-top: 3px solid var(--k); font: 11px/1.25 var(--mono, monospace); color: var(--scr-ink); display: flex; flex-direction: column; gap: 2px; min-width: 0; }
    .sp-lights .sp-stage small { font-size: 9px; color: var(--scr-3ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .sp-lights .sp-stage[data-cur="1"] { background: color-mix(in srgb, var(--k) 22%, transparent); border-color: var(--k); }
    .sp-lights .sp-stage[data-next="1"] { border-style: dashed; border-color: var(--k); }
    .sp-lights .sp-stage[data-pend="1"] { animation: sp-blink 0.8s steps(2) infinite; }
    .sp-lights .sp-stage[data-ok="0"] { opacity: 0.55; }
    .sp-lights .sp-stage:focus-visible { outline: 1px solid var(--c); }
    @keyframes sp-blink { 50% { background: color-mix(in srgb, var(--k) 30%, transparent); } }
    .sp-lights .sp-row { grid-column: 1 / -1; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .sp-lights .sp-row .inst-btn { align-self: center; }
    .sp-lights .sp-row .inst-btn[aria-pressed="true"] { border-color: var(--c); color: var(--c); }
    .sp-lights .sp-now { font: 11px/1.5 var(--mono, monospace); color: var(--scr-2ink); }
    .sp-lights .sp-now b { color: var(--scr-ink); font-weight: 600; }
    .sp-lights .sp-tbl { width: 100%; border-collapse: collapse; font: 11px/1.45 var(--mono, monospace); color: var(--scr-2ink); }
    .sp-lights .sp-tbl th { font-weight: 400; text-align: right; padding: 2px 0 2px 6px; font-size: 9.5px; color: var(--scr-3ink); }
    .sp-lights .sp-tbl td { padding: 2px 0 2px 6px; text-align: right; color: var(--scr-ink); white-space: nowrap; }
    .sp-lights .sp-tbl td:first-child, .sp-lights .sp-tbl th:first-child { text-align: left; padding-left: 0; }
    .sp-lights .sp-tbl td:first-child i { display: inline-block; width: 10px; height: 3px; margin: 0 6px 2px 0; background: var(--k); vertical-align: middle; }
    .sp-lights .sp-tbl td.big { font-size: 13px; font-weight: 600; }
    .sp-lights .sp-tbl tr.real td { color: var(--scr-2ink); border-top: 1px solid var(--scr-rule); padding-top: 5px; }
    .sp-lights .sp-tbl tr.real td.big { font-weight: 400; }
    .sp-lights .sp-h { font: 10px/1.4 var(--mono, monospace); text-transform: uppercase; letter-spacing: .06em; color: var(--scr-2ink); margin: 0 0 4px; }
    .sp-lights .sp-note { font-size: 12px; line-height: 1.5; color: var(--scr-2ink); margin: 0; }
    .sp-lights .sp-note b { color: var(--scr-ink); font-weight: 600; }
    .sp-lights .sp-msg { padding: 8px 10px; border-left: 2px solid var(--c); font-size: 12px; line-height: 1.5; color: var(--scr-ink); background: rgba(235,230,216,.04); }
    .sp-lights .sp-msg:empty { display: none; }
    .sp-lights .sp-sim { font-size: 11.5px; line-height: 1.5; color: var(--scr-3ink); border-top: 1px solid var(--scr-rule); padding-top: 8px; }
    @media (max-width: 640px) { .sp-lights .sp-stages { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  `));

  // ---- state
  const ex = M.examples;
  let mine = { hour: 8, weekend: 0, scale: -1, k: 0 };
  let choice = -1;                      // -1 your hour, else an example hour
  let view = 0;                         // which junction the scope shows
  let speedIx = 2, playing = false;
  let run: Hour;
  let prevSnap: Map<number, number> | null = null, phi = 1, acc = 0, lastFrame = 0, raf = 0, lastPaint = 0;
  const J = new Junction(M.site);

  function setupFor(): Setup {
    if (choice >= 0) return { hour: -1, weekend: -1, scale: -1, seed: ex[choice].seed, example: choice };
    return { hour: mine.hour, weekend: mine.weekend, scale: mine.scale, seed: M.sandbox.seed_base + mine.k, example: -1 };
  }
  function restart() {
    run?.destroy();
    run = new Hour(sim, net, M.actuated, setupFor());
    prevSnap = null; phi = 1; acc = 0;
    setPlaying(false);
    paint(true);
  }

  // ---- picker: your hour, or one of the three example hours (validation bank, recorded in Python)
  const hh = (n: number) => `${String(n).padStart(2, '0')}:00`;
  picker(ui.picker, [
    { label: 'Your hour', sub: 'pick the clock hour and the day', value: -1 },
    ...ex.map((e, i) => ({ label: `${e.stratum} · ${hh(e.start_hour)}`, sub: `${e.weekend ? 'weekend' : 'weekday'} · recorded in Python`, value: i })),
  ], (v) => { choice = v; setMineEnabled(); restart(); });

  // ---- screen: which junction, the junction, the chart
  const views = h('div', { class: 'sp-views', role: 'group', 'aria-label': 'Junction shown' });
  const viewBtns = WHO.map((w, k) => {
    const b = h('button', { type: 'button', style: `--k:${COLORS[k]}` }, k === 0 ? 'your junction' : `${w}’s`);
    b.addEventListener('click', () => { view = k; prevSnap = null; viewBtns.forEach((x, j) => x.setAttribute('aria-pressed', String(j === view))); paint(true); });
    views.append(b);
    return b;
  });
  viewBtns[0].setAttribute('aria-pressed', 'true');
  ui.screen.append(views);
  const scope = canvas(ui.screen, ctx.compact ? 1.25 : 1.0, (c) => {
    if (!run) return;
    const e = run.envs[view];
    const st = e.stage(), tg = e.target();
    J.draw(c, {
      signals: e.signals(), loops: e.loops(), veh: drawVehicles(e), prev: prevSnap, phi, outside: outside(e),
      clock: clock(e),
      stageLine: `stage ${st + 1} ${STAGE_SHORT[st]}` + (tg !== st ? ` → ${tg + 1} ${STAGE_SHORT[tg]} (changing)` : ''),
      accent: COLORS[view] === '#ebe6d8' ? accent : COLORS[view], compact: ctx.compact,
    });
  });
  const chart = ctx.compact ? null : canvas(ui.screen, ui.screen.getBoundingClientRect().width < 520 ? 2.2 : 3.6, (c) => {
    if (!run) return;
    drawChart(c, { delay: run.delay, stage: run.stage, t: run.t, names: WHO, colors: COLORS, accent, january: M.january.logged.delay_s });
  });

  // ---- controls: the stages, then play, speed, the hour
  const stageRow = h('div', { class: 'sp-stages', role: 'group', 'aria-label': 'Your junction: hold or ask for a stage' });
  const stageBtns = [-1, 0, 1, 2, 3, 4].map((k) => {
    const name = k < 0 ? 'Hold' : `${k + 1} ${STAGE_SHORT[k]}`;
    const sub = k < 0 ? 'keep this stage' : M.site.stages[k].groups.map((g) => g + 1).join(' ');
    const b = h('button', { type: 'button', class: 'sp-stage', style: `--k:${k < 0 ? 'rgba(235,230,216,.5)' : STAGE_COLORS[k]}`,
      title: k < 0 ? 'Hold the current stage (cancels a request) · key 0' : `Signal groups ${sub}: ${STAGE_LONG[k]} · key ${k + 1}` },
    h('span', {}, name), h('small', {}, k < 0 ? sub : `sg ${sub}`));
    b.addEventListener('click', () => ask(k));
    stageRow.append(b);
    return b;
  });
  ui.controls.append(stageRow);
  function ask(k: number) {
    if (run.over) return;
    run.pending = k < 0 ? null : k;
    if (!playing) setPlaying(true);
    paint(true);
  }

  const row = h('div', { class: 'sp-row' });
  ui.controls.append(row);
  const playBtn = button(row, 'play', () => { if (run.over) restart(); setPlaying(!playing); });
  button(row, 'restart', () => restart());
  const now = h('span', { class: 'sp-now' });
  row.append(now);
  slider(ui.controls, {
    label: 'Speed', min: 0, max: SPEEDS.length - 1, step: 1, value: speedIx,
    fmt: (v) => `×${SPEEDS[v]} · ${fmtDur(HOUR / SPEEDS[v])} an hour`,
    onInput: (v) => { speedIx = v; },
  });
  const mineCtl = h('div', { style: 'display:contents' });
  ui.controls.append(mineCtl);
  const hourSl = slider(mineCtl, {
    label: 'Clock hour', min: 0, max: 23, step: 1, value: mine.hour, fmt: (v) => `${hh(v)}–${hh((v + 1) % 24)}`,
    onInput: (v) => { mine.hour = v; restart(); },
  });
  const demandSl = slider(mineCtl, {
    label: 'Demand', min: 0.65, max: 1.4, step: 0.05, value: 0.65,
    fmt: (v) => (v < 0.675 ? 'drawn' : `×${v.toFixed(2)} January mean`),
    hint: `drawn: from the seed, within January’s 5–95 % range (×${M.scale_range[0].toFixed(2)}–${M.scale_range[1].toFixed(2)})`,
    onInput: (v) => { mine.scale = v < 0.675 ? -1 : Math.round(v * 100) / 100; restart(); },
  });
  const dayRow = h('div', { class: 'sp-row' });
  mineCtl.append(dayRow);
  const dayBtns = ['weekday', 'weekend'].map((d, i) => {
    const b = button(dayRow, d, () => { mine.weekend = i; dayBtns.forEach((x, j) => x.setAttribute('aria-pressed', String(j === i))); restart(); });
    return b;
  });
  dayBtns[0].setAttribute('aria-pressed', 'true');
  const newBtn = button(dayRow, 'another hour', () => { mine.k = (mine.k + 1) % 1000; restart(); });
  const seedNote = h('span', { class: 'sp-now' });
  dayRow.append(seedNote);
  function setMineEnabled() {
    const off = choice >= 0;
    for (const el of [hourSl.input, demandSl.input, ...dayBtns, newBtn]) (el as HTMLInputElement).disabled = off;
    for (const el of mineCtl.children) (el as HTMLElement).style.opacity = off ? '0.4' : '';
  }

  // ---- readout
  const board = h('div');
  const advice = h('div');
  const msg = h('div', { class: 'sp-msg', 'aria-live': 'polite' });
  const janBox = h('div');
  const simNote = h('p', { class: 'sp-sim' });
  ui.readout.append(board, msg, advice);
  if (!ctx.compact) ui.readout.append(janBox);
  ui.readout.append(simNote);
  const J0 = M.january, X = M.exam;
  janBox.innerHTML = `<div class="sp-h">Real demand, replayed (published)</div>
    <p class="sp-note">The exam, run once on 558 hours of February 2019 demand rebuilt from the loops and replayed in the simulator,
    the same arrivals for each: SignalPilot <b>${X.signalpilot.delay_s.toFixed(1)}</b>, Webster fixed time <b>${X.webster.delay_s.toFixed(1)}</b>,
    actuated <b>${X.actuated.delay_s.toFixed(1)}</b>, max-pressure <b>${X.max_pressure.delay_s.toFixed(1)}</b> s per vehicle.
    January (development): SignalPilot <b>${J0.signalpilot.delay_s.toFixed(1)}</b>, actuated <b>${J0.actuated.delay_s.toFixed(1)}</b>.
    The real controller’s own logged timing, replayed, gets ${J0.logged.delay_s.toFixed(1)} in January and ${X.logged.delay_s.toFixed(1)} in February,
    but those figures are inflated by ${X.logged_inflated_by}.</p>`;
  simNote.innerHTML = `These hours are <b>simulated</b>: arrivals are drawn from January 2019’s hourly averages at this junction
    (aggregate counts per movement), not replayed from the logs. The Zurich data’s licence (in copyright, non-commercial) keeps
    the raw records off this site, so the real controller cannot run here; its row is January’s published figure, not this hour.
    The same safety shield sits under all three: it gives trams priority as the real controller does and serves any group
    that has waited ${M.shield.max_wait_s} s (trams ${M.shield.max_wait_tram_s} s), whoever is in charge.`;

  // ---- the loop
  function setPlaying(p: boolean) {
    playing = p && !run.over;
    playBtn.textContent = playing ? 'pause' : run.over ? 'again' : 'play';
    cancelAnimationFrame(raf);
    if (playing) { lastFrame = performance.now(); raf = requestAnimationFrame(frame); }
  }
  function snapshot(e: Env) {
    const v = drawVehicles(e), m = new Map<number, number>();
    for (let i = 0; i < v.length; i += 7) m.set(v[i + 6], J.routePos(v[i], v[i + 1], v[i + 5]));
    return m;
  }
  function frame(nowMs: number) {
    if (!playing) return;
    const dt = Math.min(0.25, (nowMs - lastFrame) / 1000);
    lastFrame = nowMs;
    acc += dt * SPEEDS[speedIx];
    const n = Math.floor(acc);
    acc -= n;
    const t0 = performance.now();
    for (let i = 0; i < n && !run.over; i++) {
      prevSnap = n <= 3 ? snapshot(run.envs[view]) : null;
      run.step();
      if (performance.now() - t0 > 40) { acc = 0; break; }   // the browser cannot keep up: drop the backlog
    }
    phi = prevSnap ? Math.min(1, acc) : 1;
    paint(false);
    if (run.over) { setPlaying(false); finish(); return; }
    raf = requestAnimationFrame(frame);
  }

  function paint(full: boolean) {
    scope.redraw();
    const t = performance.now();
    if (!full && t - lastPaint < 200) return;
    lastPaint = t;
    chart?.redraw();
    readout();
  }

  function clock(e: Env) {
    const s = Math.round(e.time()), h0 = e.hour0();
    const H = (h0 + Math.floor(s / 3600)) % 24, m = Math.floor((s % 3600) / 60), sec = s % 60;
    return `${String(H).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')} · ${e.weekend() ? 'weekend' : 'weekday'}`;
  }

  function queue(e: Env) {
    const v = drawVehicles(e);
    let q = 0;
    for (let i = 0; i < v.length; i += 7) if (M.site.lanes[v[i]].kind !== 1 && v[i + 2] < 2) q++;
    return q + outside(e).reduce((a, b) => a + b, 0);
  }

  function readout() {
    const e0 = run.envs[0], st = e0.stage(), tg = e0.target(), m = e0.mask();
    stageBtns.forEach((b, i) => {
      const k = i - 1;
      b.dataset.cur = String(k >= 0 && k === st ? 1 : 0);
      b.dataset.next = String(k >= 0 && k === tg && tg !== st ? 1 : 0);
      b.dataset.pend = String(k >= 0 && k === run.pending ? 1 : 0);
      b.dataset.ok = String(m[i]);
    });
    now.innerHTML = `<b>${clock(e0)}</b> · ${run.t} of ${HOUR} s` + (run.pending !== null ? ` · asked for ${run.pending + 1} ${STAGE_SHORT[run.pending]}` : '');
    const s = run.setup;
    seedNote.textContent = choice >= 0 ? '' : `hour ${mine.k + 1} · seed ${s.seed}`;
    const rows = run.stats.map((x, k) => {
      const d = x[NEXIT] > 0 ? x[DSUM] / x[NEXIT] : NaN, td = x[NTRAM] > 0 ? x[TSUM] / x[NTRAM] : NaN;
      return `<tr style="--k:${COLORS[k]}"><td><i></i>${WHO[k]}</td><td class="big">${f1(d)}</td><td>${x[NEXIT]}</td>
        <td>${queue(run.envs[k])}</td><td>${f1(td)}</td><td>${x[SHIELD]}</td></tr>`;
    }).join('');
    board.innerHTML = `<div class="sp-h">Average delay per vehicle so far · ${fmtDur(run.t)}</div>
      <table class="sp-tbl"><tr><th></th><th>s/veh</th><th>out</th><th>queue</th><th>tram</th><th>shield</th></tr>${rows}
      <tr class="real"><td><i style="background:none;border-top:1px dashed var(--scr-2ink)"></i>Real controller*</td><td class="big">${M.january.logged.delay_s.toFixed(1)}</td><td></td><td></td><td>${M.january.logged.tram_delay_s.toFixed(1)}</td><td></td></tr></table>
      <p class="sp-note" style="margin-top:4px">* January’s published figure on real demand: it did not run this hour, and it is inflated: the west approach has no working loop, so its traffic is simulated.</p>
      <p class="sp-note" style="margin-top:6px">Delay: seconds lost against free flow by each car and bicycle that has left, from the
      first arrival. Queue: vehicles stopped on the approaches now. Shield: decisions it overrode. Trams are scored apart.</p>`;
    if (!ctx.compact) {
      const lab = ['hold', ...STAGE_SHORT.map((x, i) => `${i + 1} ${x}`)];
      probs(advice, 'SignalPilot’s advice for your junction now', lab.map((l, i) => ({ label: l, p: run.advice[i] })));
    }
    if (!run.over) {
      const sh = run.shieldAt >= 0 && run.t - run.shieldAt < 8;
      msg.innerHTML = sh ? `The shield stepped in at your junction: tram priority, a group at its ${M.shield.max_wait_s} s limit (trams ${M.shield.max_wait_tram_s} s), or a change that would have pushed one past it.`
        : run.t === 0 ? 'Press play, or ask for a stage (keys 1–5; 0 holds). A request is sent as soon as the mask allows: after the current stage’s minimum green, and never mid-change.'
          : '';
    }
    const ms = run.steps ? run.stepMs / run.steps : 0, nn = run.steps ? run.netMs / run.steps : 0;
    ui.stamp(nn, `simulator + both networks + actuated: ${ms.toFixed(2)} ms per simulated second`);
  }

  function finish() {
    readout();
    const d = run.stats.map((x) => (x[NEXIT] > 0 ? x[DSUM] / x[NEXIT] : NaN));
    let txt = `Hour over. You ${f1(d[0])}, SignalPilot ${f1(d[1])}, actuated ${f1(d[2])} s per vehicle.`;
    if (choice >= 0) {
      const e = ex[choice], same = (a: number, b: number) => Math.abs(Math.round(a * 1000) / 1000 - b) < 5e-4;
      txt += ` Recorded in Python for this hour: SignalPilot ${e.signalpilot.delay_s.toFixed(3)}, actuated ${e.actuated.delay_s.toFixed(3)};`
        + ` in your browser ${d[1].toFixed(3)} and ${d[2].toFixed(3)}`
        + (same(d[1], e.signalpilot.delay_s) && same(d[2], e.actuated.delay_s) ? ': identical.' : ': they differ.');
    }
    msg.textContent = txt;
  }

  ctx.root.addEventListener('keydown', (ev) => {
    if (ev.target instanceof HTMLInputElement) return;
    if (ev.key >= '0' && ev.key <= '5') { ask(Number(ev.key) - 1); ev.preventDefault(); }
  });
  setMineEnabled();
  restart();
}

const f1 = (v: number) => (Number.isFinite(v) ? v.toFixed(1) : '—');
function fmtDur(s: number) {
  if (s < 60) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min${s % 60 >= 1 ? ` ${Math.round(s % 60)} s` : ''}`;
  return `${(s / 3600).toFixed(s % 3600 ? 1 : 0)} h`;
}
