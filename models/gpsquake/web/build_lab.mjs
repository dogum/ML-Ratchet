// Bundle the same instrument used by the site into one offline HTML file, with the exam, ladder and bake-off
// tables filled from the committed logs (training/logs/exam.json, model.yaml, ratchet.yaml, and the bake-off's
// experiments/gpsquake-compare/results/exam_results.json). Run from anywhere: node models/gpsquake/web/build_lab.mjs
import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const model = fileURLToPath(new URL('../', import.meta.url));
const repo = join(model, '../..');
const site = join(repo, 'site');
const require = createRequire(join(site, 'package.json'));
const { build } = require('esbuild');
const yaml = require('js-yaml');
const text = path => readFile(path, 'utf8');
const esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const packDir = join(site, 'public/instruments/gpsquake');
const output = await build({ entryPoints: [join(model, 'lab/src/entry.ts')], bundle: true,
  format: 'iife', minify: true, write: false, target: 'es2022' });

const packs = [];
for (const name of ['weights', 'examples']) {
  const manifest = JSON.parse(await text(join(packDir, name + '.json')));
  const bytes = (await readFile(join(packDir, name + '.bin'))).toString('base64');
  const safe = JSON.stringify({ manifest, bytes }).replaceAll('<', '\\u003c');
  packs.push('<script type="application/json" id="' + name + '">' + safe + '</script>');
}

const fonts = [];
for (const [pkg, file, family, weight] of [
  ['@fontsource/instrument-serif', 'instrument-serif-latin-400-normal', 'Instrument Serif', '400'],
  ['@fontsource-variable/schibsted-grotesk', 'schibsted-grotesk-latin-wght-normal', 'Schibsted Grotesk Variable', '400 900'],
  ['@fontsource-variable/martian-mono', 'martian-mono-latin-standard-normal', 'Martian Mono Variable', '100 800'],
]) {
  const base = join(site, 'node_modules', pkg);
  const data = (await readFile(join(base, 'files', file + '.woff2'))).toString('base64');
  fonts.push('/* ' + (await text(join(base, 'LICENSE'))).replaceAll('*/', '* /') + ' */' +
    '@font-face{font-family:"' + family + '";font-style:normal;font-weight:' + weight +
    ';font-display:swap;src:url(data:font/woff2;base64,' + data + ') format("woff2")}');
}

const tr = cells => '<tr>' + cells.map(v => '<td>' + v + '</td>').join('') + '</tr>';
const num = (v, d) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
const pct = v => (v * 100).toFixed(1) + '%';
const verdict = v => '<span class="v v-' + v + '">' + v + '</span>';

// 1. Exam rows, straight from model.yaml (the same rows as the model card and README).
const card = yaml.load(await text(join(model, 'model.yaml')));
const examRows = [];
for (const r of card.exam.results) {
  const unit = r.unit ? ' ' + r.unit : '';
  const digits = String(r.model).includes('.') ? String(r.model).split('.')[1].length : 0;
  const base = kind => r.baselines.filter(b => b.name.startsWith(kind)).map(b => num(b.value, digits))[0] ?? '—';
  examRows.push(tr([esc(r.metric), '<b>' + num(r.model, digits) + unit + '</b>',
    base('Bevis'), base('15-day'), r.baselines.filter(b => b.kind === 'dumb').map(b => num(b.value, digits))[0] ?? '—',
    verdict(r.verdict)]));
}

// 2. Per-stratum diagnostics and 68% coverage, from the exam log.
const exam = JSON.parse(await text(join(model, 'training/logs/exam.json')));
const S = exam.results.gpsquake.strata;
const strata = [
  ['Noto 2024 Mw 7.5', S.noto_2024.n, pct(S.noto_2024.recall), num(S.noto_2024.horiz_vec_mae_mm, 2) + ' mm', num(S.noto_2024.up_mae_mm, 2) + ' mm', pct(S.noto_2024.cov_enu_pooled[3])],
  ['Kamchatka 2025 Mw 8.8', S.kamchatka_2025.n, pct(S.kamchatka_2025.recall), num(S.kamchatka_2025.horiz_vec_mae_mm, 2) + ' mm', num(S.kamchatka_2025.up_mae_mm, 2) + ' mm', pct(S.kamchatka_2025.cov_enu_pooled[3]) + ' (North ' + pct(S.kamchatka_2025.cov_enu_pooled[1]) + ')'],
  ['Earthquakes ≥ 20 mm', S.eq_large_ge20mm.n, pct(S.eq_large_ge20mm.recall), num(S.eq_large_ge20mm.horiz_vec_mae_mm, 2) + ' mm', '—', '—'],
  ['Earthquakes < 20 mm', S.eq_small_lt20mm.n, pct(S.eq_small_lt20mm.recall), num(S.eq_small_lt20mm.horiz_vec_mae_mm, 2) + ' mm', '—', '—'],
  ['Cascadia ETS, Mar 2017 – Apr 2023', S.cascadia_ets_2017_2024.n, pct(S.cascadia_ets_2017_2024.recall) + ' (' + S.cascadia_ets_2017_2024.called_eq + ' called quake, ' + S.cascadia_ets_2017_2024.called_seas + ' seasonal)', 'median offset ' + num(S.cascadia_ets_2017_2024.median_pred_horiz_mm, 2) + ' mm', '—', '—'],
  ['Quiet seasonal stations', S.seasonal_quiet.n, 'false alarms ' + pct(S.seasonal_quiet.far), 'median ' + num(S.seasonal_quiet.horiz_med_mm, 2) + ' mm (mean ' + num(S.seasonal_quiet.horiz_mae_mm, 0) + ')', '—', pct(S.seasonal_quiet.cov_enu_pooled[3])],
].map(tr);

// 3. The ladder, from ratchet.yaml, with a bar chart of the frozen-set score.
const ladder = yaml.load(await text(join(model, 'ratchet.yaml'))).ladders[0];
const ladderRows = ladder.rungs.map(r => tr([
  '<b>' + esc(r.id) + '</b>', esc(r.change), num(r.sim, 4), num(r.dev.dev_macro_f1, 3),
  num(r.dev.dev_eq_horiz_mae, 2) + ' mm', num(r.dev.dev_seas_far, 2),
  '<span class="v v-' + (r.decision === 'rejected' ? 'loss' : 'win') + '">' + esc(r.decision) + '</span>']));
const W = 760, H = 230, padL = 44, padB = 34, padT = 14, bw = (W - padL - 10) / ladder.rungs.length;
const lo = 0.5, hi = 0.7, yv = v => padT + (H - padT - padB) * (1 - (Math.max(lo, v) - lo) / (hi - lo));
let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Frozen simulated score per rung"><g class="ax">';
for (const t of [0.5, 0.55, 0.6, 0.65, 0.7]) svg += '<line x1="' + padL + '" x2="' + (W - 6) + '" y1="' + yv(t) + '" y2="' + yv(t) + '"/><text x="' + (padL - 6) + '" y="' + (yv(t) + 3) + '" text-anchor="end">' + t.toFixed(2) + '</text>';
svg += '</g>';
ladder.rungs.forEach((r, i) => {
  const x = padL + i * bw + 6, y = yv(r.sim), cls = r.decision === 'rejected' ? 'rej' : r.decision === 'kept' ? 'kept' : 'rel';
  svg += '<rect class="' + cls + '" x="' + x + '" y="' + y + '" width="' + (bw - 12) + '" height="' + (H - padB - y) + '"><title>' + esc(r.id + ': ' + r.sim.toFixed(4) + ', ' + r.decision) + '</title></rect>';
  svg += '<text class="v" x="' + (x + (bw - 12) / 2) + '" y="' + (y - 4) + '" text-anchor="middle">' + r.sim.toFixed(3) + '</text>';
  svg += '<text class="id" x="' + (x + (bw - 12) / 2) + '" y="' + (H - padB + 14) + '" text-anchor="middle">' + esc(r.id.replace('_', ' ').split('_')[0]) + '</text>';
});
svg += '</svg>';

// 4. Bake-off arms, from the experiment's one exam run.
const bk = JSON.parse(await text(join(repo, 'experiments/gpsquake-compare/results/exam_results.json')));
const arms = [
  ['gp_v1', 'GPSQuake v1.0 (physics GP + sparse-GP readout)', '0'],
  ['gp_plus_mlp', 'Physics GP + residual MLP readout', '0'],
  ['gp_pure', 'Physics GP alone (63 kernel parameters)', '0'],
  ['gp_plus_gbdt', 'Physics GP + gradient-boosted trees', '0'],
  ['gbdt_classical', 'Trees on 38 classical features, no GP', '0'],
  ['cnn1d_raw', '1-D dilated CNN on the raw record', '0'],
  ['dial_sim_pretrain_dev_ft', 'GPSQuake + fine-tune on 71 dev labels', '71'],
  ['dial_real_only_classical', 'Trees on 71 dev labels only, no simulation', '71'],
  ['bevis_brown_wls', 'Bevis & Brown trajectory fit (classical)', '—'],
];
const bakeRows = arms.map(([id, name, labels]) => {
  const m = bk.exam_metrics[id], p = bk.paired_vs_gp_v1[id];
  const v = k => (p ? ' <span class="v v-' + (p[k].verdict === 'win' ? 'win' : p[k].verdict === 'loss' ? 'loss' : 'tie') + '">' + p[k].verdict + '</span>' : '');
  return tr([esc(name), labels, num(m.macro_f1, 3) + v('macro_f1'), num(m.eq_horiz_vec_mae_mm, 2) + ' mm' + v('eq_horiz_vec_mae_mm'),
    num(m.sse_recall, 3) + v('sse_recall'), num(m.seas_far, 3) + v('seas_far')]);
});

const global = await text(join(site, 'src/styles/global.css'));
const tokens = global.slice(global.indexOf(':root {'), global.indexOf('*,'));
const replacements = {
  FONTS: fonts.join('\n'), TOKENS: tokens, INSTRUMENT: await text(join(site, 'src/styles/instrument.css')),
  EXAM: examRows.join('\n'), STRATA: strata.join('\n'), LADDER: ladderRows.join('\n'), LADDERSVG: svg,
  BAKE: bakeRows.join('\n'), PACKS: packs.join('\n'), JS: output.outputFiles[0].text,
};
let html = await text(join(model, 'lab/src/page.html'));
for (const [key, value] of Object.entries(replacements)) html = html.replace('@@' + key + '@@', () => value);
if (html.match(/@@[A-Z0-9]+@@/)) throw new Error('Unfilled lab placeholder');
await writeFile(join(model, 'lab/index.html'), html);
console.log('Built offline GPSQuake lab (' + Buffer.byteLength(html) + ' bytes)');
