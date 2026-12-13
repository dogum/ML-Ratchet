'use strict';
const $ = id => document.getElementById(id);
// Repository files open on GitHub, so the links also work in the copy published on claude.ai.
const REPO = 'https://github.com/dogum/ML-Ratchet/blob/blink/experiments/blink/';
// claude.ai shows the page in a sandboxed frame that blocks downloads. There the CSV buttons copy instead.
const framed = (() => { try { return window.self !== window.top; } catch { return true; } })();
// Object images live in the field page's folder. The published copy carries them as its own files under field/.
const FIELD = framed ? 'field/' : '../field/';
const fix = (x, digits = 2, suffix = '') => Number.isFinite(x) ? x.toFixed(digits) + suffix : '—';
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const label = id => Number.isInteger(id) ? '#' + id : id;
const directions = ['west', 'east'];
const {reports, objects, known, summary} = BLINK;
const uncertain = known.find(k => k.name.includes('2020 KO54'));
const report = () => reports.find(r => r.detector === $('detector').value);
const tracks = () => report().tracks.filter(t => !$('direction').value || t.direction === $('direction').value);
const object = () => objects[$('object').selectedIndex];

function options(id, rows, name, value = (_, i) => i) {
  $(id).replaceChildren(...rows.map((o, i) => new Option(name(o, i), value(o, i))));
}
function metrics(id, rows) {
  $(id).innerHTML = rows.map(([n, text]) => '<div><b>' + n + '</b><span>' + text + '</span></div>').join('');
}
function details(rows) {
  return '<dl>' + rows.map(([key, val]) => '<div><dt>' + key + '</dt><dd>' + esc(val) + '</dd></div>').join('') + '</dl>';
}
function line(x1, y1, x2, y2, color, dashed = false) {
  return '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="' + color +
    (dashed ? '" stroke-dasharray="4 4' : '') + '"/>';
}
function text(x, y, value, anchor = 'middle') {
  return '<text x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + esc(value) + '</text>';
}
function series(points, color) {
  return '<polyline fill="none" stroke-width="2.5" stroke="' + color + '" points="' + points.join(' ') + '"/>';
}
function circle(x, y, r, style, title = '') {
  return '<circle cx="' + x + '" cy="' + y + '" r="' + r + '" ' + style + '>' +
    (title ? '<title>' + esc(title) + '</title>' : '') + '</circle>';
}
function svg(title, height, markup) {
  return '<svg viewBox="0 0 488 ' + height + '" role="img" aria-label="' + esc(title) +
    '" fill="currentColor" font-family="monospace" font-size="12">' + markup + '</svg>';
}

function plotDepth() {
  const d = report().depth[$('depth').value], bins = d.bins;
  const x = mag => 50 + 410*(mag - bins[0].mag)/(bins.at(-1).mag - bins[0].mag || 1);
  const y = f => 155 - 130*f;
  let plot = '';
  for (const f of [0, .5, 1]) {
    plot += line(50, y(f), 460, y(f), '#a9b8ba', f === .5) + text(42, y(f)+4, (100*f) + '%', 'end');
  }
  plot += series(bins.map(b => [x(b.mag), y(b.fraction)]), '#006663');
  bins.forEach((b, i) => {
    plot += circle(x(b.mag), y(b.found/b.n), 4.4, 'fill="#ab342b" stroke="#fff"',
      fix(b.mag,3) + ' AB · ' + b.found + '/' + b.n + ' recovered');
    if (i%2 === 0) plot += text(x(b.mag), 177, fix(b.mag, 2));
  });
  if (d.m50 !== null) {
    plot += line(x(d.m50), y(.5), x(d.m50), 155, '#ab342b', true);
    plot += circle(x(d.m50), y(.5), 5, 'fill="#fff" stroke="#006663" stroke-width="2"');
  }
  plot += text(254, 201, 'F146 magnitude (AB)  →  fainter');
  const reach = d.m50 === null ? '50% point outside measured range' : '50% at ' + fix(d.m50) + ' AB';
  $('curve').innerHTML = '<h3>' + d.found + ' / ' + d.n + ' found · ' + reach + '</h3>' +
    svg('Fraction of planted tracks detected by magnitude', 213, plot) +
    '<table><thead><tr><th>Speed (px/h)</th><th>Found</th><th>50% AB</th></tr></thead><tbody>' +
    d.by_speed.map(b => '<tr><td>' + b.speed_range.join('–') + '</td><td>' + b.found + ' / ' +
      b.n + '</td><td>' + fix(b.m50) + '</td></tr>').join('') + '</tbody></table>';
  $('depthNote').textContent = 'Each dot shows the fraction of artificial movers found at the peak stage. The line is a monotone fit. A dash means the data did not bracket 50%.';
}

function plotScan(t) {
  if (!t.profile) {
    $('scan').innerHTML = '<strong>Straight-track confirmation</strong><p class="fine">The later frames were searched within 3 pixels and 0.6 pixels per hour of the F146 prediction. The control compares 150 random windows.</p>';
    return;
  }
  const top = Math.ceil(Math.max(6, t.confirm_nu)), bottom = Math.floor(Math.min(0, ...t.profile.map(p => p[1])));
  const x = d => 40 + Math.log(d/2)/Math.log(30)*426;
  const y = s => 106 - 90*(s-bottom)/(top-bottom);
  let plot = '';
  for (const s of [bottom, top]) plot += line(40,y(s),466,y(s),'#455665') + text(34,y(s)+4,s+'σ','end');
  for (const d of [2, 4, 8, 15, 30, 60]) plot += text(x(d),126, d);
  plot += line(40,y(5),466,y(5),'#fab575',true);
  let segment = [];
  for (const [d, v] of t.profile) {
    if (v !== null) segment.push([x(d),y(v)]);
    else if (segment.length) { plot += series(segment, '#81e6d2'); segment = []; }
  }
  plot += series(segment, '#81e6d2') + circle(x(t.distance_au),y(t.confirm_nu),4.5,'fill="#fff"');
  $('scan').innerHTML = '<strong>Later signal vs. distance from Roman (AU)</strong>' +
    svg('Combined score at each trial distance', 134, plot) +
    '<p class="fine">White dot marks the highest combined score. The dashed line marks 5σ. Each distance allows a small change in velocity.</p>';
}

function tile(t, i) {
  const name = ['F146','F106','F158'][i], figure = document.createElement('figure');
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = t.side;
  canvas.setAttribute('aria-label', name + ' stack at ' + t.x + ', ' + t.y);
  canvas.setAttribute('role', 'img');
  if (t.images[i]) {
    const ctx = canvas.getContext('2d'), img = ctx.createImageData(t.side, t.side);
    const bytes = atob(t.images[i]);
    for (let j = 0; j < bytes.length; j++) {
      img.data.fill(bytes.charCodeAt(j), j*4, j*4+3);
      img.data[j*4+3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  const caption = document.createElement('figcaption');
  caption.innerHTML = name + '<b>' + (t.images[i] ? fix(t.scores[i], 2, 'σ') : 'No data') + '</b>';
  figure.append(canvas, caption);
  return figure;
}

function showTrack() {
  const t = tracks()[$('track').value];
  if (!t) {
    $('which').textContent = 'No tracks in this selection';
    for (const id of ['tiles','details','scan']) $(id).replaceChildren();
    return;
  }
  const str = t.direction === 'east' ? 'Eastward' : 'Westward';
  $('which').textContent = str + ' · ' + t.det.toUpperCase() + ' · ' + t.x + ', ' + t.y;
  $('tiles').replaceChildren(...[0,1,2].map(i => tile(t, i)));
  const speed = Math.hypot(t.vx, t.vy);
  const values = [
    ['Run 2 track', t.run2_id ? label(t.run2_id) : 'No counterpart'],
    ['F146 total AB', t.mag === null ? '—' : fix(t.mag) + ' ± ' + fix(t.mag_err)],
    ['Refined speed', fix(speed, 1, ' px/h')],
    ['Later stack', fix(t.confirm_nu, 2, 'σ')],
    ['Control 99th pct.', fix(t.null, 2, 'σ')],
    ['RA / Dec (°)', fix(t.ra,5) + ' / ' + fix(t.dec,5)],
    ['Nearest JPL position', fix(t.nearest_arcsec, 2, '″')]
  ];
  if (t.profile) values.push(['Best trial', fix(t.distance_au,2,' AU')]);
  let notice = '';
  if (t.nearest_arcsec <= BLINK.radius) {
    notice += 'Near the predicted position of ' + esc(t.nearest_name) + '. A position alone cannot establish identity. ';
    const pair = BLINK.motion?.find(p => p.det === t.det && p.direction === t.direction &&
      p.x === t.x && p.y === t.y && p.name === t.nearest_name);
    if (pair?.jpl_ra_dec_arcsec_hr) {
      notice += 'Declination motion is ' + fix(pair.east_north_arcsec_hr[1],2,'″/h') +
        ' for this track and ' + fix(pair.jpl_ra_dec_arcsec_hr[1],2,'″/h') + ' for JPL. ';
    }
  }
  if (t.distance_at_bound) notice += 'The peak hits the distance limit. The distance is unresolved. ';
  if (t.correction && t.correction.some(v => Math.abs(v) >= .6)) notice += 'Velocity reached the refinement limit. ';
  if (t.mag === null) {
    const missing = report().diagnostics?.missing_magnitudes.find(q => q.x === t.x && q.y === t.y);
    notice += missing?.invalid_pixels_in_aperture ?
      'No magnitude. ' + missing.invalid_pixels_in_aperture + ' aperture pixels had no usable signal. ' :
      'No reliable aperture magnitude. ';
  }
  if (speed > 60) notice += 'The refined speed exceeds the search grid. ';
  if (t.profile && t.scores.slice(1).some(v => v === null || v < 3)) notice += 'One later filter is below 3σ. ';
  $('details').innerHTML = details(values) + (notice ? '<p class="notice">' + notice + '</p>' : '') +
    '<p class="fine">Passing the later-frame test supports a moving signal. An orbit or discovery requires more evidence.</p>';
  plotScan(t);
}
function listTracks() {
  const rows = tracks().sort((a,b) => (a.direction === b.direction ? b.nu-a.nu : a.direction === 'east' ? -1 : 1));
  // Store the original index so cycling and exporting use the same filtered catalogue.
  options('track', rows, t => (t.run2_id ? label(t.run2_id) : 'Candidate') +
    ' · ' + t.direction + ' · (' + t.x + ', ' + t.y + ')', t => tracks().indexOf(t));
  $('previous').disabled = $('next').disabled = rows.length < 2;
  showTrack();
}
function renderReport() {
  const r = report(), recovery = r.recovery;
  const count = group => group.west.confirmed + group.east.confirmed;
  metrics('metrics', [[reports.length + ' / 18','Detectors processed'],[count(r.real),'Passed on ' + r.detector.toUpperCase()],
    [recovery.found.length + ' / ' + (recovery.found.length + recovery.missed.length),'Run 2 west recovered'],
    [count(r.shuffle),'Passed after shuffle']]);
  const body = [];
  for (const mode of ['real', 'shuffle']) for (const d of directions) {
    const a = r[mode][d], name = (mode === 'real' ? 'Sky' : 'Shuffled') + ' · ' + d;
    body.push('<tr class="' + (mode === 'real' ? 'live' : '') + '"><td>' + name + '</td><td>' + a.peaks +
      '</td><td>' + a.vetted + '</td><td>' + a.confirmed + '</td></tr>');
  }
  $('checks').innerHTML = '<table><thead><tr><th>Search</th><th>Peaks</th><th>Vetted</th><th>Passed</th></tr></thead><tbody>' +
    body.join('') + '</tbody></table><p class="fine">' + r.real.west.paths + ' westward and ' +
    r.real.east.paths.toLocaleString('en-US') + ' eastward paths per pixel.</p>';
  for (const m of r.diagnostics?.west.grid_maxima || []) {
    if (!recovery.missed.includes(m.id)) continue;
    const note = document.createElement('p');
    note.className = 'notice';
    note.textContent = 'The follow-up check at ' + label(m.id) + ' reached ' + fix(m.max_nu, 2, 'σ') +
      ' across ' + r.diagnostics.west.paths + ' paths. The search required ' + r.diagnostics.west.threshold + 'σ.';
    $('checks').append(note);
  }
  const misses = summary.recovery.missed.map(label);
  const overall = summary.recovery.found.length;
  $('coverage').innerHTML = 'Across ' + reports.length + ' of 18 detectors, recovered ' + overall + ' of ' +
    (overall + misses.length) + ' eligible westward Run 2 tracks. ' +
    (misses.length ? 'Missed ' + misses.join(', ') + '. ' : '') +
    (summary.full_field ? (summary.passes_95_percent ? 'The 95% test passed.' : 'The 95% test failed.') :
      'The 95% test and count slope await all detectors.') +
    ' <a href="' + REPO + 'results/run3/' + r.detector + '.json">Detector data ↗</a> · <a href="' + REPO +
    'results/run3/summary.json">Field totals ↗</a>';
  listTracks();
  plotDepth();
}


const [ra0, dec0] = BLINK.center;
const cos = Math.cos(dec0*Math.PI/180);
const extent = [...BLINK.footprints.flatMap(d => d.corners), ...known.map(k => [k.ra,k.dec])];
const scale = Math.min(...extent.map(([ra,dec]) => Math.min(330/Math.abs((ra-ra0)*cos),216/Math.abs(dec-dec0))));
const project = ([ra,dec]) => [350-(ra-ra0)*scale*cos,235-(dec-dec0)*scale];
const point = k => project([k.ra,k.dec]);

function drawMap() {
  const selected = object(), [sx,sy] = point(selected), radius = +$('radius').value;
  let drawing = '';
  for (const d of BLINK.footprints) {
    const pts = d.corners.map(project);
    const color = d.det === selected.det ? '#204f56' : '#182f40';
    drawing += '<polygon points="' + pts.join(' ') + '" fill="' + color + '" stroke="#536877"/>';
    const left = pts.reduce((a,b) => a[0]+a[1] < b[0]+b[1] ? a : b);
    drawing += '<g fill="#a1b4be" font-size="11" font-family="monospace">' +
      text(left[0]+10, left[1]+13, d.det.slice(-2)) + '</g>';
  }
  for (const k of known) {
    const [x,y] = point(k), selectedPair = k.name === selected.nearest_name || (k === uncertain && selected.id === uncertain.nearest_id);
    const r = selectedPair ? 6 : 3.2;
    if (selectedPair) drawing += line(x, y, sx, sy, '#ffb178', true);
    drawing += '<g stroke-width="1.6"><title>' + esc(k.name) + '</title>' +
      line(x-r,y,x+r,y,'#ffb178') + line(x,y-r,x,y+r,'#ffb178') + '</g>';
  }
  drawing += circle(sx,sy,Math.max(8, radius*scale/3600),'stroke="#fff" stroke-width="1.7" fill="none"');
  objects.forEach((o, i) => {
    const [x,y] = point(o);
    drawing += circle(x,y, o === selected ? 4.8 : 3.8, 'class="dot" fill="' +
      (o.sep_arcsec <= radius ? '#ffdc69' : '#88e4d3') + '" data-index="' + i + '"',
      label(o.id) + ' · ' + o.det.toUpperCase() + ' · ' + fix(o.sep_arcsec,2,'″'));
  });
  $('map').innerHTML = drawing;
  $('distance').textContent = radius + '″';
  const close = objects.filter(o => o.sep_arcsec <= radius);
  $('within').textContent = close.length + ' of ' + objects.length + ' tracks within ' + radius +
    '″ of a prediction.' + (close.length ? ' Gold dots show positional coincidences only.' : '');
}

function showObject() {
  const o = object();
  const predicted = known.find(k => k.name === o.nearest_name);
  const rate = item => item.rate_arcsec_hr.map(v => fix(v, 2)).join(' / ');
  $('objectInfo').innerHTML = '<div class="thumb"><img src="' + FIELD + esc(o.sprite) +
    '" alt="Run 2 image of ' + label(o.id) + '"></div>' +
    '<div class="epochs" aria-label="Select epoch">' +
    ['F146','F106','F158','All'].map((s,i) => '<button aria-pressed="' + (i===3) +
      '" data-frame="' + i + '">' + s + '</button>').join('') + '</div>' +
    details([['Detector', o.det.toUpperCase()], ['F146 AB',fix(o.mag)],
      ['Nearest',o.nearest_name], ['Separation',fix(o.sep_arcsec,2,'″')],
      ['Blink motion', rate(o)], ['JPL motion',rate(predicted)]]) +
      '<p class="fine rates">East / north in arcseconds per hour. A negative number means west or south.</p>';
  if (uncertain && o.id === uncertain.nearest_id) {
    const note = document.createElement('p');
    note.className = 'notice';
    note.textContent = '2020 KO54 is ' + fix(uncertain.nearest_sep_arcsec, 1, '″') +
      ' away. This is the closest Blink track to that prediction. The nearest JPL object to this track is a different one.';
    $('objectInfo').append(note);
  }
  const frame = $('objectInfo').querySelector('.thumb');
  frame.style.width = 'min(100%, ' + 170*o.tw/o.th + 'px)';
  frame.style.aspectRatio = o.tw + '/' + o.th;
  frame.querySelector('img').style.transform = 'translateX(-75%)';
  drawMap();
}
$('objectInfo').onclick = event => {
  const btn = event.target.closest('[data-frame]');
  if (!btn) return;
  for (const b of document.querySelectorAll('[data-frame]')) b.setAttribute('aria-pressed', b === btn);
  $('objectInfo').querySelector('img').style.transform = 'translateX(-' + 25*(+btn.dataset.frame) + '%)';
};
$('map').onclick = event => {
  const dot = event.target.closest('[data-index]');
  if (!dot) return;
  $('object').selectedIndex = +dot.dataset.index;
  showObject();
};
function view(tab) {
  for (const [id, panel] of Object.entries({signals:'run',field:'overview',catalog:'lookup'})) {
    $(panel).hidden = id !== tab;
    $(id).setAttribute('aria-pressed', id === tab);
  }
  if (tab === 'field') renderField();
  $('csv').title = {
    signals:'Export the selected detector and direction', field:'Export the detector comparison',
    catalog:'Export all Run 2 catalogue checks'
  }[tab].replace('Export', framed ? 'Copy' : 'Export');
}
function saveCsv(all = false) {
  const catalog = !all && !$('lookup').hidden, field = !all && !$('overview').hidden;
  const rows = all ? reports.flatMap(r => r.tracks) : field ? detectorRows() : catalog ? objects : tracks();
  const keys = field ? Object.keys(rows[0]) : catalog ? ['id','det','ra','dec','mag','nearest_name','sep_arcsec'] :
    ['det','direction','x','y','vx','vy','ra','dec','utc','mag','mag_err','nu','confirm_nu',
     'distance_au','distance_at_bound','run2_id','nearest_name','nearest_arcsec'];
  const quote = v => '"' + String(v ?? '').replaceAll('"','""') + '"';
  const csv = [keys.join(','), ...rows.map(r => keys.map(k => quote(r[k])).join(','))].join('\r\n');
  if (framed) return copyCsv(csv, all ? $('allTracks') : $('csv'), rows.length);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
  a.download = all ? 'blink-all-tracks.csv' : field ? 'blink-detectors.csv' :
    catalog ? 'blink-jpl.csv' : 'blink-' + report().detector + '-' + ($('direction').value || 'both') + '.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 500);
}
function copyCsv(csv, button, n) {
  const name = button.dataset.label ??= button.textContent;
  const flash = text => { button.textContent = text; setTimeout(() => { button.textContent = name; }, 2500); };
  Promise.resolve().then(() => navigator.clipboard.writeText(csv)).then(() => flash('Copied ' + n + ' rows'), () => {
    // Clipboard refused: show the CSV selected so it can be copied by hand.
    flash('Copy blocked');
    let box = $('csvbox');
    if (!box) {
      box = document.createElement('textarea');
      box.id = 'csvbox';
      box.readOnly = true;
      box.rows = 8;
      box.setAttribute('aria-label', 'CSV to copy');
      box.style.cssText = 'width:100%;font:12px/1.4 var(--mono);margin:8px 0';
    }
    button.parentElement.after(box);
    box.value = csv;
    box.focus();
    box.select();
  });
}

for (const tab of ['signals','field','catalog']) $(tab).onclick = () => view(tab);
$('csv').onclick = () => saveCsv();
if (framed) {
  $('csv').textContent = 'Copy CSV';
  $('allTracks').textContent = 'Copy all tracks';
}
$('track').onchange = showTrack;
$('detector').onchange = renderReport;
$('direction').onchange = listTracks;
$('depth').onchange = plotDepth;
for (const [id,step] of [['previous',-1],['next',1]]) {
  $(id).onclick = () => {
    const menu = $('track');
    menu.selectedIndex = (menu.selectedIndex + step + menu.length) % menu.length;
    showTrack();
  };
}
$('object').onchange = showObject;
$('radius').oninput = drawMap;
$('reset').onclick = () => { $('radius').value = BLINK.radius; drawMap(); };
$('ko').onclick = () => {
  $('object').value = String(uncertain.nearest_id);
  showObject();
  $('object').focus();
  $('object').scrollIntoView({block:'center'});
};
$('jpl').href = BLINK.query;
metrics('catalogMetrics', [[objects.length,'Run 2 tracks'],[known.length,'JPL predictions'],
  [known.filter(k => k.det).length,'On detectors'],[objects.filter(o => o.sep_arcsec <= BLINK.radius).length,'Within ' + BLINK.radius + '″']]);
options('object', objects, o => label(o.id) + ' · ' + o.det.toUpperCase() + ' · ' + fix(o.sep_arcsec,2,'″'), o => o.id);
$('object').value = '54';
showObject();
if (reports.length) {
  options('detector', reports, r => r.detector.toUpperCase(), r => r.detector);
  $('detector').value = (reports.find(r => r.detector === 'wfi07') || reports[0]).detector;
  renderReport();
} else {
  $('signals').disabled = true;
}
view(reports.length ? 'signals' : 'catalog');
