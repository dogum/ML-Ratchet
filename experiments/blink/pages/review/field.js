'use strict';
// The same detector reports and tangent-plane projection as the signal and JPL views.
const countPassed = group => group.west.confirmed + group.east.confirmed;
const eligible = group => group.found.length + group.missed.length;

function detectorRows() {
  return reports.map(r => {
    const w = r.depth.west, e = r.depth.east;
    return {
      detector:r.detector, recovered:r.recovery.found.length, eligible:eligible(r.recovery),
      west:r.real.west.confirmed, east:r.real.east.confirmed, shuffled:countPassed(r.shuffle),
      m50_west:w.m50, m50_east:e.m50, found_west:w.found, planted_west:w.n, found_east:e.found, planted_east:e.n,
      real_peaks:r.real.west.peaks+r.real.east.peaks, real_vetted:r.real.west.vetted+r.real.east.vetted,
      shuffled_peaks:r.shuffle.west.peaks+r.shuffle.east.peaks,
      shuffled_vetted:r.shuffle.west.vetted+r.shuffle.east.vetted,
      missed_ids:r.recovery.missed.join(' '), left_ids:r.recovery.left.join(' ')
    };
  });
}

function goSignals(detector, pair) {
  $('direction').value = '';
  $('detector').value = detector;
  renderReport();
  if (pair) {
    $('track').value = String(tracks().findIndex(t => t.direction === pair.direction && t.x === pair.x && t.y === pair.y));
    showTrack();
  }
  view('signals');
  $('signals').focus();
}

function focusField() {
  const name = $('focusDetector').value;
  const selected = reports.find(r => r.detector === name);
  const r = selected.recovery;
  const times = (a,b) => a + ' / ' + b;
  const matched = selected.tracks.filter(t => t.run2_id).length;
  $('focusDetail').innerHTML = details([
    ['Earlier west recovered',times(r.found.length, eligible(r))],
    ['Missed IDs', r.missed.map(label).join(', ') || 'None'],
    ['West / east passed',times(selected.real.west.confirmed,selected.real.east.confirmed)],
    ['No Run 2 counterpart', selected.tracks.length - matched],
    ['Shuffled passed',countPassed(selected.shuffle)],
    ['West 50% point',fix(selected.depth.west.m50,2,' AB')],
    ['East 50% point',fix(selected.depth.east.m50,2,' AB')]
  ]) + '<p class="fine">A dash means the planted range did not bracket half recovery. Unmatched tracks still need follow-up.</p>';
  const lookup = new Map(reports.map(o => [o.detector,o]));
  const signals = reports.flatMap(r => r.tracks);
  const missing = objects.filter(o => summary.recovery.missed.includes(o.id));
  const marks = [...signals, ...missing].map(point);
  const polygons = BLINK.footprints.map(d => {
    const det = d.det, report = lookup.get(det), pts = d.corners.map(project);
    const color = det === name ? '#205d5d' : report ? '#1d3648' : '#121f2d';
    const title = det.toUpperCase() + (report ? ' · ' + report.tracks.length + ' passed' : ' · pending');
    // Keep the detector number clear of tracks, even on the small-screen map.
    const center = [0,1].map(i => pts.reduce((sum,p) => sum+p[i],0)/pts.length);
    const corners = pts.map(p => p.map((v,i) => .62*v + .38*center[i]))
      .sort(([a,b],[c,d]) => a+b-c-d);
    const gap = p => Math.min(...marks.map(([x,y]) => Math.hypot((x-p[0])*.8, y-p[1])));
    const pos = corners.find(p => gap(p) >= 15) ||
      [...corners,center].sort((a,b) => gap(b)-gap(a))[0];
    const props = report ? 'class="sensor" tabindex="0" role="button" data-det="' + det +
      '" aria-label="' + title + '" aria-pressed="' + (det === name) + '"' : '';
    return '<g ' + props + '><title>' + title + '</title><polygon points="' + pts.join(' ') +
      '" fill="' + color + '" stroke="' + (det === name ? '#8ae3d0' : '#526674') +
      '" stroke-width="' + (det === name ? 2.5 : 1) + '"/><g fill="' + (report ? '#bdcdd7' : '#72818d') +
      '">' + text(pos[0], pos[1]+5, det.slice(-2)) + '</g></g>';
  }).join('');
  const stars = signals.map(t => {
    const [x,y] = point(t);
    if (t.direction === 'west') return circle(x, y, 3.7, 'fill="#8ae3d0" stroke="#132330"');
    return '<path d="M' + x + ',' + (y-6) + 'l5.5,6 -5.5,6 -5.5,-6z" fill="#ffb178" stroke="#132330"/>';
  }).join('');
  const missed = missing.map(o => {
    const [x,y] = point(o);
    return '<path d="M'+(x-4)+','+(y-4)+'l8,8m-8,0l8,-8" stroke="#fff" stroke-width="2"/>';
  }).join('');
  $('focal').innerHTML = polygons + '<g pointer-events="none">' + stars + missed + '</g>';
  for (const row of $('compare').rows) row.classList.toggle('active', row.dataset.det === name);
}

function renderMotions() {
  const pairs = BLINK.motion || [];
  $('motions').hidden = !pairs.length;
  $('pairs').innerHTML = pairs.map((p, i) => {
    const obj = p.east_north_arcsec_hr[1], jpl = p.jpl_ra_dec_arcsec_hr?.[1];
    const limit = Math.max(1, Math.abs(obj), Math.abs(jpl || 0));
    const names = ['Blink', 'JPL'];
    const bars = [obj,jpl].map((v,k) => {
      const y = 43 + k*29, end = 241 + 143*v/limit;
      return text(48, y+4, names[k], 'end') + (Number.isFinite(v) ?
        '<rect x="' + Math.min(end,241) + '" y="' + (y-7) + '" width="' + Math.abs(end-241) +
        '" height="14" fill="' + (k ? '#ab342b' : '#006663') + '"/>' : '') +
        text(480, y+4, (v > 0 ? '+' : '') + fix(v, 2, '″/h'), 'end');
    }).join('');
    const plot = text(98, 15, '← South', 'start') + text(384, 15, 'North →', 'end') +
      text(241, 15, '0') + line(241, 23, 241, 85, '#586977') + bars;
    return '<div><div><button data-pair="' + i + '">' + p.det.toUpperCase() + ' · (' + p.x +
      ', ' + p.y + ') ↗</button><p>' + fix(p.separation_arcsec,2,'″') + ' from ' + esc(p.name) +
      '</p></div>' + svg('Declination rate, Blink ' + fix(obj) + ' and JPL ' + fix(jpl) +
      ' arcsec per hour', 90, plot) + '</div>';
  }).join('');
}
$('pairs').onclick = event => {
  const b = event.target.closest('[data-pair]');
  if (b) {
    const pair = BLINK.motion[b.dataset.pair];
    goSignals(pair.det, pair);
  }
};

const controls = reports.flatMap(r => r.west_controls || []);
function renderControls() {
  $('controls').hidden = !controls.length;
  $('crossings').innerHTML = controls.map((p,i) => {
    const top = Math.max(2, Math.ceil(Math.max(...p.samples.map(row => row[2]))));
    const x = t => 53 + t*29, y = d => 119 - 99*d/top;
    let plot = text(53,12,'Path separation (px)','start');
    for (const d of [0,1,top]) {
      plot += line(53,y(d),459,y(d),'#a9b8ba', d === 1);
      if (d !== 1 || top <= 6) plot += text(45,y(d)+4,d,'end');
    }
    for (const t of [0,2,4,6,8,10,12,14]) plot += text(x(t),137,t);
    for (const [band,t,d] of p.samples) {
      const color = band === 'F106' ? '#006663' : '#ab342b';
      plot += circle(x(t),y(d),2.1,'fill="' + color + '"',band + ' · ' + fix(d,2,' px'));
    }
    plot += text(254,158,'Hours from F146 midpoint');
    const name = p.run2_id ? label(p.run2_id) : '(' + p.x + ', ' + p.y + ')';
    return '<div><div><button data-control="' + i + '">Inspect ' + p.det.toUpperCase() + ' · ' + name +
      ' ↗</button><p>Shuffled peak at (' + p.control_x + ', ' + p.control_y + ') passed at ' +
      fix(p.score,2,'σ') + '. The two paths came within one pixel in <b>' + p.within_one + ' of ' +
      p.samples.length + '</b> shared exposures.</p><p class="fine">Teal shows F106 and red shows F158. ' +
      'The dashed line marks one pixel.</p></div>' +
      svg('Separation of the winning straight-line trials at each later exposure',168,plot) + '</div>';
  }).join('');
}
$('crossings').onclick = event => {
  const b = event.target.closest('[data-control]');
  if (b) {
    const pair = controls[b.dataset.control];
    goSignals(pair.det, pair);
  }
};

function renderField() {
  renderControls();
  renderMotions();
  const rec = summary.recovery, totals = summary.totals, slope = summary.slope;
  metrics('fieldMetrics',[[reports.length+' / 18','Detectors processed'],[totals.real.west.confirmed,'West passed'],
    [totals.real.east.confirmed,'East passed'],[countPassed(totals.shuffle),'Shuffled passed']]);
  const verdict = summary.full_field ? (summary.passes_95_percent ? 'Passed' : 'Below target') : 'In progress';
  const recovery = fix(rec.fraction === null ? null : rec.fraction*100,1,'%');
  const misses = rec.missed.map(id => {
    const r = reports.find(q => q.recovery.missed.includes(id));
    return '<div class="miss"><button data-obj="'+id+'">'+label(id)+'</button><span>' +
      esc(r.miss_notes?.[id] || r.detector.toUpperCase()) + '</span></div>';
  }).join('');
  $('verdict').innerHTML = '<h3>' + verdict + ' · ' + recovery + '</h3><p>' + rec.found.length +
    ' of ' + eligible(rec) + ' eligible westward tracks returned. ' + rec.left.length +
    ' left the detector before confirmation.</p>' + (misses ? '<div>Inspect missed tracks</div>' + misses : '') +
    '<p class="fine">The control shuffled exposure times and passed ' + countPassed(totals.shuffle) +
    ' of ' + (totals.shuffle.west.peaks+totals.shuffle.east.peaks) +
    ' peaks. One shuffle per detector gives a limited estimate of false alarms.</p>';
  $('slope').innerHTML = slope ?
    '<h3>About ' + fix(10**slope.alpha,2) + '× per magnitude</h3><p>Fitted slope α = ' + fix(slope.alpha,3) +
    ' (' + fix(slope.lo,3) + '–' + fix(slope.hi,3) + ', approximate 68% likelihood interval).</p>' +
    '<p class="fine">The fit uses ' + slope.n + ' westward tracks with measured F146 brightness from ' +
    slope.mag_range.join(' to ') + ' AB. Each detector’s artificial movers supply its sensitivity curve.</p>' :
    '<h3>Pending full coverage</h3><p>The slope uses each detector’s own recovery curve. It is only fitted after all 18 reports are available.</p>';
  $('compare').innerHTML = detectorRows().map(r => '<tr data-det="' + r.detector + '"><td><button>' +
    r.detector.toUpperCase() + ' ↗</button></td><td>' + r.recovered + ' / ' + r.eligible + '</td><td>' +
    r.west + '</td><td>' + r.east + '</td><td>' + r.shuffled + '</td><td>' + fix(r.m50_west) +
    '</td><td>' + r.found_west + ' / ' + r.planted_west + '</td><td>' + r.found_east +
    ' / ' + r.planted_east + '</td></tr>').join('');
  options('focusDetector', reports, o => o.detector.toUpperCase(), o => o.detector);
  $('focusDetector').value = $('detector').value;
  focusField();
}

function pickSensor(event) {
  const sensor = event.target.closest('[data-det]');
  if (!sensor) return;
  const name = sensor.dataset.det;
  $('focusDetector').value = name;
  focusField();
  if (event.type === 'keydown') $('focal').querySelector('[data-det="' + name + '"]').focus();
}
$('focal').onclick = pickSensor;
$('focal').onkeydown = e => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    pickSensor(e);
  }
};
$('focusDetector').onchange = focusField;
$('inspect').onclick = () => goSignals($('focusDetector').value);
$('compare').onclick = event => {
  const b = event.target.closest('button');
  if (b) goSignals(b.closest('tr').dataset.det);
};
$('verdict').onclick = event => {
  const b = event.target.closest('[data-obj]');
  if (!b) return;
  $('object').value = b.dataset.obj;
  showObject();
  view('catalog');
  $('catalog').focus();
};
$('allTracks').onclick = () => saveCsv(true);
$('field').disabled = !reports.length;
if (reports.length && (location.hash === '#field' || (summary.full_field && !location.hash))) view('field');
if (location.hash === '#catalog') view('catalog');
