// The junction on the scope: TrafficSim's one-dimensional lanes laid out on a plan of the Zurich site (four legs, trams
// in the middle of the north-south road, the east approach's 30 m flare), its signal heads, its loops and every vehicle.
// Lane lengths, movements and loop positions come from the exporter (trafficsim/sites.py); only the plan (which side of
// the road a lane is on) is drawn here. Distances beyond NEAR m from a stop line are compressed FAR:1 so the whole
// 300 m approaches fit. Right-hand traffic; north is up.
import { label, SCOPE, type Canvas2D } from '../kit.ts';

export interface SiteMeta {
  lanes: { name: string; kind: number; len: number; vmax: number; up: number }[];
  moves: { name: string; from: number; to: number; group: number; box: number }[];
  dets: { name: string; lane: number; x0: number; len: number; distance_m: number; side: string; where: string }[];
  groups: { name: string; mode: string; from: string; to: string; where: string }[];
  stages: { name: string; groups: number[] }[];
}

export interface DrawState {
  signals: Int32Array;           // per group: 0 red, 1 red-amber, 2 green, 3 amber
  loops: Uint8Array;             // per loop, as the controller reads it this second
  veh: Float32Array;             // lane, s, v, length, kind, move, id (7 per vehicle)
  prev: Map<number, number> | null;   // route position of each vehicle id one second earlier, to interpolate
  phi: number;                   // 0..1 into the next second
  outside: Int32Array;           // arrivals held outside each lane's full entry
  clock: string;
  stageLine: string;
  accent: string;
  compact: boolean;
}

const W = 4.6;                   // m, drawn lane width (wider than the real ~3.3 m, so vehicles show; not to scale across)
const NEAR = 40, FAR = 5;
const APPROACH = 0, EXIT = 1;   // lane kinds (2 is a feeder)
export const SIG = ['#ff5a52', '#ffb02e', '#3ddc84', '#ffb02e'];
export const STAGE_COLORS = ['#e8c468', '#7cc4ff', '#c792ea', '#9ad9a0', '#f78c6c'];
const TRAM = '#7cc4ff', BIKE = '#bfe6a0', CAR = 'rgba(235,230,216,0.86)', SLOW = '#ff9a62';

type Leg = 'N' | 'S' | 'E' | 'W';
// which leg each lane is on and its lateral coordinate (x for N/S legs, y for E/W legs), m
const PLAN: Record<string, [Leg, number]> = {
  W_in: ['W', -0.5 * W], N_in: ['N', -1.5 * W], E_in: ['E', 1.0 * W], S_in: ['S', 1.5 * W], N_tram_in: ['N', -0.5 * W],
  W_out_inner: ['W', 0.5 * W], W_out_outer: ['W', 1.5 * W], E_out: ['E', -0.5 * W], N_out: ['N', 1.5 * W],
  S_out: ['S', -1.5 * W], S_tram_in: ['S', 0.5 * W], N_tram_out: ['N', 0.5 * W], S_tram_out: ['S', -0.5 * W],
  E_in_W: ['E', 0.5 * W], E_in_N: ['E', 1.5 * W],
};
const EDGE: Record<Leg, number> = { N: 2 * W, S: 1 * W, E: 2 * W, W: 2 * W };   // the crossing road's edge, m from centre
const B = (leg: Leg) => EDGE[leg] + 4;   // stop line and exit start: past the pedestrian crossing
const OUT: Record<Leg, [number, number]> = { N: [0, 1], S: [0, -1], E: [1, 0], W: [-1, 0] };
const u = (d: number) => (d <= NEAR ? d : NEAR + (d - NEAR) / FAR);
const EXTENT = B('N') + u(300) + 6;

function legPoint(leg: Leg, lat: number, along: number): [number, number] {
  const [ox, oy] = OUT[leg];
  return ox !== 0 ? [ox * along, lat] : [lat, oy * along];
}

export class Junction {
  private s: SiteMeta;
  private flareLen: number[];   // per approach lane: length of its feeder (0 if none)
  private feedOff: number[];    // per feeder: how far before the stop line it ends (its branches' length)
  constructor(site: SiteMeta) {
    this.s = site;
    this.flareLen = site.lanes.map((l) => (l.up >= 0 ? site.lanes[l.up].len : 0));
    this.feedOff = site.lanes.map((_, i) => site.lanes.find((l) => l.up === i)?.len ?? 0);
  }

  /** Route position (m from where the vehicle entered) of a vehicle on `lane` at s, on movement m. */
  routePos(lane: number, s: number, m: number): number {
    const L = this.s.lanes[lane];
    if (L.kind === EXIT) return this.approachLen(m) + this.s.moves[m].box + s;
    return s + (L.kind === APPROACH ? this.flareLen[lane] : 0);
  }

  private approachLen(m: number) {
    const a = this.s.moves[m].from;
    return this.s.lanes[a].len + this.flareLen[a];
  }

  /** The point at route position p of movement m, in metres (x east, y north). */
  point(m: number, p: number): [number, number] {
    const mv = this.s.moves[m], A = this.approachLen(m), a = this.s.lanes[mv.from];
    const [leg, lat] = PLAN[a.name];
    if (p <= A) {
      const d = A - p;
      let y = lat;
      if (a.up >= 0) {   // a flare: on the feeder further out, tapering into the branch over 12 m
        const fl = PLAN[this.s.lanes[a.up].name][1], t = Math.max(0, Math.min(1, (d - a.len) / 12));
        y = lat + (fl - lat) * t;
      }
      return legPoint(leg, y, B(leg) + u(Math.max(0, d)));
    }
    const x = this.s.lanes[mv.to], [xleg, xlat] = PLAN[x.name];
    if (p >= A + mv.box) return legPoint(xleg, xlat, B(xleg) + u(p - A - mv.box));
    const f = (p - A) / mv.box;
    const p0 = legPoint(leg, lat, B(leg)), p2 = legPoint(xleg, xlat, B(xleg));
    // control point: where the two lane centre lines cross (a turn), or the midpoint (straight on)
    const vert = (l: Leg) => l === 'N' || l === 'S';
    let c: [number, number];
    if (vert(leg) === vert(xleg)) c = [(p0[0] + p2[0]) / 2, (p0[1] + p2[1]) / 2];
    else c = vert(leg) ? [p0[0], p2[1]] : [p2[0], p0[1]];
    const g = 1 - f;
    return [g * g * p0[0] + 2 * g * f * c[0] + f * f * p2[0], g * g * p0[1] + 2 * g * f * c[1] + f * f * p2[1]];
  }

  draw(c: Canvas2D, st: DrawState) {
    const { ctx, w, h } = c;
    const k = Math.min(w, h) / (2 * EXTENT), cx = w / 2, cy = h / 2 + k * 2;
    const X = (p: [number, number]): [number, number] => [cx + p[0] * k, cy - p[1] * k];
    ctx.fillStyle = SCOPE.bg;
    ctx.fillRect(0, 0, w, h);
    const S = this.s;

    // roads: each lane as a band
    ctx.lineCap = 'butt';
    for (let l = 0; l < S.lanes.length; l++) {
      const L = S.lanes[l], [leg, lat] = PLAN[L.name];
      const d0 = this.feedOff[l], d1 = d0 + L.len;   // a feeder runs from the split to its far end
      const a = X(legPoint(leg, lat, B(leg) + u(d0))), b = X(legPoint(leg, lat, B(leg) + u(d1)));
      ctx.strokeStyle = 'rgba(235,230,216,0.075)';
      ctx.lineWidth = W * k * 0.92;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      if (L.name.includes('tram')) {   // rails
        ctx.strokeStyle = 'rgba(124,196,255,0.16)';
        ctx.lineWidth = 1;
        for (const o of [-0.22, 0.22]) {
          const a2 = X(legPoint(leg, lat + o * W, B(leg) + u(d0))), b2 = X(legPoint(leg, lat + o * W, B(leg) + u(d1)));
          ctx.beginPath(); ctx.moveTo(...a2); ctx.lineTo(...b2); ctx.stroke();
        }
      }
    }
    // the box
    const bx0 = X([-B('W'), B('N')]), bx1 = X([B('E'), -B('S')]);
    ctx.fillStyle = 'rgba(235,230,216,0.05)';
    ctx.fillRect(bx0[0], bx0[1], bx1[0] - bx0[0], bx1[1] - bx0[1]);
    // compression marks: where the scale changes, and the far ends
    ctx.strokeStyle = SCOPE.grid;
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    for (const leg of ['N', 'S', 'E', 'W'] as Leg[]) {
      const lats = Object.values(PLAN).filter((p) => p[0] === leg).map((p) => p[1]);
      const lo = Math.min(...lats) - W, hi = Math.max(...lats) + W;
      const a = X(legPoint(leg, lo, B(leg) + NEAR)), b = X(legPoint(leg, hi, B(leg) + NEAR));
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    }
    ctx.setLineDash([]);

    // pedestrian crossings (sg7 west leg, sg8 north, sg9 east, sg10 south)
    const PED: [Leg, number][] = [['W', 6], ['N', 7], ['E', 8], ['S', 9]];
    for (const [leg, g] of PED) {
      const lats = Object.values(PLAN).filter((p) => p[0] === leg).map((p) => p[1]);
      const lo = Math.min(...lats) - W / 2, hi = Math.max(...lats) + W / 2;
      const col = SIG[st.signals[g]];
      ctx.globalAlpha = st.signals[g] === 2 ? 0.55 : 0.22;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.6 * k;
      ctx.setLineDash([Math.max(1.5, 0.55 * k), Math.max(1.5, 0.55 * k)]);
      const a = X(legPoint(leg, lo, EDGE[leg] + 2)), b = X(legPoint(leg, hi, EDGE[leg] + 2));
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    // loops
    for (let d = 0; d < S.dets.length; d++) {
      const D = S.dets[d], L = S.lanes[D.lane], [leg, lat] = PLAN[L.name];
      // distance from the stop line (approach; a feeder ends 30 m before it, at the split) or the exit start (exit), m
      const off = this.feedOff[D.lane];
      const a = L.kind === EXIT ? D.x0 : L.len - D.x0 - D.len + off, b = a + D.len;
      const p0 = X(legPoint(leg, lat - 0.42 * W, B(leg) + u(a))), p1 = X(legPoint(leg, lat + 0.42 * W, B(leg) + u(b)));
      const on = st.loops[d] === 1;
      const x = Math.min(p0[0], p1[0]), y = Math.min(p0[1], p1[1]);
      const ww = Math.max(3, Math.abs(p1[0] - p0[0])), hh = Math.max(3, Math.abs(p1[1] - p0[1]));
      ctx.strokeStyle = on ? st.accent : 'rgba(235,230,216,0.35)';
      ctx.lineWidth = 1;
      if (on) { ctx.fillStyle = st.accent; ctx.shadowColor = st.accent; ctx.shadowBlur = 8; ctx.fillRect(x, y, ww, hh); ctx.shadowBlur = 0; }
      ctx.strokeRect(x + 0.5, y + 0.5, ww, hh);
      if (!st.compact) {
        const t = X(legPoint(leg, lat + (leg === 'N' || leg === 'E' ? -1 : 1) * 0.95 * W, B(leg) + u((a + b) / 2)));
        label(c, D.name, t[0], t[1], on ? st.accent : SCOPE.faint, 'center', 8.5);
      }
    }

    // vehicles: each a thick line along its route, from its rear to its front
    const v = st.veh, n = v.length / 7;
    for (let i = 0; i < n; i++) {
      const lane = v[7 * i], s = v[7 * i + 1], sp = v[7 * i + 2], len = v[7 * i + 3], kind = v[7 * i + 4], m = v[7 * i + 5], id = v[7 * i + 6];
      let p = this.routePos(lane, s, m);
      const q = st.prev?.get(id);
      if (q !== undefined && st.phi < 1) p = q + (p - q) * st.phi;
      const pts: [number, number][] = [];
      const steps = 2 + Math.ceil(len / 5);
      for (let j = 0; j <= steps; j++) pts.push(X(this.point(m, Math.max(0, p - len + (len * j) / steps))));
      ctx.strokeStyle = kind === 2 ? TRAM : kind === 1 ? BIKE : sp < 2 ? SLOW : CAR;
      ctx.lineWidth = Math.max(1.4, (kind === 2 ? 0.62 : kind === 1 ? 0.24 : 0.5) * W * k);
      ctx.beginPath();
      ctx.moveTo(...pts[0]);
      for (let j = 1; j < pts.length; j++) ctx.lineTo(...pts[j]);
      ctx.stroke();
    }

    // signal heads: the stop line of each approach lane in its group's colour
    const heads: [number, number, number][] = [];   // lane, group, lateral nudge
    for (const mv of S.moves) {
      if (mv.group < 0 || heads.some((x) => x[0] === mv.from && x[1] === mv.group)) continue;
      heads.push([mv.from, mv.group, 0]);
    }
    for (const hd of heads) {
      const L = S.lanes[hd[0]], [leg, lat] = PLAN[L.name], g = hd[1];
      const bike = S.groups[g].mode === 'bike';
      const col = SIG[st.signals[g]];
      if (bike) {   // sg3: the bicycle signal, a dot beside the shared stop line
        const p = X(legPoint(leg, lat - 0.75 * W, B(leg) + 1.4));
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(2, 0.55 * k), 0, 2 * Math.PI); ctx.fill();
        continue;
      }
      const a = X(legPoint(leg, lat - 0.48 * W, B(leg) + 0.4)), b = X(legPoint(leg, lat + 0.48 * W, B(leg) + 0.4));
      ctx.strokeStyle = col;
      ctx.lineWidth = Math.max(2.5, 0.9 * k);
      if (st.signals[g] === 2) { ctx.shadowColor = col; ctx.shadowBlur = 6; }
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      ctx.shadowBlur = 0;
      if (st.signals[g] === 1) {   // red-amber: red and amber together
        const a2 = X(legPoint(leg, lat - 0.48 * W, B(leg) + 0.4 + 1.0)), b2 = X(legPoint(leg, lat + 0.48 * W, B(leg) + 0.4 + 1.0));
        ctx.strokeStyle = SIG[0]; ctx.beginPath(); ctx.moveTo(...a2); ctx.lineTo(...b2); ctx.stroke();
      }
      if (!st.compact) {
        const t = X(legPoint(leg, lat, B(leg) - 2.2));
        label(c, S.groups[g].name.replace('sg', ''), t[0], t[1], 'rgba(235,230,216,0.5)', 'center', 8);
      }
    }

    // arrivals held outside a full approach
    for (let l = 0; l < S.lanes.length; l++) {
      if (!st.outside[l]) continue;
      const L = S.lanes[l], [leg, lat] = PLAN[L.name];
      const p = X(legPoint(leg, lat, B(leg) + u(this.feedOff[l] + L.len) + 2.5));
      label(c, `+${st.outside[l]}`, p[0], p[1], SLOW, 'center', 9);
    }

    // legs, title, clock
    for (const [leg, t] of [['N', 'N'], ['S', 'S'], ['E', 'E'], ['W', 'W']] as [Leg, string][]) {
      const p = X(legPoint(leg, 0, B(leg) + u(300) + (leg === 'N' || leg === 'S' ? 3.5 : 5)));
      label(c, t, p[0], p[1], SCOPE.text, 'center', 10);
    }
    label(c, st.clock, w - 10, 12, SCOPE.ink, 'right', 11);
    label(c, st.stageLine, 10, h - 12, SCOPE.text, 'left', 9.5);
    if (!st.compact && w >= 520) label(c, `dashes: ${NEAR} m from the stop line; beyond, ${FAR}:1`, w - 10, h - 12, SCOPE.faint, 'right', 8.5);
  }
}

/** The running-delay chart and the stage strips of the three controllers. */
export function drawChart(c: Canvas2D, o: {
  delay: Float32Array[]; stage: Int8Array[]; t: number; names: string[]; colors: string[]; accent: string; january: number;
}) {
  const { ctx, w, h } = c;
  ctx.fillStyle = SCOPE.bg;
  ctx.fillRect(0, 0, w, h);
  const padL = 66, padR = 10, padT = 10, strip = 7, gap = 3, n = o.delay.length;
  const ih = h - padT - 16 - n * (strip + gap), iw = w - padL - padR;
  let ymax = o.january * 1.15;
  for (const d of o.delay) for (let i = 60; i <= o.t; i++) if (Number.isFinite(d[i])) ymax = Math.max(ymax, d[i]);
  ymax = Math.ceil(Math.min(ymax, 400) / 10) * 10;
  const X = (t: number) => padL + (t / 3600) * iw, Y = (v: number) => padT + ih - (Math.min(v, ymax) / ymax) * ih;
  ctx.strokeStyle = SCOPE.grid; ctx.lineWidth = 1;
  ctx.beginPath();
  for (let m = 0; m <= 60; m += 10) { const x = Math.round(X(m * 60)) + 0.5; ctx.moveTo(x, padT); ctx.lineTo(x, padT + ih); }
  for (let j = 0; j <= 2; j++) { const y = Math.round(padT + (ih * j) / 2) + 0.5; ctx.moveTo(padL, y); ctx.lineTo(padL + iw, y); }
  ctx.stroke();
  label(c, `${ymax}`, padL - 4, padT + 2, SCOPE.faint, 'right', 8.5);
  label(c, `${ymax / 2}`, padL - 4, padT + ih / 2, SCOPE.faint, 'right', 8.5);
  label(c, 's/veh', padL - 4, padT + ih, SCOPE.faint, 'right', 8.5);
  for (let m = 0; m <= 60; m += 10) label(c, `${m}′`, X(m * 60), h - 6, SCOPE.faint, 'center', 8.5);
  for (let k = n - 1; k >= 0; k--) {
    const d = o.delay[k];
    ctx.strokeStyle = o.colors[k]; ctx.lineWidth = k === 0 ? 1.8 : 1.4;
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i <= o.t; i += 5) {
      const v = d[i];
      if (!Number.isFinite(v) || i < 60) { pen = false; continue; }
      if (pen) ctx.lineTo(X(i), Y(v)); else { ctx.moveTo(X(i), Y(v)); pen = true; }
    }
    ctx.stroke();
  }
  // the real controller's January figure, as a reference line only
  ctx.setLineDash([4, 4]); ctx.strokeStyle = 'rgba(235,230,216,0.35)';
  ctx.beginPath(); ctx.moveTo(padL, Y(o.january)); ctx.lineTo(padL + iw, Y(o.january)); ctx.stroke(); ctx.setLineDash([]);
  label(c, `real controller, January (published): ${o.january.toFixed(1)}`, padL + iw - 2, Y(o.january) - 6, SCOPE.faint, 'right', 8);
  for (let k = 0; k < n; k++) {
    const y = padT + ih + 6 + k * (strip + gap), s = o.stage[k];
    for (let i = 0; i < o.t; i++) {
      const v = s[i];
      if (v < 0) continue;
      ctx.fillStyle = STAGE_COLORS[v];
      ctx.fillRect(X(i), y, Math.max(1, X(i + 1) - X(i)), strip);
    }
    label(c, o.names[k], padL - 4, y + strip / 2, o.colors[k], 'right', 8);
  }
}
