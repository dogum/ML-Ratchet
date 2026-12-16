"""Fire persistence: OFF by default; a dev fit is available as DEV_FIT (16 Dec 2026; HANDOFF section 7 item 1).

16 Dec 2026: three knobs fitted on the 40 dev fires only (checks/persistence_dev.py -> checks/persistence_dev.json):
p_stall_day = p_stall_night = 0.5 and night_ros = 0.7, on top of the dev ROS factors (checks/replay_calibration.json).
Twins then grow on 59.8 % of FEDS half-day steps (real 59.4 %, persistence off 97.5 %) and next-day growth is
1.6x real at the median (off: 4.4x). Opt-in: persistence.run(..., persistence=DEV_FIT). DEFAULTS stay the identity,
so FireSim's default results, and the 436 published checks, do not change.

Why. Simulated fires do not stop. FireDetective's dev twins grow on 91 % of half-days; real FEDS fires on 50 %.
LawFinder found FireSim's implied next-day growth a median 36x the real one (physics p1). The models each found part
of the missing physics and wrapped FireSim with it in their own training code:
- FireDetective v2 (training/simbank.py): night recovery of fine dead fuel. 1-h moisture x f and 10-h x sqrt(f),
  weighted by a cosine that is 0 at 15 LST and 1 at 03 LST; f ~ U(1.0, 1.8) per fire.
- FireDetective v3: one wind adjustment factor for every cell, U(0.25, 0.6), in half its simulations. It raised the
  sim-vs-real per-step growth rho from 0.36 to 0.44 on dev twins.
- FireCast p1 (training/phys/p1.json, simbank.py, twin.py): a ROS factor by fire age, 2.6, 1.45, 1.3, 1.0, 1.0,
  0.9, 0.6, 0.55 for days 0-7 (the last repeats); a night ROS factor U(0.15, 1.0) on 20-08 h local segments.
- Nobody has built stalls (a half-day with no growth) or burnout (parts of the edge going out for good). Both are
  drafted here with zero probability.

This module unifies them behind one option dict. With the defaults every knob is the identity, `is_off()` is True and
`run()` calls `simulate()` once with the caller's arguments: FireSim's default results do not change. No FireSim
function calls this module. The values above are the models' priors, recorded in MODEL_PRIORS for reference; no
default uses them. DEV_FIT (below) is the only fitted set.

Night moisture and WAF act inside one simulate() call (adjusted weather columns, params['waf']). The other knobs
change the fire from one half-day to the next, so `run()` then chains half-day segments split at local solar
`day_hours` (FireCast's simbank loop), restarting each from the burned mask, and for each segment:
    ROS factor   = age_ros[age in days] x (night_ros if night)       (params['ros_adjust']['all'], composed with any
                                                                       ros_adjust the caller passes)
    stall        = the segment does not grow, with p_stall_day / p_stall_night (never the ignition segment)
    burnout      = each edge sector (n_sectors around the burned centroid) still burning goes out for good with
                   p_burnout; out sectors get a 2-cell non-burnable ring just outside the burned edge
    moisture     = m1h, m10h raised at night by night_moisture (moisture='given'; computed with the Nelson model
                   from the weather first if the caller did not give them)
    WAF          = params['waf'] = waf, if set
Random draws come only from `rng`, so a run is reproducible.

Known limit of the segmented runner (FireCast's banks share it): a restart from the burned mask drops the progress
the front made inside cells it had not finished crossing. Slow fires lose most: a TL1 timber-litter fire on a flat
41 x 41 grid at 90 m burned 5 cells in 48 h in one run and 1 cell chained in 12-h segments with every factor 1.
A GR2 grass fire on the same grid lost 8 % (661 to 610 cells in 24 h, 986 to 908 in 36 h;
test_segmented_runner_restart_loss checks the loss stays between 0 and 20 %). The fix is a warm-start ignition
(restart from the arrival-time raster, not the mask) or an hourly ROS multiplier inside the solver. Both change the
kernel, so they wait for the next physics version.

Calibration: DEV_FIT covers stalls and the night ROS factor. night_moisture, age_ros, waf and burnout are not fitted;
CALIBRATION_NEEDS lists, knob by knob, the dev data each needs (dev split only).
"""
import numpy as np
import pandas as pd

DEFAULTS = dict(
    night_moisture=1.0,      # f: 1-h moisture x f at 03 LST (x 1 at 15 LST, cosine between), 10-h x sqrt(f)
    night_ros=1.0,           # ROS factor on night segments
    age_ros=None,            # ROS factors by fire age in whole local days (index 0 = ignition day); last repeats
    waf=None,                # one midflame wind adjustment factor for every cell; None = FireSim's per-cell WAF
    p_stall_day=0.0,         # probability that a day segment (after the ignition segment) does not grow
    p_stall_night=0.0,       # same for a night segment
    p_burnout=0.0,           # probability, per segment, that each still-burning edge sector goes out for good
    n_sectors=36,            # edge sectors for burnout (10 degrees each)
    day_hours=(8.0, 20.0),   # local solar hours that start the day and night segments (FireCast)
)

# The models' own priors (draws per simulated fire), for reference. Not defaults; not fitted here.
MODEL_PRIORS = {
    'firedetective_v2_v3': dict(night_moisture=('uniform', 1.0, 1.8), waf=('uniform', 0.25, 0.6, 'in half the sims')),
    'firecast_p1': dict(age_ros=[2.6, 1.45, 1.3, 1.0, 1.0, 0.9, 0.6, 0.55], night_ros=('uniform', 0.15, 1.0)),
}

# What a calibration needs. Dev split only (40 dev fires, their 12-h FEDS steps, the 2,859 prescribed fires for
# calibration only). Every comparison is twin vs real: simulate each dev fire-day from its observed perimeter on its
# own LANDFIRE and HRRR, view it through firesim.observe and firesim.feds, and compare with the real FEDS record.
CALIBRATION_NEEDS = {
    'targets': 'dev twins grow on about half of half-days (real 50 %, sim 91 % on 11 Dec); implied next-day growth '
               'within a factor of 3 of real dev fire-days at the median (36x in p1); both from backlog firesim-p2. '
               'Met by DEV_FIT on 16 Dec 2026 (59.8 % vs real 59.4 % on the first 12 FEDS steps; next-day 1.6x)',
    'p_stall_day, p_stall_night': 'FEDS-MTBS 12-h perimeters of the 40 dev fires (1,646 half-day steps with area > '
                                  '0): share of AM and PM steps with no new area, against dev twins; HRRR hourly '
                                  'RH, wind and precipitation at the same steps to see what stalls depend on',
    'night_moisture': 'real night vs day FRP per VIIRS pixel and night vs day new area on the 40 dev fires (FEDS '
                      'firepix DNFlag, FRP); gridMET fm100/fm1000 at the dev sites (FireSim runs 2.4 points drier); '
                      'FEMS 10-h sticks (checks/fems_moisture.json, 11 Dec 2026) are daytime samples with unreliable times, so they '
                      'give no night target: FireSim 10-h is 2.5 points too dry at 13 LST but +1.2 at 05 LST on gridMET '
                      'forcing; a night-only knob would not fix the midday bias. Needs night stick data or RAWS fuel-stick '
                      'sensors',
    'night_ros': 'real AM-step vs PM-step new area on the 40 dev fires against dev twins, by HRRR night wind',
    'age_ros': 'real/twin next-day new area by days since first FEDS detection on the 40 dev fires (FireCast fitted '
               'p1 this way on twin p0); refit after the other knobs, since they overlap',
    'waf': 'per-step growth vs HRRR wind on dev twins and real dev steps (FireDetective: rho 0.36 to 0.44); LANDFIRE '
           'canopy cover, height and base height of the 40 dev fires',
    'p_burnout, n_sectors': 'FEDS active fire lines (firelines parquet) per 12-h step on the 40 dev fires: line '
                            'length / perimeter and which parts of the perimeter stop carrying a line; the 2,859 '
                            'prescribed fires (calibration only) for low-intensity burnout',
    'data in hand vs not': 'FEDS-MTBS progression, gridMET and the dev LANDFIRE/HRRR packages come from `mlratchet '
                           'data fire` (not in this checkout); FEMS stick samples are fetched by data/scripts/fetch_fems.py '
                           '(daytime only); ICS-209-PLUS suppression records are a public download, not yet fetched '
                           '(backlog fire-data)',
}

# The dev fit (16 Dec 2026). Grid p_stall (day = night) in {0.45, 0.5, 0.55} x night_ros in {0.5, 0.7, 1.0}, 2 seeds
# each, chosen by squared error on the real AM and PM growth shares of the 40 dev fires' first 12 FEDS steps (66.1 %,
# 53.1 %); next-day growth was a check, not a target. Split-half (19/21 fires): both halves pick p 0.5, night_ros
# 0.5 or 0.7 (the two knobs trade off; weakly identified). Cost: median next-day F1 0.155 -> 0.113 (stalls remove
# growth at random). Base: FireSim p2, dev ROS factors by fuel group, crown on, no spotting, Nelson moisture.
DEV_FIT = dict(p_stall_day=0.5, p_stall_night=0.5, night_ros=0.7)
DEV_FIT_RECORD = 'shared/fire/checks/persistence_dev.json'

_PROB = ('p_stall_day', 'p_stall_night', 'p_burnout')


def options(**overrides):
    """The full option dict: DEFAULTS with overrides applied and checked."""
    bad = set(overrides) - set(DEFAULTS)
    if bad:
        raise TypeError(f'unknown persistence option(s) {sorted(bad)}; options are {sorted(DEFAULTS)}')
    P = dict(DEFAULTS)
    P.update(overrides)
    for k in _PROB:
        if not 0.0 <= float(P[k]) <= 1.0:
            raise ValueError(f'{k} must be in [0, 1]')
    if P['night_moisture'] < 1.0:
        raise ValueError('night_moisture must be >= 1 (night recovery only adds moisture)')
    if P['night_ros'] <= 0 or (P['age_ros'] is not None and (len(P['age_ros']) == 0 or min(P['age_ros']) <= 0)):
        raise ValueError('ROS factors must be > 0')
    if P['waf'] is not None and not 0.0 < float(P['waf']) <= 1.0:
        raise ValueError('waf must be in (0, 1]')
    if int(P['n_sectors']) < 1:
        raise ValueError('n_sectors must be >= 1')
    d0, d1 = P['day_hours']
    if not 0.0 <= d0 < d1 <= 24.0:
        raise ValueError('day_hours must be (start, end) with 0 <= start < end <= 24')
    return P


def needs_segments(P):
    """True when a knob changes the fire from one half-day to the next (ROS factors, stalls, burnout). Night moisture
    and WAF act through the weather and the parameters, inside one simulate() call."""
    return (P['night_ros'] != 1.0 or P['age_ros'] is not None or P['p_stall_day'] > 0.0
            or P['p_stall_night'] > 0.0 or P['p_burnout'] > 0.0)


def is_off(P):
    """True when every knob is the identity (then run() is exactly simulate())."""
    return not needs_segments(P) and P['night_moisture'] == 1.0 and P['waf'] is None


# ---------------------------------------------------------------------------------------------- pieces
def _local(t, lon):
    """Local solar time of a UTC time, rounded to the second (lon/15 h is rarely a whole number of nanoseconds)."""
    return (pd.Timestamp(t) + pd.Timedelta(hours=lon / 15.0)).round('s')


def local_hour(t, lon):
    """Local solar hour of a UTC time (to the second)."""
    lt = _local(t, lon)
    return (lt - lt.normalize()) / pd.Timedelta(hours=1)


def segments(start, end, lon, day_hours=(8.0, 20.0)):
    """Split [start, end] at local solar day_hours: list of (t0, t1, night), as FireCast's simbank loop does
    (day = day_hours[0] <= h < day_hours[1])."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    b = [pd.Timedelta(hours=float(h)) for h in day_hours]
    one = pd.Timedelta(days=1)
    out, t = [], start
    while t < end:
        lt = _local(t, lon)
        day0 = lt.normalize()
        night = not (b[0] <= lt - day0 < b[1])
        nxt = next(day0 + k * one + bb for k in (0, 1) for bb in b if day0 + k * one + bb > lt)
        t2 = min(t + (nxt - lt), end)
        out.append((t, t2, night))
        t = t2
    return out


def age_factor(age_days, age_ros):
    """ROS factor for a fire age in whole local days; the table's last value repeats. None -> 1."""
    if age_ros is None:
        return 1.0
    return float(age_ros[min(max(int(age_days), 0), len(age_ros) - 1)])


def night_weight(local_hours):
    """0 at 15 LST, 1 at 03 LST, cosine between (FireDetective v2)."""
    lh = np.asarray(local_hours, float)
    return 0.5 * (1 - np.cos(2 * np.pi * (lh - 15.0) / 24.0))


def night_moisture(weather, lon, f, moisture_params=None):
    """Weather with m1h x (1 + (f - 1) w) and m10h x sqrt(that), w = night_weight at each hour (+0.5 h, the hour's
    middle, as FireDetective did). Dead moisture is computed with the Nelson model first if the weather lacks it.
    f = 1 returns the moisture unchanged."""
    w = weather.copy()
    if any(c not in w for c in ('m1h', 'm10h', 'm100h')):
        from .moisture import dead_moisture
        md = dead_moisture(w, method='nelson', params=moisture_params)
        w['m1h'], w['m10h'], w['m100h'] = md['m1h'], md['m10h'], md['m100h']
    if f != 1.0:
        idx = w.index if w.index.tz is not None else w.index.tz_localize('UTC')
        lh = (idx.tz_convert(None) + pd.Timedelta(hours=lon / 15.0)).hour.to_numpy() + 0.5
        fac = 1.0 + (f - 1.0) * night_weight(lh)
        w['m1h'] = w['m1h'] * fac
        w['m10h'] = w['m10h'] * np.sqrt(fac)
    return w


def sector_of(rows, cols, centroid, n_sectors):
    """Angular sector (from north, clockwise) of cells around a centroid (row, col)."""
    ang = np.degrees(np.arctan2(np.asarray(cols) - centroid[1], -(np.asarray(rows) - centroid[0]))) % 360.0
    return (ang // (360.0 / n_sectors)).astype(int) % n_sectors


def burnout_ring(burned, out_sectors, width=2):
    """Non-burnable ring (width cells) just outside the burned edge, in the sectors that went out
    (FireCast's contained_ring, any number of sectors)."""
    from scipy import ndimage
    out_sectors = np.asarray(out_sectors, bool)
    if not burned.any() or not out_sectors.any():
        return np.zeros_like(burned)
    ring = ndimage.binary_dilation(burned, iterations=width) & ~burned
    rr, cc = np.nonzero(ring)
    br, bc = np.nonzero(burned)
    keep = out_sectors[sector_of(rr, cc, (br.mean(), bc.mean()), len(out_sectors))]
    m = np.zeros_like(burned)
    m[rr[keep], cc[keep]] = True
    return m


# ---------------------------------------------------------------------------------------------- the runner
def run(landscape, weather, ignition, start, end, persistence=None, rng=None, lon=None, age0=0, **simulate_kw):
    """simulate() with persistence. persistence: None or a dict of options (see DEFAULTS).

    Off (None, {} or all defaults): returns simulate(landscape, weather, ignition, start, end, rng=rng,
    **simulate_kw), unchanged. On: half-day segments as in the module docstring; lon (local solar time) from the
    argument or the landscape's meta; age0 is the fire's age in days at `start` (e.g. days since first detection).
    Returns a dict with arrival_time (h since start), rasters (ros, heat_per_area, fire_type, waf of the segment that
    burned each cell), meta, fuel_raster, start, end (so observe() can view it), segments (one row per segment) and
    persistence (the options)."""
    from .simulate import simulate
    from .landscape import as_landscape
    P = options(**(persistence or {}))
    if is_off(P):
        return simulate(landscape, weather, ignition, start, end, rng=rng, **simulate_kw)
    ls = as_landscape(landscape)
    if lon is None:
        lon = ls.meta.get('lon')
    if lon is None:
        raise ValueError('persistence needs the longitude (lon=... or landscape meta lon) for local solar time')
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    start = start.tz_localize('UTC') if start.tz is None else start
    end = end.tz_localize('UTC') if end.tz is None else end
    kw = dict(simulate_kw)
    if kw.pop('prepared', None) is not None:
        raise ValueError('prepared fields would skip the persistence weather and parameters')
    user_params = dict(kw.pop('params', None) or {})
    ub = kw.pop('barriers', None)
    user_bars = [] if ub is None else (list(ub) if isinstance(ub, list) else [ub])
    moisture = kw.pop('moisture', 'nelson')
    w = weather
    if P['night_moisture'] != 1.0:
        if moisture not in ('nelson', 'given'):
            raise ValueError("night_moisture works on Nelson or given dead moisture")
        w = night_moisture(weather, lon, P['night_moisture'], user_params.get('nelson'))
        moisture = 'given'
    if P['waf'] is not None:
        user_params['waf'] = float(P['waf'])
    if not needs_segments(P):                                # one call: no restart, no lost sub-cell progress
        o = simulate(ls, w, ignition, start, end, moisture=moisture, params=user_params, barriers=ub, rng=rng, **kw)
        o['segments'] = None
        o['persistence'] = P
        return o
    kw.pop('return_perimeters', None)
    for k in ('suppression', 'perimeter_times'):
        if kw.pop(k, None) is not None:
            raise NotImplementedError(f'{k} with half-day segments is not drafted: each segment restarts its clock')
    base_adj = dict(user_params.get('ros_adjust') or {})
    rng = np.random.default_rng(rng)
    ny, nx = ls.shape
    arr = np.full((ny, nx), np.nan)
    rast = dict(ros=np.full((ny, nx), np.nan), heat_per_area=np.full((ny, nx), np.nan),
                fire_type=np.zeros((ny, nx), np.int8), waf=np.full((ny, nx), np.nan, np.float32))
    out_sectors = np.zeros(int(P['n_sectors']), bool)
    barrier = np.zeros((ny, nx), bool)
    rows = []
    age = int(age0)
    segs = segments(start, end, lon, P['day_hours'])
    for si, (t0, t1, night) in enumerate(segs):
        burned = np.isfinite(arr)
        if si > 0 and not burned.any():
            break
        if si > 0 and not night and local_hour(t0, lon) == float(P['day_hours'][0]):
            age += 1                                         # a new local day starts the day segment
        f = age_factor(age, P['age_ros']) * (P['night_ros'] if night else 1.0)
        stalled = si > 0 and rng.random() < (P['p_stall_night'] if night else P['p_stall_day'])
        if si > 0 and P['p_burnout'] > 0:
            out_sectors |= ~out_sectors & (rng.random(len(out_sectors)) < P['p_burnout'])
            barrier |= burnout_ring(burned, out_sectors)
        row = dict(t0=t0, t1=t1, night=night, age_days=age, ros_factor=f, stalled=bool(stalled),
                   sectors_out=int(out_sectors.sum()), new_cells=0)
        seed = int(rng.integers(1 << 30))                    # drawn every segment, so a stall does not shift the rest
        if not stalled:
            adj = dict(base_adj)
            adj['all'] = adj.get('all', 1.0) * f
            prm = dict(user_params, ros_adjust=adj)
            bars = user_bars + ([barrier.copy()] if barrier.any() else [])
            ign = ignition if si == 0 else {'mask': burned}
            o = simulate(ls, w, ign, t0, t1, moisture=moisture, params=prm, barriers=bars or None,
                         return_perimeters=False, rng=seed, **kw)
            a = o['arrival_time']
            new = np.isfinite(a) & ~burned
            sh = (t0 - start) / pd.Timedelta(hours=1)
            arr[new] = sh + a[new]
            for k in rast:
                rast[k][new] = np.asarray(o['rasters'][k])[new]
            row['new_cells'] = int(new.sum())
        rows.append(row)
    meta = dict(ls.meta)
    meta.setdefault('res_m', ls.res)
    meta.setdefault('lon', lon)
    return dict(arrival_time=arr, rasters=rast, meta=meta, fuel_raster=np.asarray(ls['fuel']), start=start, end=end,
                segments=pd.DataFrame(rows), persistence=P)
