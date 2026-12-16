"""FEDS-like fire-event perimeters from VIIRS fire pixels: one emulator for what FireCast and FireDetective each built.

Opt-in. Nothing in FireSim calls this unless asked: `observe(..., feds=...)` or `feds.perimeters(...)`. Added on
11 Dec 2026 (backlog `firesim-p2`, HANDOFF section 4 item 6); the models still use their own copies until their next
retrain.

What it emulates. FEDS (Chen et al. 2022; the truth product in FireData) builds each 12-hourly perimeter from all the
VIIRS active-fire pixels assigned to a fire so far: a concave hull buffered by about half a VIIRS pixel (FireCast's
description). Perimeters only grow. The active fire line is the part of the perimeter near the newest pixels. On a
raster, for steps k = 0, 1, ... in time order:

    U_k    = U_{k-1} | footprint(detections of step k)
    M_k    = fill_holes(closing(B_k, radius close_m)) | M_{k-1}       B_k = U_k, or U_k | M_{k-1} ('hull', below)
    line_k = boundary(M_k) & (within line_m of the centre cells of step k's detections)      (optional)

Options (all in metres, so a preset keeps its physical size on another grid):

| option        | 'firecast'                       | 'firedetective'                         |
|---------------|----------------------------------|-----------------------------------------|
| footprint     | 'disk': a disk of radius         | 'pixel': the detection's own pixel,     |
|               | buffer_m around the pixel-centre | pix_km_scan x pix_km_track x            |
|               | cell (scan angle ignored)        | pixel_scale, axis-aligned (scan = E-W)  |
| buffer_m      | 190                              | (unused)                                |
| pixel_scale   | (unused)                         | 1.0                                     |
| close_m       | 1000                             | 540 (3 cells at 180 m)                  |
| line_m        | 500                              | None (no fire line)                     |
| init_mode     | 'hull'                           | 'union'                                 |
| false_alarms  | 'keep'                           | 'drop'                                  |
| window        | 'firecast'                       | 'firedetective'                         |
| grid fitted   | 90 m                             | 180 m                                   |

- init_mode: how a sequence continues from an observed perimeter `init_mask`. 'hull' (FireCast's twin) closes over
  the previous mask and the new footprints together; 'union' (FireDetective's twin) ORs the initial mask in after.
  Without an initial mask the two are identical.
- false_alarms and window apply only when grouping `observe()` output into steps (`from_observation`): keep or drop
  detections with true_fire False, and which local solar hours count as a FEDS day (PM) or night (AM) step
  (`half_day_label`). For S-NPP passes (about 01:30 and 13:30 local) both windows give the same steps.

Exact reproduction (tests/test_firesim_observe_feds.py, synthetic burn-time grids):
- preset 'firecast' == models/firecast/training/src/feds_emu.py `sequence()` with the shipped calibration
  training/results/calib_feds.json 'best' (b_m 190, a_m 1000, d_m 500), the values its simbank.py and twin.py load.
  feds_emu.DEFAULT (190, 600, 750) is the pre-calibration value and is not used by any FireCast script.
- preset 'firedetective' at a 180 m grid == models/firedetective/training/feats.py `feds_emulate()` with FEDS_PARAMS
  (close_cells 3, shrink 1.0). Its disk(3) closing is the same set as a 540 m Euclidean closing at 180 m. With
  init_mode 'union' it also equals twin.py's `feds_emulate(...) | m0`.

Default preset: 'firecast' (see CALIBRATION and docs/fire-platform.md, 11 Dec 2026). It rests on dev data and on the
product's algorithm, not on any exam: FireCast's fit scored shape and area on the 40 dev fires (mean Dice 0.950,
median log10 area ratio -0.005) and its buffer landed at 190 m, half the 375 m nadir pixel, as FEDS buffers;
FireDetective's fit scored area only (median log10 ratio +0.012) at 180 m and has no fire line.
"""
import numpy as np
import pandas as pd

NADIR_PIX_KM = 0.375          # VIIRS I-band at nadir; used when a detection carries no pixel size

PRESETS = {
    'firecast': dict(footprint='disk', buffer_m=190.0, pixel_scale=1.0, close_m=1000.0, line_m=500.0,
                     init_mode='hull', false_alarms='keep', window='firecast'),
    'firedetective': dict(footprint='pixel', buffer_m=190.0, pixel_scale=1.0, close_m=540.0, line_m=None,
                          init_mode='union', false_alarms='drop', window='firedetective'),
}
DEFAULT_PRESET = 'firecast'

# Where each preset's numbers came from. Dev fires only; no exam fire was loaded by either fit.
CALIBRATION = {
    'firecast': dict(
        source='models/firecast/training/src/calib_feds.py -> training/results/calib_feds.json',
        data='40 dev fires: real VIIRS S-NPP pixel centres (FEDS-MTBS firepix) vs real FEDS perimeters and fire '
             'lines, rasterised at 90 m, all 12-h steps, cropped to the final mask + 3.6 km',
        grid=dict(b_m=[150, 190, 250], a_m=[0, 300, 600, 1000, 1500], d_m=[375, 500, 750, 1000, 1500]),
        criterion='max mean Dice over steps (b, a); then max mean fire-line F1 with 1-cell tolerance (d)',
        result=dict(dice_mean=0.9496, log10_area_ratio_median=-0.0052, line_f1_mean=0.622)),
    'firedetective': dict(
        source='models/firedetective/training/calib_feds.py -> training/results/calib_feds.json',
        data='40 dev fires: real VIIRS S-NPP pixels with their scan/track sizes (FEDS-MTBS firepix DS, DT) vs real '
             'FEDS perimeters rasterised at 180 m, 1,646 half-day steps with real area > 0',
        grid=dict(close_cells=[0, 1, 2, 3, 4], shrink=[0.5, 0.75, 1.0]),
        criterion='min median |log10((emulated + 1) / (real + 1))| area ratio; no shape score, no fire line',
        result=dict(log10_area_ratio_median=0.0125, abs_log10_median=0.0203, p10=-0.0187, p90=0.0822)),
}

_OPTIONS = set(PRESETS['firecast'])


def options(preset=None, **overrides):
    """The full option dict for a preset (default DEFAULT_PRESET) with overrides applied and checked."""
    name = DEFAULT_PRESET if preset is None else preset
    if name not in PRESETS:
        raise ValueError(f'unknown FEDS preset {name!r}; choose from {sorted(PRESETS)}')
    bad = set(overrides) - _OPTIONS
    if bad:
        raise TypeError(f'unknown FEDS option(s) {sorted(bad)}; options are {sorted(_OPTIONS)}')
    P = dict(PRESETS[name])
    P.update(overrides)
    if P['footprint'] not in ('disk', 'pixel'):
        raise ValueError("footprint must be 'disk' or 'pixel'")
    if P['init_mode'] not in ('hull', 'union'):
        raise ValueError("init_mode must be 'hull' or 'union'")
    if P['false_alarms'] not in ('keep', 'drop'):
        raise ValueError("false_alarms must be 'keep' or 'drop'")
    if P['window'] not in ('firecast', 'firedetective'):
        raise ValueError("window must be 'firecast' or 'firedetective'")
    if P['close_m'] < 0 or (P['footprint'] == 'disk' and P['buffer_m'] < 0):
        raise ValueError('close_m and buffer_m must be >= 0')
    return P


# ---------------------------------------------------------------------------------------------- raster pieces
def points_raster(rows, cols, shape):
    """Cells holding a detection centre (row/col in model-cell units, rounded half to even); outside cells dropped."""
    m = np.zeros(shape, bool)
    r = np.round(np.asarray(rows, float)).astype(int)
    c = np.round(np.asarray(cols, float)).astype(int)
    k = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    m[r[k], c[k]] = True
    return m


def disk_footprint(pts, res, buffer_m):
    """Cells whose centre is within buffer_m of a detection-centre cell."""
    if not pts.any():
        return np.zeros_like(pts)
    from scipy import ndimage
    return ndimage.distance_transform_edt(~pts, sampling=res) <= buffer_m


def pixel_footprint(shape, x0, y1, res, xs, ys, ds_km, dt_km, scale=1.0):
    """Rasterise each detection's pixel (ds x dt km, scaled, centred at x, y, axis-aligned) on a grid with top-left
    corner (x0, y1). A pixel covers at least one cell along each axis; parts outside the grid are clipped."""
    m = np.zeros(shape, bool)
    ny, nx = shape
    for x, y, a, b in zip(xs, ys, ds_km, dt_km):
        hx = 500.0 * a * scale
        hy = 500.0 * b * scale
        c0 = int(np.floor((x - hx - x0) / res + 0.5))
        c1 = int(np.floor((x + hx - x0) / res + 0.5))
        r0 = int(np.floor((y1 - (y + hy)) / res + 0.5))
        r1 = int(np.floor((y1 - (y - hy)) / res + 0.5))
        c0, c1 = max(c0, 0), min(max(c1, c0 + 1), nx)
        r0, r1 = max(r0, 0), min(max(r1, r0 + 1), ny)
        if c0 < nx and r0 < ny and c1 > 0 and r1 > 0:
            m[r0:r1, c0:c1] = True
    return m


def close_fill(m, res, close_m):
    """Euclidean morphological closing with a disk of radius close_m (padded, so the grid edge does not erode it),
    then hole filling."""
    from scipy import ndimage
    if not m.any():
        return m.copy()
    if close_m > 0:
        p = int(np.ceil(close_m / res)) + 2
        mp = np.pad(m, p)
        dil = ndimage.distance_transform_edt(~mp, sampling=res) <= close_m
        clo = ndimage.distance_transform_edt(dil, sampling=res) > close_m
        m = clo[p:-p, p:-p] | m
    return ndimage.binary_fill_holes(m)


def boundary(m):
    """Mask cells with an 8-neighbour outside the mask (or on the grid edge)."""
    if not m.any():
        return np.zeros_like(m)
    from scipy import ndimage
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def fire_line(mask, pts, res, line_m):
    """Perimeter cells within line_m of the step's detection-centre cells."""
    if not pts.any() or not mask.any():
        return np.zeros_like(mask)
    from scipy import ndimage
    return boundary(mask) & (ndimage.distance_transform_edt(~pts, sampling=res) <= line_m)


# ---------------------------------------------------------------------------------------------- inputs
def _col(s, *names):
    for n in names:
        if n in s and s[n] is not None:
            return np.asarray(s[n], float)
    return None


def _step_arrays(s, shape, res, x0, y1):
    """One step's detections -> dict(row, col, x, y, ds, dt, x0, y1). Accepts a DataFrame or dict with row/col
    and/or x/y (metres, pixel centres) and optional pixel sizes (pix_km_scan/pix_km_track, or ds/dt), a bool raster
    of detection-centre cells (FireCast's points_raster), or None (no detections). x/y are used only when the grid
    corner (x0, y1) is given; otherwise row/col are used and x/y are measured from a corner at (0, 0)."""
    if isinstance(s, np.ndarray) and s.dtype == bool:
        if s.shape != tuple(shape):
            raise ValueError(f'point raster shape {s.shape} != grid shape {tuple(shape)}')
        r, c = np.nonzero(s)
        row, col, x, y, ds, dt = r.astype(float), c.astype(float), None, None, None, None
    elif s is None:
        row, col, x, y, ds, dt = np.zeros(0), np.zeros(0), None, None, None, None
    else:
        row, col = _col(s, 'row'), _col(s, 'col')
        x, y = _col(s, 'x'), _col(s, 'y')
        ds, dt = _col(s, 'pix_km_scan', 'ds'), _col(s, 'pix_km_track', 'dt')
        if (row is None or col is None) and (x is None or y is None):
            if isinstance(s, pd.DataFrame) and len(s) == 0:          # observe() with no detections: no columns
                row, col = np.zeros(0), np.zeros(0)
            else:
                raise ValueError('each step needs row/col or x/y')
    has_rc = row is not None and col is not None
    has_xy = x is not None and y is not None
    if x0 is None or y1 is None:
        if not has_rc:
            raise ValueError('x/y detections need the grid corner x0, y1')
        gx0 = gy1 = 0.0
        x, y = gx0 + (col + 0.5) * res, gy1 - (row + 0.5) * res
    else:
        gx0, gy1 = x0, y1
        if not has_rc:
            col = (x - gx0) / res - 0.5
            row = (gy1 - y) / res - 0.5
        if not has_xy:
            x, y = gx0 + (col + 0.5) * res, gy1 - (row + 0.5) * res
    n = len(row)
    ds = np.full(n, NADIR_PIX_KM) if ds is None else ds
    dt = np.full(n, NADIR_PIX_KM) if dt is None else dt
    return dict(row=row, col=col, x=x, y=y, ds=ds, dt=dt, x0=gx0, y1=gy1)


# ---------------------------------------------------------------------------------------------- the emulator
def perimeters(steps, shape, res, x0=None, y1=None, preset=None, init_mask=None, **overrides):
    """FEDS-like cumulative perimeters (and fire lines) from per-step detections.

    steps: list, in time order, one entry per 12-hourly step (an empty step keeps the previous perimeter): a
        DataFrame/dict of detections (row/col in model cells and/or x/y in metres; pixel sizes pix_km_scan,
        pix_km_track or ds, dt in km) or a bool raster of detection-centre cells.
    shape, res: the grid (rows, cols) and cell size in metres. x0, y1: the grid's top-left corner in metres, needed
        when detections carry only x/y (FireDetective's convention); optional otherwise.
    preset: 'firecast' (default) or 'firedetective'; overrides: any option in the module docstring.
    init_mask: an observed perimeter to continue from (bool raster), combined as options' init_mode says.
    Returns dict(masks=bool [n, ny, nx], lines=bool [n, ny, nx] or None, options=dict).
    """
    P = options(preset, **overrides)
    shape = tuple(int(v) for v in shape)
    U = np.zeros(shape, bool)
    prev = np.zeros(shape, bool) if init_mask is None else np.asarray(init_mask, bool).copy()
    hull = init_mask is not None and P['init_mode'] == 'hull'
    masks, lines = [], []
    for s in steps:
        d = _step_arrays(s, shape, res, x0, y1)
        pts = points_raster(d['row'], d['col'], shape)
        if len(d['row']):
            if P['footprint'] == 'disk':
                U |= disk_footprint(pts, res, P['buffer_m'])
            else:
                U |= pixel_footprint(shape, d['x0'], d['y1'], res, d['x'], d['y'], d['ds'], d['dt'],
                                     P['pixel_scale'])
        M = close_fill(U | prev if hull else U, res, P['close_m']) | prev
        masks.append(M)
        if P['line_m'] is not None:
            lines.append(fire_line(M, pts, res, P['line_m']))
        prev = M
    empty = np.zeros((0,) + shape, bool)
    return dict(masks=np.array(masks) if masks else empty,
                lines=(np.array(lines) if lines else empty) if P['line_m'] is not None else None,
                options=P)


# ---------------------------------------------------------------------------------------------- half-day steps
def half_day_label(t, lon, window='firecast'):
    """FEDS half-day label for an overpass at UTC time t over longitude lon (local solar time = UTC + lon/15 h):
    the local date at 12:00 for a day (PM) step, at 00:00 for a night (AM) step (the night that ends that morning),
    or None if the pass falls outside the window.

    window 'firecast' (FireCast simbank/twin): PM if 10:00 <= h <= 17:00, AM if h >= 22:00 or h <= 05:00 (hours and
        minutes); other passes are dropped.
    window 'firedetective' (FireDetective simbank): day if 06 <= hour < 18, else night; no pass is dropped.
    """
    t = pd.Timestamp(t)
    if t.tz is None:
        t = t.tz_localize('UTC')
    lt = (t + pd.Timedelta(hours=lon / 15.0)).tz_convert(None)
    if window == 'firecast':
        h = lt.hour + lt.minute / 60.0
        if 10.0 <= h <= 17.0:
            return lt.normalize() + pd.Timedelta(hours=12)
        if h >= 22.0 or h <= 5.0:
            return (lt + pd.Timedelta(hours=3)).normalize()
        return None
    if window == 'firedetective':
        if 6 <= lt.hour < 18:
            return lt.normalize() + pd.Timedelta(hours=12)
        return lt.normalize() + (pd.Timedelta(days=1) if lt.hour >= 18 else pd.Timedelta(0))
    raise ValueError("window must be 'firecast' or 'firedetective'")


def from_observation(ob, shape, res, lon, x0=None, y1=None, preset=None, init_mask=None, **overrides):
    """Group an observe() result into FEDS half-day steps and emulate their perimeters.

    Every overpass in ob['overpasses'] opens its step, so a step whose passes saw nothing keeps the previous
    perimeter. Returns perimeters()'s dict plus labels (the steps' local-solar FEDS labels, in order) and
    times (each step's overpass times)."""
    P = options(preset, **overrides)
    so = ob.get('overpasses')
    times = list(so['time']) if so is not None and len(so) else []
    labs = [half_day_label(t, lon, P['window']) for t in times]
    order = sorted({lb for lb in labs if lb is not None})
    det = ob.get('detections')
    if det is None or not len(det):
        det = None
    elif P['false_alarms'] == 'drop' and 'true_fire' in det:
        det = det[det['true_fire'].astype(bool)]
    steps, step_times = [], []
    for lb in order:
        ts = [t for t, l2 in zip(times, labs) if l2 == lb]
        step_times.append(ts)
        steps.append(det[det['time'].isin(ts)] if det is not None else None)
    out = perimeters(steps, shape, res, x0=x0, y1=y1, init_mask=init_mask, **P)
    out['labels'] = order
    out['times'] = step_times
    return out
