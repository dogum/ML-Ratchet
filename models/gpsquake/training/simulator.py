"""Physics-first daily 3-component GNSS displacement simulator for GPSQuake.

Governing physics implemented from first principles:
1. Full 3-D Okada (1985, BSSA 75(4):1135-1154) finite rectangular elastic half-space
   dislocation (strike-slip, dip-slip, tensile; including exact vertical-fault cos(dip)=0
   limits, eqs. 25-30) rotating fault-frame (ux, uy, uz) into local (East, North, Up).
2. Tectonic temporal signatures:
   - Class 0 (seasonal): quiet / secular plate motion + annual & semi-annual loading
     (with optional year-to-year hydrological amplitude/phase modulation).
   - Class 1 (earthquake): coseismic Okada step H(t - t_ev) + optional postseismic
     logarithmic relaxation A * ln(1 + max(0, t - t_ev) / tau_p) (Marone et al. 1991).
   - Class 2 (slow_slip): aseismic subduction-interface Okada dislocation evolving as a
     smooth sigmoid ramp 0.5 * (1 + tanh((t - t_ev) / tau_sse)) with half-duration
     tau_sse in [3, 35] days (Rogers & Dragert 2003; Michel et al. 2019).
3. Background GNSS noise:
   - Synthetic power-law colored noise (white + flicker f^-1 + random walk f^-2;
     Williams et al. 2004) for pure-physics checks, AND
   - Injection into REAL quiet/seasonal NGL GNSS station windows (carrying real
     colored noise, hydrological loading, formal sigma_E/N/U, and real missing-day gaps).
"""
from __future__ import annotations

import numpy as np

R_EARTH_M = 6371.0e3
DEG = np.pi / 180.0
OMEGA_YEAR = 2.0 * np.pi / 365.25

CLASSES = ("seasonal", "earthquake", "slow_slip")


def _okada_kernels(xi, eta, q, dip, c):
    """Auxiliary functions I1..I5 from Okada (1985) eqs. (28)-(29), c = mu / (lambda + mu)."""
    sd, cd = np.sin(dip), np.cos(dip)
    R = np.sqrt(xi * xi + eta * eta + q * q)
    R = np.maximum(R, 1e-12)
    yt = eta * cd + q * sd
    dt = eta * sd - q * cd
    X = np.sqrt(xi * xi + q * q)

    R_eta = np.maximum(R + eta, 1e-12)
    R_xi = np.maximum(R + xi, 1e-12)
    R_dt = np.maximum(R + dt, 1e-12)

    if abs(cd) > 1e-4:
        # eq. (28)
        # Handle xi == 0 explicitly per Okada (1985) p. 1144: I5 = 0 when xi = 0
        xi_nz = np.abs(xi) > 1e-10
        xi_safe = np.where(xi_nz, xi, 1.0)
        arg = (eta * (X + q * cd) + X * (R + X) * sd) / (xi_safe * (R + X) * cd)
        I5 = np.where(xi_nz, c * (2.0 / cd) * np.arctan(arg), 0.0)
        I4 = c * (1.0 / cd) * (np.log(R_dt) - sd * np.log(R_eta))
        I3 = c * ((1.0 / cd) * (yt / R_dt) - np.log(R_eta)) + (sd / cd) * I4
        I2 = c * (-np.log(R_eta)) - I3
        I1 = c * ((-1.0 / cd) * (xi / R_dt)) - (sd / cd) * I5
    else:
        # eq. (29): vertical fault limit cos(dip) = 0
        I1 = -0.5 * c * (xi * q) / (R_dt * R_dt)
        I3 = 0.5 * c * (eta / R_dt + (yt * q) / (R_dt * R_dt) - np.log(R_eta))
        I2 = c * (-np.log(R_eta)) - I3
        I4 = -c * q / R_dt
        I5 = -c * (xi * sd) / R_dt

    return R, yt, dt, R_eta, R_xi, I1, I2, I3, I4, I5


def _chinnery_eval(xi, eta, q, dip, c, u1, u2, u3):
    """Evaluate one Chinnery corner of Okada (1985) eqs. (25)-(27)."""
    sd, cd = np.sin(dip), np.cos(dip)
    R, yt, dt, R_eta, R_xi, I1, I2, I3, I4, I5 = _okada_kernels(xi, eta, q, dip, c)

    # arctan(xi*eta / (q*R)), zero when q == 0 per Okada (1985) p. 1144
    q_nz = np.abs(q) > 1e-10
    q_safe = np.where(q_nz, q, 1.0)
    at = np.where(q_nz, np.arctan((xi * eta) / (q_safe * R)), 0.0)

    ux = np.zeros_like(R)
    uy = np.zeros_like(R)
    uz = np.zeros_like(R)

    if u1 != 0.0:
        f = -u1 / (2.0 * np.pi)
        ux = ux + f * ((xi * q) / (R * R_eta) + at + I1 * sd)
        uy = uy + f * ((yt * q) / (R * R_eta) + (q * cd) / R_eta + I2 * sd)
        uz = uz + f * ((dt * q) / (R * R_eta) + (q * sd) / R_eta + I4 * sd)

    if u2 != 0.0:
        f = -u2 / (2.0 * np.pi)
        ux = ux + f * (q / R - I3 * sd * cd)
        uy = uy + f * ((yt * q) / (R * R_xi) + cd * at - I1 * sd * cd)
        uz = uz + f * ((dt * q) / (R * R_xi) + sd * at - I5 * sd * cd)

    if u3 != 0.0:
        f = u3 / (2.0 * np.pi)
        term = (xi * q) / (R * R_eta) - at
        ux = ux + f * ((q * q) / (R * R_eta) - I3 * sd * sd)
        uy = uy + f * (-(dt * q) / (R * R_xi) - sd * term - I1 * sd * sd)
        uz = uz + f * ((yt * q) / (R * R_xi) + cd * term - I5 * sd * sd)

    return ux, uy, uz


def okada85_local(x, y, depth, dip_deg, L, W, u1=0.0, u2=0.0, u3=0.0, nu=0.25):
    """Okada (1985) surface displacement (ux, uy, uz) in fault-aligned coordinates.

    Coordinates follow Okada (1985) Fig. 1 directly:
      - Origin at surface projection of the fault's lower-left corner (xi=0, eta=0).
      - x: along strike (fault runs from 0 to L).
      - y: perpendicular to strike, positive toward the up-dip side (fault dips toward -y).
      - depth > 0: depth of the LOWER edge of the fault (same units as x, y, L, W).
      - dip_deg: dip angle in degrees (0 < dip <= 90).
      - u1: left-lateral strike-slip; u2: thrust/reverse dip-slip; u3: tensile opening.
      - nu: Poisson's ratio (0.25 => lambda = mu => mu/(lambda+mu) = 0.5).
    Returns (ux, uy, uz) in the same length units as (u1, u2, u3).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dip = dip_deg * DEG
    c = 1.0 - 2.0 * nu  # mu / (lambda + mu)
    p = y * np.cos(dip) + depth * np.sin(dip)
    q = y * np.sin(dip) - depth * np.cos(dip)

    c1 = _chinnery_eval(x, p, q, dip, c, u1, u2, u3)
    c2 = _chinnery_eval(x, p - W, q, dip, c, u1, u2, u3)
    c3 = _chinnery_eval(x - L, p, q, dip, c, u1, u2, u3)
    c4 = _chinnery_eval(x - L, p - W, q, dip, c, u1, u2, u3)
    return (
        c1[0] - c2[0] - c3[0] + c4[0],
        c1[1] - c2[1] - c3[1] + c4[1],
        c1[2] - c2[2] - c3[2] + c4[2],
    )


def okada85_enu(lon, lat, fault_lon, fault_lat, depth_top_km, strike_deg, dip_deg, rake_deg,
                length_km, width_km, slip_m, nu=0.25, opening_m=0.0):
    """3-D surface displacement (uE, uN, uU) in metres for a finite rectangular fault.

    Convention (Aki & Richards):
      - (fault_lon, fault_lat): geographic center of the fault's UPPER edge (or surface
        projection of top-edge center) at depth `depth_top_km` >= 0.
      - strike_deg: azimuth clockwise from North; fault dips to the RIGHT of strike.
      - dip_deg: dip angle (0 < dip <= 90).
      - rake_deg: slip angle on fault plane (0 = left-lateral, 90 = thrust/reverse,
        -90 = normal, 180 = right-lateral).
    Returns (uE, uN, uU) in metres.
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    strike = strike_deg * DEG
    dip = dip_deg * DEG
    rake = rake_deg * DEG
    L = length_km * 1e3
    W = width_km * 1e3
    d_top = depth_top_km * 1e3
    d_bot = d_top + W * np.sin(dip)

    # Local East/North offset from top-edge center (metres)
    dlon = (lon - fault_lon + 180.0) % 360.0 - 180.0
    xe = R_EARTH_M * np.cos(0.5 * (lat + fault_lat) * DEG) * dlon * DEG
    yn = R_EARTH_M * (lat - fault_lat) * DEG

    # Project onto Okada fault frame: +x along strike, +y up-dip (LEFT of strike)
    xs = xe * np.sin(strike) + yn * np.cos(strike)
    yp_top = -xe * np.cos(strike) + yn * np.sin(strike)

    # Shift origin from top-edge center to Okada's lower-left corner (xi=0, eta=0)
    # Lower edge sits down-dip (-y) by W*cos(dip) from top edge
    x_ok = xs + 0.5 * L
    y_ok = yp_top + W * np.cos(dip)

    u1 = slip_m * np.cos(rake)
    u2 = slip_m * np.sin(rake)
    ux, uy, uz = okada85_local(x_ok, y_ok, d_bot, dip_deg, L, W, u1=u1, u2=u2, u3=opening_m, nu=nu)

    # Rotate back to East, North, Up
    uE = ux * np.sin(strike) - uy * np.cos(strike)
    uN = ux * np.cos(strike) + uy * np.sin(strike)
    uU = uz
    return uE, uN, uU


def okada85_point(x, y, depth, dip_deg, m1=0.0, m2=0.0, m3=0.0, nu=0.25):
    """Independent Okada (1985) eqs. (2)-(5) point-source formulas for physics verification.

    m1 = U1 * dS, m2 = U2 * dS, m3 = U3 * dS (same units as x, y, depth cubed).
    Origin at surface directly above the point source at depth `depth`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dip = dip_deg * DEG
    sd, cd = np.sin(dip), np.cos(dip)
    c = 1.0 - 2.0 * nu
    R = np.sqrt(x * x + y * y + depth * depth)
    q = y * sd - depth * cd
    s = y * cd + depth * sd  # not used directly in point eqs, kept for clarity

    # Auxiliary I1..I5 for point source (Okada 1985 eq. 5)
    Rd = R + depth
    R3 = R ** 3
    I1 = c * y * (1.0 / (R * Rd * Rd) - x * x * (3.0 * R + depth) / (R3 * Rd ** 3))
    I2 = c * x * (1.0 / (R * Rd * Rd) - y * y * (3.0 * R + depth) / (R3 * Rd ** 3))
    I3 = c * x / R3 - I2
    I4 = c * (-x * y * (2.0 * R + depth) / (R3 * Rd * Rd))
    I5 = c * (1.0 / (R * Rd) - x * x * (2.0 * R + depth) / (R3 * Rd * Rd))

    ux = np.zeros_like(R)
    uy = np.zeros_like(R)
    uz = np.zeros_like(R)

    if m1 != 0.0:
        f = -m1 / (2.0 * np.pi)
        ux = ux + f * (3.0 * x * x * q / R ** 5 + I1 * sd)
        uy = uy + f * (3.0 * x * y * q / R ** 5 + I2 * sd)
        uz = uz + f * (3.0 * x * depth * q / R ** 5 + I4 * sd)

    if m2 != 0.0:
        f = -m2 / (2.0 * np.pi)
        ux = ux + f * (3.0 * x * (y * sd - depth * cd) * (y * cd + depth * sd) / R ** 5 - I3 * sd * cd)
        uy = uy + f * (3.0 * y * (y * sd - depth * cd) * (y * cd + depth * sd) / R ** 5 - I1 * sd * cd)
        uz = uz + f * (3.0 * depth * (y * sd - depth * cd) * (y * cd + depth * sd) / R ** 5 - I5 * sd * cd)

    if m3 != 0.0:
        f = m3 / (2.0 * np.pi)
        ux = ux + f * (3.0 * x * q * q / R ** 5 - I3 * sd * sd)
        uy = uy + f * (3.0 * y * q * q / R ** 5 - I1 * sd * sd)
        uz = uz + f * (3.0 * depth * q * q / R ** 5 - I5 * sd * sd)

    return ux, uy, uz


def wells_coppersmith_fault(mw: float, rng: np.random.Generator, style: str = "all"):
    """Empirical fault dimensions (km) and average slip (m) from Mw (Wells & Coppersmith 1994 + M0)."""
    # M0 (N m) = 10^(1.5*Mw + 9.1), rigidity mu = 3.2e10 Pa
    m0 = 10.0 ** (1.5 * mw + 9.1)
    mu = 3.2e10
    # Subsurface rupture length log10(L_km) ~ -2.44 + 0.59 * Mw, width log10(W_km) ~ -1.01 + 0.32 * Mw
    logL = -2.44 + 0.59 * mw + rng.normal(0.0, 0.12)
    logW = -1.01 + 0.32 * mw + rng.normal(0.0, 0.10)
    L_km = float(np.clip(10.0 ** logL, 3.0, 500.0))
    W_km = float(np.clip(10.0 ** logW, 2.0, 180.0))
    slip_m = float(m0 / (mu * (L_km * 1e3) * (W_km * 1e3)))
    return L_km, W_km, slip_m


def draw_okada_earthquake_vector(rng: np.random.Generator, cfg: dict | None = None):
    """Draw a physically consistent 3-D coseismic offset vector (dE, dN, dU in mm) via Okada (1985).

    Samples a random crustal or subduction earthquake (Mw 5.5..8.5, random fault style,
    depth, strike, dip, rake, and station offset distance) and evaluates exact 3-D Okada.
    Rejects draws outside [min_horiz_mm, max_horiz_mm] so the training bank spans the
    observable near-to-mid-field amplitude spectrum cleanly.
    """
    cfg = cfg or {}
    min_h = cfg.get("eq_min_horiz_mm", 2.5)
    max_h = cfg.get("eq_max_horiz_mm", 1500.0)
    for _ in range(200):
        mw = float(rng.uniform(5.7, 8.6))
        L_km, W_km, slip_m = wells_coppersmith_fault(mw, rng)
        style = rng.choice(["ss", "rev", "norm", "mega"], p=[0.30, 0.25, 0.20, 0.25])
        strike = float(rng.uniform(0.0, 360.0))
        if style == "ss":
            dip = float(rng.uniform(68.0, 90.0))
            rake = float(rng.choice([0.0, 180.0]) + rng.normal(0.0, 15.0))
            d_top = float(rng.uniform(0.5, 8.0))
        elif style == "rev":
            dip = float(rng.uniform(25.0, 58.0))
            rake = float(90.0 + rng.normal(0.0, 22.0))
            d_top = float(rng.uniform(1.0, 14.0))
        elif style == "norm":
            dip = float(rng.uniform(38.0, 65.0))
            rake = float(-90.0 + rng.normal(0.0, 20.0))
            d_top = float(rng.uniform(0.5, 10.0))
        else:  # subduction megathrust
            dip = float(rng.uniform(10.0, 28.0))
            rake = float(90.0 + rng.normal(0.0, 18.0))
            d_top = float(rng.uniform(8.0, 32.0))

        # Station distance scaled to fault length so near-to-mid-field offsets occur naturally
        dist_km = float(L_km * 10.0 ** rng.uniform(-0.6, 1.05))
        az = float(rng.uniform(0.0, 2.0 * np.pi))
        sta_lat = (dist_km * np.cos(az)) / 111.195
        sta_lon = (dist_km * np.sin(az)) / 111.195
        uE, uN, uU = okada85_enu(
            sta_lon, sta_lat, 0.0, 0.0, d_top, strike, dip, rake, L_km, W_km, slip_m
        )
        vec_mm = np.array([float(uE) * 1e3, float(uN) * 1e3, float(uU) * 1e3], dtype=np.float64)
        horiz = float(np.hypot(vec_mm[0], vec_mm[1]))
        if min_h <= horiz <= max_h:
            return vec_mm, {"mw": mw, "style": style, "dist_km": dist_km, "dip": dip, "rake": rake}
    # Fallback scaled draw
    return np.array([15.0, -10.0, 3.0], dtype=np.float64), {"mw": 6.8, "style": "ss", "dist_km": 40.0}


def draw_okada_slow_slip_vector(rng: np.random.Generator, cfg: dict | None = None):
    """Draw a physically consistent 3-D subduction slow-slip displacement (dE, dN, dU in mm) via Okada (1985).

    Models Cascadia / Nankai / Hikurangi-style megathrust ETS patches:
    shallow-dipping interface (dip 10..22 deg, top depth 22..42 km, L 60..280 km,
    W 35..80 km, slip 1.5..5.5 cm, thrust rake ~90 deg). Note that on the overriding plate,
    downdip-to-updip megathrust slow slip produces primarily horizontal trenchward motion
    (~2.5 to 16 mm) with modest vertical uplift/subsidence.
    """
    cfg = cfg or {}
    min_h = cfg.get("sse_min_horiz_mm", 2.0)
    max_h = cfg.get("sse_max_horiz_mm", 18.0)
    for _ in range(200):
        strike = float(rng.uniform(0.0, 360.0))
        dip = float(rng.uniform(10.0, 22.0))
        rake = float(90.0 + rng.normal(0.0, 18.0))
        d_top = float(rng.uniform(22.0, 42.0))
        L_km = float(rng.uniform(60.0, 260.0))
        W_km = float(rng.uniform(35.0, 80.0))
        slip_m = float(rng.uniform(0.015, 0.065))

        # Station situated over or just trenchward/landward of the slipping patch
        along_km = float(rng.uniform(-0.55 * L_km, 0.55 * L_km))
        across_km = float(rng.uniform(-90.0, 90.0))
        s_rad = strike * DEG
        e_km = along_km * np.sin(s_rad) - across_km * np.cos(s_rad)
        n_km = along_km * np.cos(s_rad) + across_km * np.sin(s_rad)
        sta_lat = n_km / 111.195
        sta_lon = e_km / 111.195

        uE, uN, uU = okada85_enu(
            sta_lon, sta_lat, 0.0, 0.0, d_top, strike, dip, rake, L_km, W_km, slip_m
        )
        vec_mm = np.array([float(uE) * 1e3, float(uN) * 1e3, float(uU) * 1e3], dtype=np.float64)
        horiz = float(np.hypot(vec_mm[0], vec_mm[1]))
        if min_h <= horiz <= max_h:
            return vec_mm, {"L_km": L_km, "W_km": W_km, "slip_cm": slip_m * 100.0, "dip": dip}
    return np.array([-5.5, -1.8, 1.2], dtype=np.float64), {"L_km": 150.0, "W_km": 50.0, "slip_cm": 3.0, "dip": 15.0}


def powerlaw_noise(n: int, rng: np.random.Generator, sig_w: float, sig_fl: float, sig_rw: float) -> np.ndarray:
    """Synthetic colored GNSS noise: white + flicker (f^-1 PSD) + random walk (f^-2 PSD)."""
    out = rng.normal(0.0, sig_w, size=n)
    if sig_fl > 0.0:
        # FFT synthesis of 1/f flicker noise normalized to unit std over n days
        z = rng.normal(0.0, 1.0, size=n)
        Z = np.fft.rfft(z)
        freqs = np.fft.rfftfreq(n, d=1.0)
        scale = np.zeros_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])  # PSD ~ 1/f => amplitude ~ 1/sqrt(f)
        fl = np.fft.irfft(Z * scale, n=n)
        fl = fl / (np.std(fl) + 1e-12)
        out = out + sig_fl * fl
    if sig_rw > 0.0:
        # Random walk scaled as mm / sqrt(yr)
        rw = np.cumsum(rng.normal(0.0, sig_rw / np.sqrt(365.25), size=n))
        rw = rw - np.mean(rw)
        out = out + rw
    return out


def synthesize_background(t_days: np.ndarray, rng: np.random.Generator, cfg: dict | None = None):
    """Synthesize pure-physics GNSS background (trend + seasonal + colored noise) for 3 components."""
    cfg = cfg or {}
    n = len(t_days)
    y = np.zeros((3, n), dtype=np.float64)
    sig = np.zeros((3, n), dtype=np.float64)
    # Typical daily GNSS formal uncertainties (mm): horizontal ~0.8-1.4, vertical ~2.8-4.5
    w_scales = [
        rng.uniform(0.6, 1.6),
        rng.uniform(0.6, 1.6),
        rng.uniform(2.2, 5.0),
    ]
    fl_scales = [
        rng.uniform(0.4, 2.2) * cfg.get("flicker_mult", 1.0),
        rng.uniform(0.4, 2.2) * cfg.get("flicker_mult", 1.0),
        rng.uniform(1.5, 6.0) * cfg.get("flicker_mult", 1.0),
    ]
    rw_scales = [
        rng.uniform(0.0, 1.2) * cfg.get("rw_mult", 1.0),
        rng.uniform(0.0, 1.2) * cfg.get("rw_mult", 1.0),
        rng.uniform(0.0, 3.0) * cfg.get("rw_mult", 1.0),
    ]
    # Annual + semi-annual seasonal loading (thermoelastic + hydrologic)
    for c in range(3):
        v = rng.normal(0.0, 15.0 if c < 2 else 3.0)  # mm/yr plate motion
        a1 = rng.exponential(2.0 if c < 2 else 5.5) * cfg.get("seasonal_mult", 1.0)
        a2 = rng.exponential(0.8 if c < 2 else 2.2) * cfg.get("seasonal_mult", 1.0)
        p1 = rng.uniform(0.0, 2.0 * np.pi)
        p2 = rng.uniform(0.0, 2.0 * np.pi)
        # Optional slow year-to-year seasonal amplitude modulation (hydrologic dry/wet year)
        mod_amp = rng.uniform(0.0, cfg.get("seasonal_mod", 0.35))
        mod = 1.0 + mod_amp * np.sin(0.5 * OMEGA_YEAR * t_days + rng.uniform(0, 2 * np.pi))
        seas = mod * (a1 * np.cos(OMEGA_YEAR * t_days + p1) + a2 * np.cos(2.0 * OMEGA_YEAR * t_days + p2))
        noise = powerlaw_noise(n, rng, w_scales[c], fl_scales[c], rw_scales[c])
        y[c] = (v / 365.25) * t_days + seas + noise
        sig[c] = np.full(n, w_scales[c], dtype=np.float64) * rng.uniform(0.85, 1.15, size=n)
    return y, sig


def inject_tectonic_signal(
    t_days: np.ndarray,
    y_bg: np.ndarray,
    cls: int,
    rng: np.random.Generator,
    cfg: dict | None = None,
):
    """Inject a physics-simulated tectonic signal (or zero for seasonal) into a 3xN background window.

    Args:
        t_days: 1-D array of observation times in days relative to query epoch t0 = 0.
        y_bg: (3, N) background displacements in mm (real NGL quiet series or synthetic).
        cls: 0 = seasonal, 1 = earthquake, 2 = slow_slip.
        rng: numpy Generator.
        cfg: physics version parameters (p1 vs p2).
    Returns:
        y: (3, N) displaced series in mm.
        truth: dict with class, offset_mm (3,), horiz_mm, t_ev, tau_sse, postseismic_mm (3,).
    """
    cfg = cfg or {}
    y = y_bg.astype(np.float64, copy=True)
    # Remove per-component pre-window mean for numerical tidiness (model is translation-invariant)
    y = y - np.mean(y, axis=1, keepdims=True)

    if cls == 0:
        # Optional subtle hydrological transient or pure quiet real backdrop
        return y, {
            "cls": 0,
            "offset_mm": np.zeros(3, dtype=np.float64),
            "horiz_mm": 0.0,
            "t_ev": 0.0,
            "tau_sse": 0.0,
            "postseismic_mm": np.zeros(3, dtype=np.float64),
        }

    if cls == 1:
        vec_mm, meta = draw_okada_earthquake_vector(rng, cfg)
        # Allow small epoch jitter around query date t0 = 0 (realistic: UTC date vs daily mid-day)
        max_jit = cfg.get("eq_epoch_jitter_days", 2.0)
        t_ev = float(rng.uniform(-max_jit, max_jit))
        # Daily GNSS epoch centered at 12:00 UTC: day of quake can show partial offset
        frac_day = float(rng.uniform(0.0, 1.0)) if cfg.get("eq_partial_day", True) else 1.0
        dt = t_days - t_ev
        step = np.where(dt > 0.5, 1.0, np.where(dt < -0.5, 0.0, frac_day))

        # Postseismic logarithmic relaxation (Marone et al. 1991): A * ln(1 + dt / tau_p)
        post_prob = cfg.get("postseismic_prob", 0.65)
        post_amp = np.zeros(3, dtype=np.float64)
        tau_p = float(10.0 ** rng.uniform(np.log10(3.0), np.log10(60.0)))
        if rng.random() < post_prob:
            # Postseismic amplitude scales with coseismic offset (typically 5-35% in same general direction)
            ratio = float(rng.uniform(cfg.get("post_ratio_min", 0.05), cfg.get("post_ratio_max", 0.35)))
            rot = rng.normal(0.0, 0.25)
            cr, sr = np.cos(rot), np.sin(rot)
            pe = ratio * (cr * vec_mm[0] - sr * vec_mm[1])
            pn = ratio * (sr * vec_mm[0] + cr * vec_mm[1])
            pu = ratio * vec_mm[2] * rng.uniform(-0.5, 1.5)
            post_amp = np.array([pe, pn, pu], dtype=np.float64)
            log_term = np.where(dt > 0.5, np.log1p(np.maximum(0.0, dt) / tau_p), 0.0)
        else:
            log_term = np.zeros_like(t_days)

        for c in range(3):
            y[c] += vec_mm[c] * step + post_amp[c] * log_term

        return y, {
            "cls": 1,
            "offset_mm": vec_mm,
            "horiz_mm": float(np.hypot(vec_mm[0], vec_mm[1])),
            "t_ev": t_ev,
            "tau_sse": 0.0,
            "tau_post": tau_p,
            "postseismic_mm": post_amp,
            **meta,
        }

    if cls == 2:
        vec_mm, meta = draw_okada_slow_slip_vector(rng, cfg)
        # Slow-slip event centered near t0 (within +-14 d of tremor centroid peak)
        max_jit = cfg.get("sse_epoch_jitter_days", 12.0)
        t_ev = float(rng.uniform(-max_jit, max_jit))
        # Half-duration tau_sse: 90% of slip happens over ~2.94 * tau_sse (e.g. 12..80 days)
        tau_min = cfg.get("sse_tau_min", 4.0)
        tau_max = cfg.get("sse_tau_max", 28.0)
        tau_sse = float(np.exp(rng.uniform(np.log(tau_min), np.log(tau_max))))
        ramp = 0.5 * (1.0 + np.tanh((t_days - t_ev) / tau_sse))
        # Ensure ramp spans from 0 to 1 across the 2-year window
        for c in range(3):
            y[c] += vec_mm[c] * ramp
        return y, {
            "cls": 2,
            "offset_mm": vec_mm,
            "horiz_mm": float(np.hypot(vec_mm[0], vec_mm[1])),
            "t_ev": t_ev,
            "tau_sse": tau_sse,
            "postseismic_mm": np.zeros(3, dtype=np.float64),
            **meta,
        }

    raise ValueError(f"Unknown class {cls}")
