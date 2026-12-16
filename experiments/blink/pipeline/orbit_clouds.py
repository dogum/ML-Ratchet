"""Clouds of possible positions for catalogued small bodies, from JPL orbit covariances, as seen from Roman.

Imported by known_orbits.py. Needs numpy only (no network here).

An SBDB record (https://ssd-api.jpl.nasa.gov/doc/sbdb.html, cov=mat) gives heliocentric ecliptic J2000 elements and
a 6x6 covariance in (e, q, tp, node, peri, i) at the covariance epoch. Samples are drawn from that Gaussian,
propagated as two-body orbits around the Sun to the requested time, and seen from Roman's heliocentric position.
Two-body ignores the planets. For the main belt over a few years that moves the cloud as a whole by up to a few
arcminutes. known_orbits.py therefore anchors each cloud on JPL Horizons' full-force nominal position and keeps
only the spread from here. For bodies beyond Neptune the planets change positions over 6 years by much less than
their spread. Light time is applied once (the body is placed where it was when the light left it).
"""
import math

import numpy as np

AU, GM_AU_D = 1.495978707e8, 2.9591220828559115e-4               # km; Sun's GM in au^3/day^2
EPS = math.radians(23.4392911)
EC2EQ = np.array([[1, 0, 0], [0, math.cos(EPS), -math.sin(EPS)], [0, math.sin(EPS), math.cos(EPS)]])
C_AU_D = 173.1446326846693                                         # speed of light, au/day


def elements_from_sbdb(rec):
    """(covariance epoch JD, nominal e,q,tp,node,peri,i, covariance) from an sbdb.api reply with cov=mat.
    The reply carries the covariance without its own elements. When its epoch differs from the nominal orbit's,
    the nominal elements stand in: two-body elements do not change with epoch, and the osculating differences
    are far smaller than any spread that matters here."""
    cov = rec["orbit"]["covariance"]; t, x = nominal_from_sbdb(rec)
    return float(cov["epoch"]), x, np.array(cov["data"], float)


def nominal_from_sbdb(rec):
    o = rec["orbit"]; el = {e["name"]: float(e["value"]) for e in o["elements"] if e["value"] is not None}
    return float(o["epoch"]), np.array([el["e"], el["q"], el["tp"], el["om"], el["w"], el["i"]])


def state(X, t):
    """heliocentric equatorial position (au) at JD t for element rows X = (e, q, tp, node, peri, i), elliptic only"""
    e, q, tp, om, w, inc = (X[:, k] for k in range(6))
    a = q / (1 - e); n = np.sqrt(GM_AU_D / a ** 3); M = n * (t - tp)
    M = (M + np.pi) % (2 * np.pi) - np.pi
    E = np.where(e < 0.8, M, np.sign(M) * np.pi * 0.9); lo, hi = np.full_like(M, -np.pi), np.full_like(M, np.pi)
    for _ in range(80):
        f = E - e * np.sin(E) - M; lo = np.where(f < 0, E, lo); hi = np.where(f > 0, E, hi)
        En = E - f / (1 - e * np.cos(E)); E = np.where((En > lo) & (En < hi), En, 0.5 * (lo + hi))
    xp = a * (np.cos(E) - e); yp = a * np.sqrt(1 - e * e) * np.sin(E)
    om, w, inc = np.radians(om), np.radians(w), np.radians(inc)
    co, so, cw, sw, ci, si = np.cos(om), np.sin(om), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
    x = (co * cw - so * sw * ci) * xp + (-co * sw - so * cw * ci) * yp
    y = (so * cw + co * sw * ci) * xp + (-so * sw + co * cw * ci) * yp
    z = (sw * si) * xp + (cw * si) * yp
    return np.stack([x, y, z], -1) @ EC2EQ.T


def sample(x, C, n, rng, rounds=20):
    """n Gaussian draws of the elements, keeping 0 <= e < 0.99 and q > 0 (the others are dropped, not redrawn).
    Returns (kept samples, n). Drawing stops after n; a wide covariance can lose most draws to e >= 0.99."""
    L = np.linalg.cholesky(C + np.eye(6) * 1e-30 * np.abs(np.diag(C)).max())
    S = x + rng.standard_normal((n, 6)) @ L.T
    return S[(S[:, 0] >= 0) & (S[:, 0] < 0.99) & (S[:, 1] > 0)], n


def apparent(X, t, obs, obs_v=None, dt_h=0.5):
    """RA, Dec (deg), distance from Roman (au) and sky rate (arcsec/h east, north) at JD t; obs in au, obs_v au/day"""
    P = state(X, t); D = np.linalg.norm(P - obs, axis=-1)
    P = state(X, t - D / C_AU_D); d = P - obs; D = np.linalg.norm(d, axis=-1)
    ra, de = np.arctan2(d[:, 1], d[:, 0]), np.arcsin(d[:, 2] / D)
    h = dt_h / 24; ov = np.zeros(3) if obs_v is None else obs_v
    d2 = state(X, t + h - D / C_AU_D) - (obs + ov * h); ra2, de2 = np.arctan2(d2[:, 1], d2[:, 0]), np.arcsin(d2[:, 2] / np.linalg.norm(d2, axis=-1))
    dra = (ra2 - ra + np.pi) % (2 * np.pi) - np.pi
    rate = np.stack([dra * np.cos(de), de2 - de], -1) * 206264.806 / dt_h
    return np.degrees(ra) % 360, np.degrees(de), D, rate
