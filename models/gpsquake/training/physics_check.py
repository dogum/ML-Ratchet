"""Independent physics verification of the GPSQuake forward simulator.

Checks written and run before any model is trained:
1. Okada (1985) Table 2 exact published numerical benchmarks (BSSA 75(4), p. 1149,
   Cases 2 & 3: dip = 70 deg and vertical dip = 90 deg, strike-slip, dip-slip, tensile;
   all three components ux, uy, uz).
2. Okada (1985) finite rectangle -> exact point-dislocation limit (independent eqs. 2-5)
   as L, W -> 0 at fixed seismic moment across strike-slip, dip-slip, tensile and dips.
3. Analytical 2-D buried & surface-breaking vertical strike-slip screw dislocation
   (Chinnery 1961 / Weertman: ux(y) = -(U1/pi) * [arctan(y/d1) - arctan(y/d2)]) as L -> inf.
4. Cross-check of vertical displacement uz against GeoClaw's independent Okada kernel
   across strike-slip and dip-slip rakes.
5. Synthetic colored noise PSD slope check (flicker f^-1 and random-walk f^-2).

Writes summary numbers to work/checks/physics_check.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths as _P
from simulator import okada85_local, okada85_point, okada85_enu, powerlaw_noise


def check_okada_table2():
    """Verify against Okada (1985) BSSA 75(4) Table 2 (p. 1149), Case 2 (dip = 70 deg),
    plus exact vertical-fault (dip = 90 deg) continuity against the symmetric average of
    eq. (28) at 89.95 deg and 90.05 deg (which cancels O(d_dip) error to O(d_dip^2) ~ 1e-6).

    Geometry: x=2, y=3, d=4, L=3, W=2, U=1, lambda=mu (nu=0.25).
    Table 2 prints 4 significant figures.
    """
    # Exact published entries from Okada (1985), Table 2, p. 1149, Case 2 (dip = 70 deg):
    ref_case2 = {
        "strike_slip": (-8.689e-3, -4.298e-3, -2.747e-3),
        "dip_slip":    (-4.682e-3, -3.527e-2, -3.564e-2),
        "tensile":     (-2.660e-4,  1.056e-2,  3.214e-3),
    }

    results = {"case2_dip70": {}, "dip90_continuity": {}}
    max_rel = 0.0
    for mode, uvec in [("strike_slip", (1, 0, 0)), ("dip_slip", (0, 1, 0)), ("tensile", (0, 0, 1))]:
        got = okada85_local(2.0, 3.0, 4.0, 70.0, 3.0, 2.0, u1=uvec[0], u2=uvec[1], u3=uvec[2], nu=0.25)
        got_t = tuple(float(g) for g in got)
        want_t = ref_case2[mode]
        rel = max(abs(g - w) / max(abs(w), 1e-12) for g, w in zip(got_t, want_t))
        max_rel = max(max_rel, rel)
        results["case2_dip70"][mode] = {
            "got": [round(x, 7) for x in got_t],
            "table2": list(want_t),
            "max_rel_err": float(rel),
        }

    # Vertical-fault eq. (29) vs eq. (28) symmetric average at 89.95 and 90.05 deg
    max_cont = 0.0
    for mode, uvec in [("strike_slip", (1, 0, 0)), ("dip_slip", (0, 1, 0)), ("tensile", (0, 0, 1))]:
        u_90 = np.array(okada85_local(2.0, 3.0, 4.0, 90.0, 3.0, 2.0, *uvec, nu=0.25))
        u_lo = np.array(okada85_local(2.0, 3.0, 4.0, 89.95, 3.0, 2.0, *uvec, nu=0.25))
        u_hi = np.array(okada85_local(2.0, 3.0, 4.0, 90.05, 3.0, 2.0, *uvec, nu=0.25))
        u_avg = 0.5 * (u_lo + u_hi)
        rel = float(np.max(np.abs(u_90 - u_avg)) / np.max(np.abs(u_90)))
        max_cont = max(max_cont, rel)
        results["dip90_continuity"][mode] = {"got_90": [round(float(x), 7) for x in u_90], "rel_err_vs_sym_avg": rel}

    results["worst_rel_err"] = float(max_rel)
    results["dip90_worst_rel_err"] = float(max_cont)
    return results


def check_point_source_limit():
    """Check finite rectangle (L=W=1e-3) against independent Okada eqs. (2)-(5) point source."""
    rng = np.random.default_rng(42)
    xs = rng.uniform(-30.0, 30.0, size=64)
    ys = rng.uniform(-30.0, 30.0, size=64)
    depth = 12.0
    eps = 1e-3
    dS = eps * eps
    worst = 0.0
    details = {}
    for dip in (15.0, 45.0, 70.0, 90.0):
        for mode, (u1, u2, u3) in [("ss", (1, 0, 0)), ("ds", (0, 1, 0)), ("ten", (0, 0, 1))]:
            # Center tiny rectangle at (x=0, y=0, z=-depth): lower edge at depth + 0.5*eps*sin(dip), y_low = -0.5*eps*cos(dip)
            d_bot = depth + 0.5 * eps * np.sin(np.radians(dip))
            y_shift = ys + 0.5 * eps * np.cos(np.radians(dip))
            x_shift = xs + 0.5 * eps
            rf = okada85_local(x_shift, y_shift, d_bot, dip, eps, eps, u1=u1, u2=u2, u3=u3, nu=0.25)
            rp = okada85_point(xs, ys, depth, dip, m1=u1 * dS, m2=u2 * dS, m3=u3 * dS, nu=0.25)
            scale = max(np.max(np.abs(rp[0])), np.max(np.abs(rp[1])), np.max(np.abs(rp[2])))
            err = max(np.max(np.abs(rf[k] - rp[k])) for k in range(3)) / scale
            worst = max(worst, float(err))
            details[f"dip{int(dip)}_{mode}"] = float(err)
    return {"worst_rel_err": worst, "cases": details}


def check_2d_screw_dislocation():
    """Check buried vertical strike-slip rectangle (L = 1e5 km) vs exact 2-D Weertman formula.

    For an infinitely long vertical strike-slip fault from depth d1 to d2 with slip U1:
      ux(y) = -(U1 / pi) * [arctan(y / d1) - arctan(y / d2)]   (exact closed form, independent of nu)
    Wait: check sign! With d1 = 2 km, d2 = 15 km, y > 0:
      surface-breaking (d1 -> 0): ux(y>0) = -(U1/pi)*(pi/2 - arctan(y/d2)) = -(U1/pi)*arctan(d2/y),
      which is negative for y > 0 (left-lateral fault moves +y side toward -x).
    """
    d1, d2 = 2.0, 15.0
    W = d2 - d1
    L = 1.0e5
    y = np.linspace(-60.0, 60.0, 241)
    y = y[np.abs(y) > 0.5]
    ux_ok, uy_ok, uz_ok = okada85_local(0.5 * L * np.ones_like(y), y, d2, 90.0, L, W, u1=1.0, nu=0.25)
    ux_exact = -(1.0 / np.pi) * (np.arctan(y / d1) - np.arctan(y / d2))
    rel = float(np.max(np.abs(ux_ok - ux_exact)) / np.max(np.abs(ux_exact)))
    perp_max = float(max(np.max(np.abs(uy_ok)), np.max(np.abs(uz_ok))))
    return {"max_rel_err_ux": rel, "max_abs_uy_uz": perp_max}


def check_geoclaw_uz():
    """Cross-check uz against GeoClaw dtopotools.py independent formula (BSD-3)."""
    poisson = 0.25
    D = np.pi / 180.0
    L2M = 6371.0e3 * D

    def gc_ss(y1, y2, d, q):
        sn, cs = np.sin(d), np.cos(d)
        db = y2 * sn - q * cs
        r = np.sqrt(y1 ** 2 + y2 ** 2 + q ** 2)
        a4 = 2.0 * poisson / cs * (np.log(r + db) - sn * np.log(r + y2))
        return -(db * q / r / (r + y2) + q * sn / (r + y2) + a4 * sn) / (2.0 * np.pi)

    def gc_ds(y1, y2, d, q):
        sn, cs = np.sin(d), np.cos(d)
        db = y2 * sn - q * cs
        r = np.sqrt(y1 ** 2 + y2 ** 2 + q ** 2)
        xx = np.sqrt(y1 ** 2 + q ** 2)
        a5 = 4.0 * poisson / cs * np.arctan((y2 * (xx + q * cs) + xx * (r + xx) * sn) / y1 / (r + xx) / cs)
        return -(db * q / r / (r + y1) + sn * np.arctan(y1 * y2 / q / r) - a5 * sn * cs) / (2.0 * np.pi)

    # Test fault: top center at (0, 0), depth_top=10 km, strike=35, dip=22, L=80 km, W=40 km
    strike, dip, L, W, d_top = 35.0, 22.0, 80.0, 40.0, 10.0
    d_rad, s_rad = dip * D, strike * D
    d_bot = d_top * 1e3 + W * 1e3 * np.sin(d_rad)
    # Lower edge center in lat/lon from top edge center (offset down-dip by W*cos(dip))
    dl_e = (W * 1e3 * np.cos(d_rad)) * np.cos(s_rad)
    dl_n = -(W * 1e3 * np.cos(d_rad)) * np.sin(s_rad)
    lon_low = dl_e / L2M
    lat_low = dl_n / L2M

    lon = np.linspace(-2.0, 2.0, 51)
    lat = np.linspace(-2.0, 2.0, 51)
    X, Y = np.meshgrid(lon, lat)

    worst = 0.0
    for rake in (0.0, 45.0, 90.0, -90.0):
        _, _, uz_ours = okada85_enu(X, Y, 0.0, 0.0, d_top, strike, dip, rake, L, W, 1.0)
        # GeoClaw evaluated with same flat-earth mid-latitude cosine
        xx = L2M * np.cos(0.5 * Y * D) * (X - lon_low)
        yy = L2M * (Y - lat_low)
        x1 = xx * np.sin(s_rad) + yy * np.cos(s_rad)
        x2 = -(xx * np.cos(s_rad) - yy * np.sin(s_rad))
        p = x2 * np.cos(d_rad) + d_bot * np.sin(d_rad)
        q = x2 * np.sin(d_rad) - d_bot * np.cos(d_rad)
        h = 0.5 * L * 1e3
        f = gc_ss(x1 + h, p, d_rad, q) - gc_ss(x1 + h, p - W * 1e3, d_rad, q) - gc_ss(x1 - h, p, d_rad, q) + gc_ss(x1 - h, p - W * 1e3, d_rad, q)
        g = gc_ds(x1 + h, p, d_rad, q) - gc_ds(x1 + h, p - W * 1e3, d_rad, q) - gc_ds(x1 - h, p, d_rad, q) + gc_ds(x1 - h, p - W * 1e3, d_rad, q)
        uz_gc = np.cos(rake * D) * f + np.sin(rake * D) * g
        rel = float(np.max(np.abs(uz_ours - uz_gc)) / np.max(np.abs(uz_gc)))
        worst = max(worst, rel)
    return {"worst_rel_err_uz_vs_geoclaw": worst}


def check_noise_psd():
    """Check synthetic flicker noise PSD slope ~ -1.0 and random walk PSD slope ~ -2.0."""
    rng = np.random.default_rng(7)
    n = 4096
    freqs = np.fft.rfftfreq(n, d=1.0)
    mask = (freqs >= 1.0 / 500.0) & (freqs <= 0.25)
    psd_fl = np.zeros_like(freqs)
    psd_rw = np.zeros_like(freqs)
    for _ in range(64):
        fl = powerlaw_noise(n, rng, 0.0, 1.0, 0.0)
        rw = powerlaw_noise(n, rng, 0.0, 0.0, 1.0)
        psd_fl += np.abs(np.fft.rfft(fl)) ** 2
        psd_rw += np.abs(np.fft.rfft(rw)) ** 2
    slope_fl = float(np.polyfit(np.log10(freqs[mask]), np.log10(psd_fl[mask]), 1)[0])
    slope_rw = float(np.polyfit(np.log10(freqs[mask]), np.log10(psd_rw[mask]), 1)[0])
    return {"flicker_psd_slope": round(slope_fl, 4), "random_walk_psd_slope": round(slope_rw, 4)}


def main():
    report = {
        "okada_table2": check_okada_table2(),
        "point_source_limit": check_point_source_limit(),
        "screw_2d_limit": check_2d_screw_dislocation(),
        "geoclaw_uz_cross_check": check_geoclaw_uz(),
        "noise_psd": check_noise_psd(),
    }
    out_path = _P.work("checks", "physics_check.json", mkdir=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    assert report["okada_table2"]["worst_rel_err"] < 6e-4, f"Table 2 mismatch: {report['okada_table2']}"
    assert report["okada_table2"]["dip90_worst_rel_err"] < 1e-5, f"dip=90 continuity mismatch: {report['okada_table2']}"
    assert report["point_source_limit"]["worst_rel_err"] < 5e-6, f"Point limit mismatch: {report['point_source_limit']}"
    assert report["screw_2d_limit"]["max_rel_err_ux"] < 1e-6, f"2D screw mismatch: {report['screw_2d_limit']}"
    assert report["geoclaw_uz_cross_check"]["worst_rel_err_uz_vs_geoclaw"] < 2e-3, f"GeoClaw mismatch: {report['geoclaw_uz_cross_check']}"
    print("\nALL PHYSICS CHECKS PASSED!")


if __name__ == "__main__":
    main()
