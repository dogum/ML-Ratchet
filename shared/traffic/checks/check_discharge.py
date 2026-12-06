"""Check: queue discharge after a long red, against the saturation flow the IDM parameters imply.

Scenario: one 50 km/h lane, 40 cars arrive every 2 s during a 120 s red, then the light turns green for good.
Measured: stop-line crossing times; saturation headway = mean headway of cars 5-30 (HCM convention: the first four
carry the start-up loss).

Reference (independent of trafficsim.h): the same platoon, from the queue the simulator formed at the moment of
release, integrated as the exact IDM ODE with scipy (RK45, rtol 1e-9). It uses the same parameters and no stop line
(the light stays green). Written before the first run:
  TARGET: simulated saturation headway within 2 % of the reference ODE's, and every one of cars 5-30 within 5 %.
Context only (not pass/fail): HCM base saturation flow 1,900 pc/h/ln.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from _common import trafficsim as ts, write
from trafficsim import sites

TOL_MEAN, TOL_EACH = 0.02, 0.05
N, T_RED = 40, 120


def idm_rhs(cls: ts.VehClass, v0: float):
    a, b, T, s0, L = cls.a, cls.b, cls.T, cls.s0, cls.len

    def f(t, y):
        x, v = y[:N], y[N:]
        acc = a * (1 - (np.maximum(v, 0) / v0) ** 4)
        gap = x[:-1] - L - x[1:]
        sstar = s0 + np.maximum(0.0, v[1:] * T + v[1:] * (v[1:] - v[:-1]) / (2 * np.sqrt(a * b)))
        acc[1:] -= a * (sstar / gap) ** 2
        acc = np.where((v <= 0) & (acc < 0), 0.0, acc)
        return np.r_[v, acc]
    return f


def main():
    site = sites.single_lane()
    car = ts.P0_CLASSES[ts.CAR]
    v0 = site.lanes[0]["vmax"]
    sim = ts.Sim(site)
    sim.add_arrivals(ts.arrivals(np.arange(N) * 2.0, 0, car))
    cmd = np.zeros((T_RED, 1), int)
    sim.run(cmd)
    veh = sim.vehicles()
    veh = veh[np.argsort(-veh[:, 4])]
    assert len(veh) == N, len(veh)
    stopline = site.lanes[0]["len"]
    x0, vstart = veh[:, 4], veh[:, 5]
    # the simulator: release (red-amber 1 s, then green) and run on
    cmd = np.ones((200, 1), int)
    _, _, sg = sim.run(cmd, record_sig=True)
    t_green = T_RED + int(np.flatnonzero(sg[:, 0] == ts.GREEN)[0])
    rec = sim.records()
    t_sim = np.sort(rec["t_stopline"])
    # the reference ODE from the same state at the moment of green
    f = idm_rhs(car, v0)
    sol = solve_ivp(f, (0, 200), np.r_[x0, vstart], rtol=1e-9, atol=1e-9, max_step=0.05, dense_output=True)
    tt = np.linspace(0, 200, 400001)
    xs = sol.sol(tt)[:N]
    t_ref = np.array([tt[np.argmax(xs[i] >= stopline)] for i in range(N)]) + t_green
    # the simulator's vehicles move from the step the light shows green; the ODE starts at the same instant
    h_sim, h_ref = np.diff(t_sim), np.diff(t_ref)
    hs, hr = h_sim[4:30].mean(), h_ref[4:30].mean()
    err_mean = hs / hr - 1
    err_each = np.abs(h_sim[4:30] / h_ref[4:30] - 1).max()
    lost_sim = float((h_sim[:4] - hs).sum() + (t_sim[0] - t_green))
    out = {
        "scenario": f"single 50 km/h lane, {N} cars queued during a {T_RED} s red; textbook p0 car (a {car.a}, "
                    f"b {car.b}, T {car.T} s, s0 {car.s0} m, length {car.len} m)",
        "target": f"saturation headway (cars 5-30) within {TOL_MEAN:.0%} of the exact IDM ODE; each within {TOL_EACH:.0%}",
        "sim_saturation_headway_s": round(float(hs), 4),
        "ref_saturation_headway_s": round(float(hr), 4),
        "sim_saturation_flow_veh_h": round(3600 / float(hs), 1),
        "ref_saturation_flow_veh_h": round(3600 / float(hr), 1),
        "error_mean": round(float(err_mean), 5),
        "error_worst_vehicle": round(float(err_each), 5),
        "sim_first_crossing_after_green_s": round(float(t_sim[0] - t_green), 2),
        "ref_first_crossing_after_green_s": round(float(t_ref[0] - t_green), 2),
        "sim_startup_lost_time_s": round(lost_sim, 2),
        "queue_gap_at_release_m": {"min": round(float((x0[:-1] - car.len - x0[1:]).min()), 3),
                                   "max": round(float((x0[:-1] - car.len - x0[1:]).max()), 3)},
        "hcm_base_saturation_flow": 1900,
        "ratio_to_hcm_base": round(3600 / float(hs) / 1900, 3),
        "headways_sim_s": [round(float(h), 3) for h in h_sim[:30]],
        "headways_ref_s": [round(float(h), 3) for h in h_ref[:30]],
        "pass": bool(abs(err_mean) <= TOL_MEAN and err_each <= TOL_EACH),
    }
    print(write("discharge", out))
    for k in ["sim_saturation_flow_veh_h", "ref_saturation_flow_veh_h", "error_mean", "error_worst_vehicle",
              "sim_startup_lost_time_s", "ratio_to_hcm_base", "pass"]:
        print(f"  {k}: {out[k]}")


if __name__ == "__main__":
    main()
