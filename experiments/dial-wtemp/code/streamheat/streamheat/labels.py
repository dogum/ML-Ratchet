"""Labels of a StreamHeat run: true parameters, thermal regime statistics and hidden-state summaries."""
import numpy as np
import pandas as pd


def _harmonic(x, idx):
    """Annual harmonic fit: mean, amplitude, day of the peak."""
    d = 2 * np.pi * idx.dayofyear.values / 365.25
    A = np.column_stack([np.ones(len(d)), np.cos(d), np.sin(d)])
    ok = np.isfinite(x)
    c, *_ = np.linalg.lstsq(A[ok], x[ok], rcond=None)
    amp = float(np.hypot(c[1], c[2]))
    peak = float((np.degrees(np.arctan2(c[2], c[1])) % 360) / 360 * 365.25)
    return float(c[0]), amp, peak


def compute_labels(out):
    ts = out['ts']
    tw, ta = ts['Tw'].values, ts['T_air'].values
    idx = ts.index
    lab = {'params_thermal': dict(out['params']['thermal']), 'params_kernel': dict(out['params']['kernel']),
           'params_hydro_model': dict(out['params']['hydro']['model'])}
    m, amp, pk = _harmonic(tw, idx)
    ma, ampa, pka = _harmonic(ta, idx)
    lab.update({'tw_mean': float(np.mean(tw)), 'tw_amp': amp, 'tw_peak_doy': pk, 'ta_mean': ma, 'ta_amp': ampa,
                'amp_ratio': amp / max(ampa, 1e-9), 'phase_lag_days': float((pk - pka + 182.6) % 365.25 - 182.6)})
    summer = idx.month.isin([6, 7, 8])
    lab['tw_jja_mean'] = float(np.mean(tw[summer])) if summer.any() else None
    s7 = pd.Series(tw, idx).rolling(7).mean()
    lab['tw_max7d_mean_annual'] = float(s7.groupby(idx.year).max().mean())
    lab['tw_max'] = float(np.max(tw))
    warm = ta > 0
    if warm.sum() > 30:
        b = np.polyfit(ta[warm], tw[warm], 1)
        lab['thermal_sensitivity'] = float(b[0])     # d Tw / d Ta on days above 0 C
        lab['thermal_intercept'] = float(b[1])
    lab['frac_days_ice'] = float(np.mean(ts['ice_m'].values > 0))
    lab['frac_days_le_0p1C'] = float(np.mean(tw <= 0.1))
    q = ts['Q_m3s'].values
    lab['frac_gw_flowweighted'] = float(np.sum(ts['frac_gw'].values * q) / np.sum(q))
    lab['frac_melt_flowweighted'] = float(np.sum(ts['frac_melt'].values * q) / np.sum(q))
    lab['beta_median'] = float(np.median(ts['beta']))
    lab['tau_median_d'] = float(np.median(ts['tau_d']))
    lab['depth_median_m'] = float(np.median(ts['depth_m']))
    lab['width_median_m'] = float(np.median(ts['width_m']))
    lab['width_depth_ratio_median'] = float(np.median(ts['width_m'] / ts['depth_m']))
    lab['te_mean'] = float(ts['T_e'].mean())
    lab['tgw_mean'] = float(ts['T_gw'].mean())
    lab['q_mean_m3s'] = float(q.mean())
    lab['mean_fluxes_Wm2'] = {k: float(ts[k].mean()) for k in ('H_sw', 'H_lw_in', 'H_lw_out', 'H_evap', 'H_conv',
                                                               'H_bed', 'H_net')}
    return lab
