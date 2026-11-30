"""Build QC'd daily water temperature for CAMELS-US gauges from the raw NWIS RDB files (raw/nwis_dv/<site>.rdb).

Output (data/proc/):
  wt/camels_<site>.parquet   daily, index = local-standard-time day (USGS convention), columns:
      tw        QC'd daily mean water temperature, degC (the LABEL; NaN = missing or failed QC)
      tw_min, tw_max   daily min / max (degC, NaN if not published), after the same QC mask
      tw_raw    the daily mean before QC (00003 mean, or (min+max)/2 when only min/max exist)
      src       'mean' (published 00003), 'mid' ((min+max)/2), '' (none)
      alt       True if the value came from a secondary sensor series at the same site (gap fill)
      cd        USGS qualifier of the value (A approved, P provisional, e estimated, ...)
      qc        '' = passed; else reason it failed: prov, range, mmm, diurnal, spike, flat
      ice       True if the QC'd mean is <= 0.5 degC (ice-affected / frozen period; kept as a label, flagged)
  stations.parquet           per site: counts per period, QC failures by reason, coverage by season
  qc_report.json             network-wide QC findings
Series choice: NWIS sites can have several temperature sensors (time series grouped by the instantaneous series
they are computed from). The group with the most daily values is primary; other groups fill whole missing days only
(alt = True). Stat 00011 (a single instantaneous reading) and 00008 (median) are not used.
usage: python3 build_wt.py
"""
import glob, io, json, os, re
import numpy as np, pandas as pd

D = '/home/claude/wtemp/data'
RAW, OUT = f'{D}/raw/nwis_dv', f'{D}/proc/wt'
os.makedirs(OUT, exist_ok=True)
END = '2026-11-26'

RULES = {'range': (-1.0, 40.0), 'neg_clip_to': 0.0, 'mmm_tol': 0.25, 'diurnal_max': 15.0,
         'spike_dev': 5.0, 'spike_nb': 3.0, 'flat_run': 7, 'flat_min_t': 1.0, 'ice_t': 0.5,
         'drop_codes': ['P', 'Eqp', 'Bkw', 'Dis', 'Ice', 'Mnt', 'Ssn', 'Fld', 'Rat', 'Tst', 'Zfl', '***', '--']}


def parse(fn):
    txt = open(fn).read()
    hdr = re.findall(r'^#\s+(\d+)\s+00010\s+(\d{5})\s+(\d+)\s+(.*)$', txt, re.M)
    meta = {ts: {'stat': st, 'iv': iv, 'desc': de.strip()} for ts, st, iv, de in hdr}
    L = [l for l in txt.splitlines(True) if not l.startswith('#')]
    if len(L) < 3:
        return None, meta
    df = pd.read_csv(io.StringIO(''.join([L[0]] + L[2:])), sep='\t', dtype=str)
    df.index = pd.to_datetime(df.datetime)
    return df, meta


def groups(df, meta):
    """{iv: {'00001': (values, codes), ...}} from the RDB columns."""
    g = {}
    for c in df.columns:
        m = re.match(r'^(\d+)_00010_(\d{5})$', c)
        if not m:
            continue
        ts, st = m.groups()
        iv = meta.get(ts, {}).get('iv', ts)
        v = pd.to_numeric(df[c], errors='coerce')
        cd = df.get(c + '_cd', pd.Series('', index=df.index)).fillna('')
        g.setdefault(iv, {})[st] = (v, cd)
    return g


def code_bad(cd):
    parts = set(re.split(r'[:,\s]+', cd)) - {''}
    return bool(parts & set(RULES['drop_codes']))


def build_site(site):
    df, meta = parse(f'{RAW}/{site}.rdb')
    if df is None:
        return None, None
    G = groups(df, meta)
    if not G:
        return None, None
    idx = pd.date_range(df.index.min(), min(df.index.max(), pd.Timestamp(END)))
    cand = []
    for iv, d in G.items():
        mean = d['00003'][0].reindex(idx) if '00003' in d else pd.Series(np.nan, index=idx)
        mcd = d['00003'][1].reindex(idx).fillna('') if '00003' in d else pd.Series('', index=idx)
        mn = d['00002'][0].reindex(idx) if '00002' in d else pd.Series(np.nan, index=idx)
        mx = d['00001'][0].reindex(idx) if '00001' in d else pd.Series(np.nan, index=idx)
        xcd = (d['00001'][1].reindex(idx).fillna('') if '00001' in d else pd.Series('', index=idx))
        mid = (mn + mx) / 2
        raw = mean.where(mean.notna(), mid)
        src = pd.Series(np.where(mean.notna(), 'mean', np.where(mid.notna(), 'mid', '')), index=idx)
        cd = mcd.where(mean.notna(), xcd)
        desc = '; '.join(sorted({meta[t]['desc'] for t in meta if meta[t]['iv'] == iv}))
        cand.append({'iv': iv, 'raw': raw, 'mn': mn, 'mx': mx, 'src': src, 'cd': cd, 'n': int(raw.notna().sum()),
                     'desc': desc})
    cand.sort(key=lambda c: -c['n'])
    p = cand[0]
    raw, mn, mx, src, cd = p['raw'].copy(), p['mn'].copy(), p['mx'].copy(), p['src'].copy(), p['cd'].copy()
    alt = pd.Series(False, index=idx)
    for c in cand[1:]:
        fill = raw.isna() & c['raw'].notna()
        raw[fill], mn[fill], mx[fill], src[fill], cd[fill] = c['raw'][fill], c['mn'][fill], c['mx'][fill], c['src'][fill], c['cd'][fill]
        alt[fill] = True
    # ---- QC
    qc = pd.Series('', index=idx, dtype=object)
    has = raw.notna()
    bad = has & cd.map(code_bad)
    prov = has & cd.str.contains(r'(?:^|[:,])P(?:$|[:,])', regex=True)
    qc[bad & ~prov] = 'code'
    qc[prov] = 'prov'
    lo, hi = RULES['range']
    qc[has & (qc == '') & ((raw < lo) | (raw > hi))] = 'range'
    tw = raw.where(has & (qc == ''))
    tw = tw.where(~(tw < 0), RULES['neg_clip_to'])
    mn2, mx2 = mn.clip(lower=0), mx.clip(lower=0)
    tol = RULES['mmm_tol']
    mmm = tw.notna() & ((mn2.notna() & (mn2 > tw + tol)) | (mx2.notna() & (mx2 < tw - tol)) |
                        (mn2.notna() & mx2.notna() & (mn2 > mx2 + tol)))
    qc[mmm] = 'mmm'
    di = tw.notna() & (mx - mn > RULES['diurnal_max'])
    qc[di & (qc == '')] = 'diurnal'
    tw = raw.where(qc == '').where(lambda s: ~(s < 0), 0.0)
    med = tw.rolling(7, center=True, min_periods=4).median()
    d1, d2 = (tw - tw.shift(1)).abs(), (tw - tw.shift(-1)).abs()
    spike = tw.notna() & ((tw - med).abs() > RULES['spike_dev']) & (d1 > RULES['spike_nb']) & (d2.fillna(99) > RULES['spike_nb'])
    qc[spike & (qc == '')] = 'spike'
    tw = tw.where(qc == '')
    same = tw.diff().eq(0)
    run_id = (~same).cumsum()
    runlen = same.groupby(run_id).transform('sum') + 1
    flat = tw.notna() & (runlen >= RULES['flat_run']) & (tw > RULES['flat_min_t'])
    qc[flat & (qc == '')] = 'flat'
    tw = tw.where(qc == '')
    out = pd.DataFrame({'tw': tw.astype('float32'), 'tw_min': mn2.where(tw.notna()).astype('float32'),
                        'tw_max': mx2.where(tw.notna()).astype('float32'), 'tw_raw': raw.astype('float32'),
                        'src': src, 'alt': alt, 'cd': cd, 'qc': qc.where(has, ''), 'ice': (tw <= RULES['ice_t'])})
    out.index.name = 'date'
    have = out.index[out.tw_raw.notna()]
    if len(have) == 0:
        return None, {'site': site, 'n_series': len(cand), 'primary_desc': p['desc'], 'all_desc': 'no mean/min/max'}
    out = out.loc[have.min():have.max()]
    for c, v in (('src', ''), ('cd', ''), ('qc', ''), ('alt', False), ('ice', False)):
        out[c] = out[c].fillna(v)
    out['alt'] = out.alt.astype(bool); out['ice'] = out.ice.astype(bool)
    info = {'site': site, 'n_series': len(cand), 'primary_desc': p['desc'], 'all_desc': ' | '.join(c['desc'] for c in cand)}
    return out, info


def wy(ix):
    return ix.year + (ix.month >= 10).astype(int)


def main():
    rows = []
    mid_bias = []
    for fn in sorted(glob.glob(f'{RAW}/*.rdb')):
        site = os.path.basename(fn)[:-4]
        out, info = build_site(site)
        if out is None:
            rows.append({'site': site, 'n_raw': 0, **(info or {})}); continue
        out.to_parquet(f'{OUT}/camels_{site}.parquet')
        # mid-range vs published mean where both exist (primary series)
        df, meta = parse(fn); G = groups(df, meta)
        for iv, d in G.items():
            if all(k in d for k in ('00001', '00002', '00003')):
                m = d['00003'][0]; mm = (d['00001'][0] + d['00002'][0]) / 2
                e = (mm - m).dropna()
                if len(e) > 100:
                    mid_bias.append({'site': site, 'n': len(e), 'bias': float(e.mean()), 'mae': float(e.abs().mean())})
        ok = out.tw.notna()
        w = wy(out.index)
        syd = out.tw.groupby(w).count()
        r = {**info, 'n_raw': int(out.tw_raw.notna().sum()), 'n_ok': int(ok.sum()),
             'first': str(out.index[ok].min().date()) if ok.any() else None,
             'last': str(out.index[ok].max().date()) if ok.any() else None,
             'frac_mid': float((out.src[ok] == 'mid').mean()) if ok.any() else np.nan,
             'frac_alt': float(out.alt[ok].mean()) if ok.any() else np.nan,
             'frac_ice': float(out.ice[ok].mean()) if ok.any() else np.nan,
             'frac_est': float(out.cd[ok].str.contains('e').mean()) if ok.any() else np.nan}
        for q in ('prov', 'code', 'range', 'mmm', 'diurnal', 'spike', 'flat'):
            r[f'qc_{q}'] = int((out.qc == q).sum())
        # station-years (water years) with >= 100 valid days, by window
        for name, a, b in (('all', 1900, 2100), ('pre2016', 1900, 2015), ('wy1981_2015', 1981, 2015),
                           ('wy2016_2023', 2016, 2023)):
            s = syd[(syd.index >= a) & (syd.index <= b)]
            r[f'sy_{name}'] = int((s >= 100).sum())
            r[f'syfull_{name}'] = int((s >= 330).sum())
            r[f'days_{name}'] = int(s.sum())
        mon = out.index.month[ok]
        r['frac_days_winter'] = float(np.isin(mon, [12, 1, 2]).mean()) if ok.any() else np.nan
        rows.append(r)
        print(site, r['n_ok'], r['sy_wy1981_2015'], r['sy_wy2016_2023'], flush=True)
    st = pd.DataFrame(rows)
    st['gauge_id'] = 'camels_' + st.site
    st.to_parquet(f'{D}/proc/stations.parquet')
    mb = pd.DataFrame(mid_bias)
    rep = {'rules': RULES, 'n_sites_raw': int(len(st)), 'n_sites_with_values': int((st.n_raw > 0).sum()),
           'days_raw': int(st.n_raw.sum()), 'days_ok': int(st.n_ok.sum()),
           'qc_fail_days': {q: int(st[f'qc_{q}'].sum()) for q in ('prov', 'code', 'range', 'mmm', 'diurnal', 'spike', 'flat')},
           'midrange_vs_mean': {'n_sites': int(len(mb)), 'median_bias_c': float(mb.bias.median()) if len(mb) else None,
                                'median_mae_c': float(mb.mae.median()) if len(mb) else None,
                                'p90_abs_bias_c': float(mb.bias.abs().quantile(0.9)) if len(mb) else None},
           'frac_ice_days_median': float(st.frac_ice.median()), 'frac_mid_days_overall':
               float((st.frac_mid * st.n_ok).sum() / st.n_ok.sum())}
    json.dump(rep, open(f'{D}/proc/qc_report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
