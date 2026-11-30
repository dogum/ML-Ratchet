"""Build the Water Temperature Dial page: phase3/page/water-temp-dial.html = template.html + DATA (inline JSON).
Reads only phase3/results/analysis.json, the exam's saved series and CAMELS gauge names (metadata).
usage: python3 build_page.py [--provisional]
"""
import base64
import glob
import json
import os
import sys

import numpy as np

DIAL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # experiments/dial-wtemp
H = os.path.join(DIAL, 'code', 'harness')                       # cloud: /home/claude/wtemp/harness
P3 = os.path.join(DIAL, 'phase3')                              # cloud: /home/claude/wtemp/phase3
RES = os.path.join(DIAL, 'results')                            # cloud: harness/results
WK = os.path.join(DIAL, 'work', 'phase3')                      # analyze.py writes here; shipped copy in results/
PROV = '--provisional' in sys.argv
_an = os.path.join(WK, 'analysis.json')
AN = json.load(open(_an if os.path.exists(_an) else os.path.join(RES, 'analysis.json')))
RID = AN['run_id']
sys.path.insert(0, H)
import config as C  # noqa: E402,F401
import tempdata as td  # noqa: E402

SHORT = {'p0_physics': 'P0', 's1_simonly': 'S1', 's2_domrand': 'S2', 's3_domadapt': 'S3', 'g1_chronos': 'G1',
         'r1_calib_discrepancy': 'R1', 'r2_phys_residual': 'R2', 'r3_phys_penalty': 'R3',
         'r4_pretrain_finetune': 'R4', 'r5_blackbox': 'R5', 'a1_enkf_streamheat': 'A1', 'climatology': 'Clim',
         'logistic': 'Logistic', 'a2s_pooled': 'air2stream (pooled)'}


def rnd(x, d=4):
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, d)
    if isinstance(x, dict):
        return {k: rnd(v, d) for k, v in x.items()}
    if isinstance(x, list):
        return [rnd(v, d) for v in x]
    return x


# ------------------------------------------------------------------ series
def load_series():
    z = {}
    if PROV:
        for f in glob.glob(f'{H}/results/exam_{RID}/rows/*/*_series.npz'):
            tgt = f.split('/')[-2]
            d = np.load(f)
            for k in d.files:
                z[(tgt, k)] = d[k]
    else:
        for f in glob.glob(f'{RES}/exam_{RID}/series/*.npz'):
            tgt = os.path.basename(f)[:-4]
            d = np.load(f)
            for k in d.files:
                z[(tgt, k)] = d[k]
    return z


def enc(a):
    """float series -> base64 int16 little endian of round(10 x), NaN -> -32768."""
    a = np.asarray(a, float)
    v = np.where(np.isfinite(a), np.round(a * 10), -32768).astype('<i2')
    return base64.b64encode(v.tobytes()).decode()


Z = load_series()
main_basins = sorted({k.split('|')[1] for (t, k) in Z if t == '__refs__' and k.startswith('obs|') and k.endswith('|main')})
rng = np.random.default_rng(C.SEED)
pick = [str(x) for x in rng.choice(main_basins, 5, replace=False)]
# a pnw2021 gauge: HUC2 17 main-exam gauges have labelled heat-dome days; seeded choice among them if none picked
attrs = td.wd.attributes('camels')
huc = {b: b.split('_')[1][:2] for b in main_basins}
import pandas as pd  # noqa: E402
_sc = (pd.concat([pd.read_parquet(f) for f in glob.glob(f'{H}/results/exam_{RID}/rows/__refs__/main_ref.parquet')])
       if PROV else pd.read_parquet(f'{RES}/exam_{RID}/scores.parquet'))
_p = _sc[(_sc.period == 'main') & (_sc.row == 'a2s_pooled')].set_index('basin')
pnw = sorted(b for b in main_basins if _p.loc[b, 'pnw2021_n_days'] >= C.MIN_EXT_DAYS)   # main gauges with heat-dome labels
pnw_pick = None
if not any(b in pnw for b in pick) and pnw:
    pnw_pick = str(np.random.default_rng([C.SEED, 17]).choice(pnw))
    pick.append(pnw_pick)
else:
    pnw_pick = next(b for b in pick if b in pnw) if pnw else None
UNG = ['P0', 'S1', 'S2', 'S3', 'R1', 'R2', 'R3', 'R4', 'R5', 'Logistic', 'air2stream (pooled)']
BAND = ['S1', 'R2', 'R4', 'R5', 'P0']
gauges = []
for b in pick:
    obs = Z[('__refs__', f'obs|{b}|main')].astype(float)
    g = {'id': b, 'site': b.split('_')[1], 'name': str(attrs.loc[b, 'gauge_name']) if b in attrs.index else b,
         'lat': float(attrs.loc[b, 'gauge_lat']), 'lon': float(attrs.loc[b, 'gauge_lon']),
         'frac_snow': float(attrs.loc[b, 'frac_snow']), 'area': float(attrs.loc[b, 'area']), 'pnw': b in pnw,
         'start': '2015-10-01', 'n': int(len(obs)), 'obs': enc(obs), 'mean': {}, 'lo': {}, 'hi': {}, 'gauged': {}}
    for tgt, s in SHORT.items():
        if tgt == 'a2s_pooled':
            k = ('__refs__', f'a2s_pooled|{b}|main_ref')
        else:
            k = (tgt, f'{b}|main_ungauged')
        if k in Z and s in UNG:
            a = Z[k].astype(float)
            g['mean'][s] = enc(a[:, 0])
            if s in BAND:
                g['lo'][s] = enc(a[:, 1]); g['hi'][s] = enc(a[:, 2])
    for tgt in ('a1_enkf_streamheat', 'g1_chronos'):
        k = (tgt, f'{b}|main_gauged_L3')
        if k in Z:
            g['gauged'][SHORT[tgt]] = enc(Z[k].astype(float)[:, 0])
    # per-gauge scores (main/ungauged headline + gauged L3) from the exam scores, for the explorer's side table
    gauges.append(g)

import pandas as pd  # noqa: E402
if PROV:
    SC = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{H}/results/exam_{RID}/rows/*/*.parquet')], ignore_index=True)
else:
    SC = pd.read_parquet(f'{RES}/exam_{RID}/scores.parquet')
SC = SC[SC.headline.astype(bool)]
for g in gauges:
    s = SC[(SC.basin == g['id']) & (SC.period == 'main')]
    g['scores'] = {}
    for _, r in s.iterrows():
        nm = SHORT.get(r.row, r.row)
        key = nm if r.protocol == 'ungauged' else f'{nm} L{int(r.lead)}'
        g['scores'][key] = rnd({'rmse': float(r.rmse), 'bias': float(r.bias), 'hot': float(r.hot_rmse),
                                'pnw': float(r.pnw2021_rmse) if 'pnw2021_rmse' in r and pd.notna(r.pnw2021_rmse) else None}, 2)

# ------------------------------------------------------------------ assemble
D = {'run_id': RID, 'provisional': PROV, 'boards': rnd(AN['boards']), 'ext': rnd(AN['extremes']),
     'curves': rnd(AN['curves']), 'hyp': rnd(AN['hypotheses']), 's1val': rnd(AN['s1_label_value']),
     'vs': rnd(AN['vs']), 'fails': rnd(AN['failures']), 'compute': rnd(AN['compute']), 'g1': rnd(AN.get('g1_info', {})),
     'pairs': rnd(AN['pairs']), 'gauges': gauges,
     'names': {g: str(attrs.loc[g, 'gauge_name']) for d in AN['failures'].values() for a in d.values()
               if isinstance(a, dict) and 'worst5' in a for g in [w['basin'] for w in a['worst5']] if g in attrs.index}}
for d in AN['failures'].values():
    for b in d.get('_shared_worst', {}):
        if b in attrs.index:
            D['names'][b] = str(attrs.loc[b, 'gauge_name'])
D['stop_effects'] = rnd(AN['stop_effects'])
D['sanity'] = rnd(AN['sanity_vs_climatology'])
D['text'] = json.load(open(f'{P3}/page/text.json'))
# sentences built from the numbers (gauged track, H2 in the regions)
b = AN['boards']
def g(bn, a):
    return (b.get(bn, {}).get(a) or {}).get('rmse')
def ff(x):
    return '–' if x is None else f'{x:.2f}'
hr = AN['hypotheses']['H2']['by_period'].get('region', {})
wins = [f"{a} on {k} days (R5 worse by {v[k]['rmse_R5_minus_arm']['diff']:.2f} °C)" for a, v in hr.items() if isinstance(v, dict)
        for k in v if v[k]['rmse_R5_minus_arm']['verdict'] == 'loss']
D['h2Region'] = ('In the unseen regions R5 is worse than ' + '; '.join(wins) + '; every other region comparison is a tie.') if wins else ''
D['hypA1'] = (f"A1 scores {ff(g('main/gauged_L1', 'A1'))} / {ff(g('main/gauged_L3', 'A1'))} / {ff(g('main/gauged_L7', 'A1'))} °C at leads 1 / 3 / 7 days, "
              f"against persistence {ff(g('main/gauged_L1', 'Persistence'))} / {ff(g('main/gauged_L3', 'Persistence'))} / {ff(g('main/gauged_L7', 'Persistence'))}: "
              f"the physics plus the observations beats copying the last observation, more so the further ahead.")
gi = AN.get('g1_info', {})
if gi:
    def vv(L, k):
        r = gi[f'L{L}'][k]
        return f"{r['diff']:+.2f} ({r['verdict']})"
    D['hypG1'] = (f"G1 scores {ff(g('main/gauged_L1', 'G1'))} / {ff(g('main/gauged_L3', 'G1'))} / {ff(g('main/gauged_L7', 'G1'))} °C at leads 1 / 3 / 7. "
                  f"Against A1: {vv(1, 'g1_vs_a1')}, {vv(3, 'g1_vs_a1')}, {vv(7, 'g1_vs_a1')} °C; against persistence {vv(3, 'g1_vs_persistence')} at lead 3.")
else:
    D['hypG1'] = 'G1 not scored in this build.'
js = json.dumps(D, separators=(',', ':'), default=float).replace('</', '<\\/')
tpl = open(f'{P3}/page/template.html').read()
out = tpl.replace('/*__DATA__*/null', js)
os.makedirs(WK, exist_ok=True)
fn = os.path.join(WK, f'{"provisional-" if PROV else ""}water-temp-dial-v1.0.html')   # never overwrites the shipped v1.1 page
open(fn, 'w', encoding='utf-8', newline='\n').write(out)
print(fn, f'{len(out) / 1e6:.2f} MB', 'gauges', [(g['id'], g['name'], g['pnw']) for g in gauges])
