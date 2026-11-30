"""Print / dump every agent-Z candidate rung's dev-gate and frozen-sim-val numbers -> work/rung_table.json"""
import glob, json, os
Z = '/home/claude/wtemp/arms_zero'
rows = {}
for f in sorted(glob.glob(f'{Z}/*/work/r*/work/eval/r*_summary.json')):
    d = f.split('/work/eval/')[0]; arm = d.split('/')[-3]; r = d.split('/')[-1]
    s = json.load(open(f))['dev']['k0|ungauged']
    v = json.load(open(f'{d}/work/eval/val_{r}.json')) if os.path.exists(f'{d}/work/eval/val_{r}.json') else {}
    tr = json.load(open(f'{d}/work/train/k0.json')) if os.path.exists(f'{d}/work/train/k0.json') else {}
    rows[f'{arm}/{r}'] = {'dev_rmse': s['rmse'], 'dev_nse': s['nse'], 'dev_kge': s['kge'], 'dev_bias': s['bias'],
        'dev_crps': s['crps'], 'dev_cov90': s['cov90'], 'dev_hot_rmse': s['hot']['rmse'], 'dev_hot_bias': s['hot']['bias'],
        'dev_heatwave_rmse': s['heatwave']['rmse'], 'dev_pooled': s['rmse_pooled'],
        'val_skill': v.get('skill'), 'val_rmse': v.get('rmse'), 'val_bias': v.get('bias'), 'val_cov90': v.get('cov90'),
        'val_crps': v.get('crps'), 'train_cpu_h': tr.get('train_cpu_h')}
json.dump(rows, open(f'{Z}/work/rung_table.json', 'w'), indent=1)
print(f"{'rung':22s} {'dev':>6s} {'bias':>6s} {'nse':>6s} {'crps':>5s} {'cov90':>5s} {'hot':>5s} {'hw':>5s} | {'skill':>6s} {'vRMSE':>5s} {'vcov':>5s} | cpu_h")
for k, r in rows.items():
    f = lambda x, n=3: '  -  ' if x is None else f'{x:.{n}f}'
    print(f"{k:22s} {f(r['dev_rmse'])} {r['dev_bias']:+.2f} {f(r['dev_nse'])} {f(r['dev_crps'],2)} {f(r['dev_cov90'],2)} "
          f"{f(r['dev_hot_rmse'],2)} {f(r['dev_heatwave_rmse'],2)} | {f(r['val_skill'],4)} {f(r['val_rmse'],2)} {f(r['val_cov90'],2)} | {r['train_cpu_h']}")
