"""Build the shared StreamHeat banks (resumable, one thread). Phase 2a of the Water Temperature Dial.

usage: python3 build_banks.py std|wide|val     simulate chunks (skips finished chunks; safe to re-run after a restart)
       python3 build_banks.py assemble NAME     chunks -> X.npy, Y.npy, side.npz, meta.parquet (then deletes chunks)
       python3 build_banks.py manifest          (re)write MANIFEST.json with hashes of every assembled bank
See banks.py for the format. Seeds: chunk c of a bank uses np.random.default_rng([banks.SEED, code, c]); 'std' and
'wide' share code 1 (same seeds; wide=2.0 stretches the thermal prior), 'val' uses code 9.
"""
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/home/claude/wtemp/harness')
sys.path.insert(0, '/home/claude/wtemp/streamheat')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import banks as BK  # noqa: E402
import config as C  # noqa: E402     (harness: one thread, tempdata on the path)
import bake  # noqa: E402
import streamheat as sh  # noqa: E402
from streamheat import generator as G  # noqa: E402
from streamheat.rules import free_forcing  # noqa: E402
from streamheat.simulate import simulate, default_params  # noqa: E402
from streamheat._ws import ws  # noqa: E402


def real_forcing(spec, rng, years):
    """streamheat.generator.basin_forcing(spec, rng, years, 'real') step by step (identical draws), plus the PET
    column restored for the learner's input: WaterSim's climate perturbation drops PET (the simulator recomputes its
    own), so the batch gets PET_orig x Hargreaves ratio (T_mean + d + 17.8) / (T_mean + 17.8) for a shift of d degC."""
    df, meta, info = free_forcing(rng, years=years, basin_id=spec.get('donor_id'))
    df_batch = df
    if rng.random() < 0.5:
        orig = df
        df, pert = ws.forcing.perturb(df, rng)
        info['perturb'] = pert
        df_batch = df.copy()
        d = pert['t_shift']
        tm = orig['T_mean'].values
        ratio = np.clip((tm + d + 17.8) / np.maximum(tm + 17.8, 1.0), 0.5, 2.0)
        df_batch['PET'] = orig['PET'].values * np.where(tm + 17.8 > 1.0, ratio, 1.0)
    return df, df_batch, meta, info


def one_sim(rng, prior, wide, sid, name):
    sp = G.generate_basins(1, rng, prior=prior, wide=wide)[0]
    sp['id'] = sid
    df, df_batch, meta, info = real_forcing(sp, rng, BK.YEARS)
    h = sp['hydro']
    # report from the FIRST forcing day (heat warm-up: the first year run once, cyclic) so that every batch row,
    # warm-up rows included, has the physics channels; the batch's targets are the 4 years after info['sim_start']
    out = simulate(sp, (df, meta), df.index[0], None, rng=rng, obs_noise=True, **h)
    ts = out['ts']
    out0 = simulate(sp, (df, meta), df.index[0], None, params=default_params(h['model']), hydro=out['hydro'],
                    labels=False, **h)
    start = pd.Timestamp(info['sim_start'])
    end = start + pd.Timedelta(days=BK.N_TARGET - 1)
    if ts.index[-1] < end + pd.Timedelta(days=1) or ts.index[0] > start - pd.Timedelta(days=BK.N_WARM):
        raise ValueError(f'unexpected sim window {ts.index[0].date()}..{ts.index[-1].date()}')
    hq = out['hydro']['ts']['Q_m3s']                     # covers the heat warm-up year too
    area = float(sp['area_km2'])
    qdf = pd.DataFrame({'Q_mm': hq.values * 86.4 / area, 'Q_cms': hq.values}, index=hq.index)
    b = bake.make_batch(df_batch[C.DYN], qdf, sp, start, end, uid=f'sim:{name}:{sid}', source='sim', period='sim')
    if b['forcing'].shape[0] != BK.T or b['n_target'] != BK.N_TARGET:
        raise ValueError('batch shape')
    X = np.concatenate([b['forcing'], b['q_mm'][:, None]], 1)
    X[-1, 11] = np.nan
    days = pd.DatetimeIndex(b['dates'])
    t1 = ts.reindex(days)
    Y = np.stack([t1['Tw'].values, t1['Tw_obs'].values, out0['ts']['Tw'].reindex(days).values, t1['T_e'].values,
                  t1['T_in'].values, np.log10(np.maximum(t1['beta'].values, 1e-6))], 1).astype(np.float32)
    if not np.isfinite(Y).all():
        raise ValueError('physics channels do not cover every batch row')
    lab = {k: v for k, v in out['labels'].items() if not isinstance(v, (dict, list, tuple))}
    lab.update({'th_' + k: v for k, v in out['params']['thermal'].items()})
    lab.update({'id': sid, 'prior': prior, 'wide': wide, 'forcing_basin': info.get('basin_id'),
                'forcing_start': info.get('start'), 'target_start': str(start.date()),
                'p_scale': (info.get('perturb') or {}).get('p_scale', 1.0),
                't_shift': (info.get('perturb') or {}).get('t_shift', 0.0), 'model': h['model'], 'snow': h['snow'],
                'area_km2': area, 'lat': sp['lat'], 'elev_mean_m': sp['elev_mean_m'],
                'forest_frac': sp.get('forest_frac'), 'ledger_ok': bool(out['ledger']['ok']),
                'p0_rmse': float(np.sqrt(np.nanmean((out0['ts']['Tw'].values - ts['Tw'].values) ** 2)))})
    date0 = (pd.Timestamp(b['dates'][0]) - pd.Timestamp('1970-01-01')).days
    return X, Y, b, lab, date0


def build(name):
    cfg = BK.BANKS[name]
    d = BK.bank_dir(name)
    cd = os.path.join(d, 'chunks')
    os.makedirs(cd, exist_ok=True)
    nch = (cfg['n'] + cfg['chunk'] - 1) // cfg['chunk']
    for c in range(nch):
        f = os.path.join(cd, f'c{c:03d}.npz')
        if os.path.exists(f):
            continue
        t0 = time.time()
        rng = np.random.default_rng([BK.SEED, cfg['code'], c])
        n = min(cfg['chunk'], cfg['n'] - c * cfg['chunk'])
        Xs, Ys, st, at, d0, la, lo, cl, labs = [], [], [], [], [], [], [], [], []
        i, fails = 0, []
        while len(Xs) < n:
            prior = 'default' if i % 2 == 0 else 'camels'
            i += 1
            sid = f'{name}{c:03d}_{len(Xs):03d}'
            try:
                X, Y, b, lab, date0 = one_sim(rng, prior, cfg['wide'], sid, name)
            except (ValueError, FloatingPointError) as e:
                fails.append(f'{sid}: {type(e).__name__} {str(e)[:80]}')
                continue
            Xs.append(X.astype(cfg['dtype'])); Ys.append(Y.astype(cfg['dtype']))
            st.append(b['static']); at.append(b['attrs']); d0.append(date0); la.append(b['lat']); lo.append(b['lon'])
            cl.append('|'.join(b['classes'])); labs.append(lab)
        tmp = f + '.tmp.npz'
        np.savez(tmp, X=np.stack(Xs), Y=np.stack(Ys), static=np.stack(st), attrs=np.stack(at),
                 date0=np.array(d0, np.int64), lat=np.array(la), lon=np.array(lo), classes=np.array(cl))
        pd.DataFrame(labs).to_parquet(f.replace('.npz', '.parquet'))
        json.dump({'fails': fails, 'draws': i, 'wall_s': round(time.time() - t0, 1)},
                  open(f.replace('.npz', '.json'), 'w'))
        os.replace(tmp, f)
        print(f'{name} chunk {c + 1}/{nch}: {n} sims, {len(fails)} failed draws, {time.time() - t0:.0f}s', flush=True)
    print(f'{name}: all {nch} chunks done', flush=True)


def assemble(name):
    cfg = BK.BANKS[name]
    d = BK.bank_dir(name)
    cd = os.path.join(d, 'chunks')
    fs = sorted(glob.glob(os.path.join(cd, 'c*.npz')))
    nch = (cfg['n'] + cfg['chunk'] - 1) // cfg['chunk']
    if len(fs) != nch:
        raise RuntimeError(f'{name}: {len(fs)} of {nch} chunks')
    from numpy.lib.format import open_memmap
    X = open_memmap(os.path.join(d, 'X.npy.tmp'), 'w+', cfg['dtype'], (cfg['n'], BK.T, len(BK.XCH)))
    Y = open_memmap(os.path.join(d, 'Y.npy.tmp'), 'w+', cfg['dtype'], (cfg['n'], BK.T, len(BK.YCH)))
    side = {k: [] for k in ('static', 'attrs', 'date0', 'lat', 'lon', 'classes')}
    metas, info, a = [], [], 0
    for f in fs:
        z = np.load(f)
        n = len(z['X'])
        X[a:a + n] = z['X']; Y[a:a + n] = z['Y']
        for k in side:
            side[k].append(z[k])
        metas.append(pd.read_parquet(f.replace('.npz', '.parquet')))
        info.append(json.load(open(f.replace('.npz', '.json'))))
        a += n
    X.flush(); Y.flush(); del X, Y
    os.replace(os.path.join(d, 'X.npy.tmp'), os.path.join(d, 'X.npy'))
    os.replace(os.path.join(d, 'Y.npy.tmp'), os.path.join(d, 'Y.npy'))
    np.savez(os.path.join(d, 'side.npz'), **{k: np.concatenate(v) for k, v in side.items()})
    pd.concat(metas, ignore_index=True).to_parquet(os.path.join(d, 'meta.parquet'))
    json.dump({'chunks': info, 'n': a, 'failed_draws': sum(len(i['fails']) for i in info),
               'build_wall_s': round(sum(i['wall_s'] for i in info), 1)},
              open(os.path.join(d, 'build_info.json'), 'w'), indent=1)
    shutil.rmtree(cd)
    print(f'{name}: assembled {a} sims', flush=True)


def manifest():
    import hashlib
    import tempdata as td
    man = {'what': 'Water Temperature Dial, arms_common: shared StreamHeat banks + FROZEN simulated validation set',
           'built': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seed': BK.SEED, 'years': BK.YEARS,
           'rows': {'T': BK.T, 'n_warm': BK.N_WARM, 'n_target': BK.N_TARGET}, 'X_channels': BK.XCH,
           'Y_channels': BK.YCH, 'banks': {},
           'provenance': {'streamheat_version': sh.__version__, 'splits_sha256': td._sha(td.SPLITS),
                          'free_forcing_basins': len(bake.free_forcing_basins()),
                          'free_forcing_until': td.splits()['free_forcing']['until']},
           'code_sha256': {f: BK.sha256_file(os.path.join(HERE, f)) for f in ('banks.py', 'build_banks.py')}}
    for f in ('bake.py', 'features.py', 'config.py'):
        man['provenance']['harness_' + f] = BK.sha256_file(os.path.join(C.HARNESS, f))
    gen = os.path.join('/home/claude/wtemp/streamheat/streamheat')
    man['provenance']['streamheat_code_sha256'] = hashlib.sha256(''.join(
        BK.sha256_file(os.path.join(gen, f)) for f in sorted(os.listdir(gen)) if f.endswith('.py')).encode()).hexdigest()
    for name, cfg in BK.BANKS.items():
        d = BK.bank_dir(name)
        if not os.path.exists(os.path.join(d, 'X.npy')):
            continue
        files = ['X.npy', 'Y.npy', 'side.npz', 'meta.parquet']
        bi = json.load(open(os.path.join(d, 'build_info.json')))
        meta = pd.read_parquet(os.path.join(d, 'meta.parquet'))
        man['banks'][name] = {
            **{k: v for k, v in cfg.items()}, 'n_sims': bi['n'], 'failed_draws': bi['failed_draws'],
            'build_wall_s': bi['build_wall_s'],
            'bytes': {f: os.path.getsize(os.path.join(d, f)) for f in files},
            'sha256': {f: BK.sha256_file(os.path.join(d, f)) for f in files},
            'summary': {'prior_counts': meta['prior'].value_counts().to_dict(),
                        'model_counts': meta['model'].value_counts().to_dict(),
                        'forcing_basins': int(meta['forcing_basin'].nunique()),
                        'perturbed_share': float((meta['t_shift'] != 0).mean()),
                        'ledger_ok_share': float(meta['ledger_ok'].mean()),
                        'tw_mean_median': float(meta['tw_mean'].median()) if 'tw_mean' in meta else None,
                        'tw_max_p99': float(meta['tw_max'].quantile(0.99)) if 'tw_max' in meta else None,
                        'p0_rmse_median': float(meta['p0_rmse'].median())}}
        if name == 'val':
            man['banks'][name]['frozen'] = True
    man['total_bytes'] = int(sum(sum(b['bytes'].values()) for b in man['banks'].values()))
    man['total_bytes_on_disk'] = man['total_bytes'] - (man['banks']['wide']['bytes']['X.npy'] if os.path.samefile(
        os.path.join(BK.bank_dir('std'), 'X.npy'), os.path.join(BK.bank_dir('wide'), 'X.npy')) else 0)
    man['notes'] = ['std and wide share seeds: their X.npy (inputs) are byte-identical and hard-linked; only Y differs',
                    'bank files are read-only (chmod a-w); verify with banks.verify(name)']
    man['frozen_files'] = {f: BK.sha256_file(os.path.join(HERE, f)) for f in
                           ('learner.py', 'norm.json', 'banks.py', 'evaluate_dev.py', 'templates/predict_learner.py',
                            'pretrained/s1_r0_seed0.pt', 'pretrained/s1_r0_seed0.npz') if os.path.exists(os.path.join(HERE, f))}
    json.dump(man, open(os.path.join(HERE, 'MANIFEST.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: (v['n_sims'], v['sha256']['X.npy'][:12]) for k, v in man['banks'].items()}))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd in BK.BANKS:
        build(cmd)
    elif cmd == 'assemble':
        assemble(sys.argv[2])
    elif cmd == 'manifest':
        manifest()
    else:
        raise SystemExit(__doc__)
