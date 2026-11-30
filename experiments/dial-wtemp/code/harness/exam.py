"""The Water Temperature Dial exam: run ONCE, after every arm is registered and PREREG.md is frozen.

usage: python3 exam.py --check [--arm ID ...]   preflight only (reads no exam data): hashes, registry, prereg, plan
       python3 exam.py --freeze-prereg          record the sha256 of harness/PREREG.md (results/PREREG_FROZEN.json)
       python3 exam.py --run                    THE exam (once): every registered arm, every member, every board
       python3 exam.py --resume                 continue an interrupted run (same run id; finished jobs are kept)
       python3 exam.py --rehearsal [--arm ID]   the same pipeline on the DEV gate (no exam data, no lock)

Rules it enforces:
  - refuses if results/EXAM_DONE.json exists (once only) or a run is in progress (use --resume);
  - refuses if PREREG.md is not frozen, or changed after freezing;
  - refuses if any registered arm's artefact changed, if an arm folder (wtemp/arms_*/<arm>/, arms_*/<g>/<arm>/,
    harness/arms_ref/<arm>/ with predict.py + ratchet.json) is not registered (unless listed in
    registry/excluded.json with a reason), if a named --arm is not registered, or if the reference arms
    climatology and logistic are missing;
  - re-hashes each arm before and after scoring it; exam data is read only through the guard (lock file
    results/EXAM_RUNNING.json + run id), which is closed whenever arm code runs;
  - chooses nothing: every member of every registered arm is scored on every basin with >= 100 labels.
Periods: main (exam basins x WY2016-2023), temporal (real-train basins x WY2016-2023), region (HUC2 03 + 10 basins,
WY1981-2023). Ungauged protocol on all three; gauged protocol (leads 1, 3, 7) on main.
Outputs: results/exam_<id>.json (boards, extremes boards, learning curves, paired bootstrap, compute, hashes),
results/exam_<id>/scores.parquet (basin x row x member x period x protocol x lead, + extremes columns),
results/exam_<id>/series/<row>.npz (headline member daily mean, q05, q95 per basin-period, float16), then
results/EXAM_DONE.json.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import bake  # noqa: E402
import score as S  # noqa: E402
import refs as R  # noqa: E402
import armlib  # noqa: E402
import register as REG  # noqa: E402
import tempdata as td  # noqa: E402

REQUIRED_REFS = ['climatology', 'logistic']
EXCLUDED = os.path.join(C.REGISTRY, 'excluded.json')
PREREG = os.path.join(C.HARNESS, 'PREREG.md')
PREREG_FROZEN = os.path.join(C.RESULTS, 'PREREG_FROZEN.json')
KINDS = ('hot', 'heatwave', 'pnw2021')


class Refused(Exception):
    pass


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ============================================================================ preflight
def discover_arm_dirs():
    out = set()
    for pat in C.ARMS_GLOB:
        for f in glob.glob(os.path.join(pat, 'ratchet.json')):
            d = os.path.dirname(os.path.abspath(f))
            if os.path.exists(os.path.join(d, 'predict.py')) and '/work/' not in d + '/':
                out.add(d)
    return sorted(out)


def prereg_state():
    if not os.path.exists(PREREG_FROZEN):
        return False, 'PREREG.md is not frozen (python3 exam.py --freeze-prereg, after filling it in)'
    fr = json.load(open(PREREG_FROZEN))
    if not os.path.exists(PREREG) or sha(PREREG) != fr['sha256']:
        return False, 'PREREG.md changed after it was frozen'
    return True, f'PREREG.md frozen {fr["at"]} ({fr["sha256"][:12]})'


def preflight(named=None, mode='exam'):
    reasons, notes = [], []
    if mode == 'exam' and os.path.exists(bake.DONE):
        raise Refused(f'the exam already ran ({json.load(open(bake.DONE)).get("run_id")}); it runs once')
    sp = td.splits()                       # raises on a hash mismatch
    notes.append(f'splits.json sha256 OK; exam {len(sp["basins"]["exam"])}, temporal {len(sp["basins"]["temporal"])}, '
                 f'region {len(sp["basins"]["region"])} basins')
    ok, msg = prereg_state()
    if mode == 'exam' and not ok:
        reasons.append(msg)
    notes.append(msg)
    regs = REG.registered()
    if not regs:
        reasons.append('no registered arms')
    excluded = json.load(open(EXCLUDED)) if os.path.exists(EXCLUDED) else {}
    by_dir = {r['arm_dir']: k for k, r in regs.items()}
    for d in discover_arm_dirs():
        if d not in by_dir and d not in excluded:
            reasons.append(f'unregistered arm folder {os.path.relpath(d, C.WTEMP)} (register it, or list it in '
                           f'registry/excluded.json with a reason)')
    for k, r in regs.items():
        if not os.path.isdir(r['arm_dir']):
            reasons.append(f'{k}: arm folder {r["arm_dir"]} is gone')
            continue
        ok, h, changed = REG.verify(r)
        if not ok:
            reasons.append(f'{k}: artefact changed since registration ({r["hash"][:12]} -> {h[:12]}; files {changed})')
    for k in REQUIRED_REFS:
        if k not in regs:
            reasons.append(f'reference arm {k} is not registered')
    arms = regs
    if named:
        arms = {}
        for x in named:
            k = x if x in regs else by_dir.get(os.path.abspath(x))
            if k is None:
                reasons.append(f'--arm {x}: not registered')
            else:
                arms[k] = regs[k]
    if reasons:
        raise Refused('\n'.join(reasons))
    hh = armlib.harness_hash()[0]
    for k, r in arms.items():
        if r.get('harness_hash') != hh:
            notes.append(f'{k}: harness/data hash changed since this arm registered (recorded)')
    est = sum(r['smoke'].get('exam_cpu_estimate_min', 0) for r in arms.values())
    notes.append(f'{len(arms)} arms: {", ".join(arms)}; estimated predict CPU {est:.0f} min (+ references ~5 min)')
    return arms, notes


# ============================================================================ worker
def job_list(protocols, periods):
    J = []
    for per in periods:
        if 'ungauged' in protocols:
            J.append((per, 'ungauged', None))
        if 'gauged' in protocols and per in ('main', 'dev'):
            J += [(per, 'gauged', L) for L in C.LEADS]
    return J


def job_name(per, protocol, lead):
    return f'{per}_{protocol}' + ('' if lead is None else f'_L{lead}')


class Data:
    """Exam or rehearsal data access. In exam mode every read goes through the guard, closed again before arm code."""

    def __init__(self, mode, rid):
        self.mode, self.rid = mode, rid
        self.periods = C.EXAM_PERIODS if mode == 'exam' else ('dev',)

    def _g(self, f, *a, **k):
        if self.mode != 'exam':
            return f(*a, **k)
        bake._unlock(self.rid)
        try:
            return f(*a, **k)
        finally:
            bake._relock()

    def basins(self, per):
        return self._g(bake.exam_basins, per) if self.mode == 'exam' else bake.dev_basins()

    def batch(self, gid, per, protocol, lead):
        if self.mode == 'exam':
            return self._g(bake.exam_batch, gid, per, protocol, lead)
        return bake.dev_batch(gid, protocol, lead)

    def obs(self, gid, per, b):
        return (self._g(bake.exam_obs, gid, per, b) if self.mode == 'exam' else bake._obs(gid, 'dev', b)).values

    def masks(self, gid, per, b):
        return self._g(bake.extremes_masks, gid, per, b)

    def own_train(self, gid):
        """(train batch, own train-year labels) of a real-train basin (temporal board own-basin references)."""
        b = bake.real_train_batch(gid)
        return b, bake.align(td._read_wt(gid).tw, b)


def score_row(obs, m, Q, nc, masks, point=False):
    r = S.score(obs, m, Q, nc, point=point)
    for k, mk in masks.items():
        for kk, v in S.score_subset(obs, m, Q, mk, point=point).items():
            r[f'{k}_{kk}'] = v
    return r


def outdir(mode, rid):
    return os.path.join(C.RESULTS, f'{"exam" if mode == "exam" else "rehearsal"}_{rid}')


def run_worker(target, mode, rid):
    regs = REG.registered()
    if target != '__refs__' and target not in regs:
        raise Refused(f'{target}: not registered')
    od = os.path.join(outdir(mode, rid), 'rows', target)
    os.makedirs(od, exist_ok=True)
    D = Data(mode, rid)
    clim = json.load(open(os.path.join(C.HARNESS, 'arms_ref', 'climatology', 'params.json')))['kall']['table']
    P = R.load_params()
    if target == '__refs__':
        arm = rec = None
        J = [(per, 'ref', None) for per in D.periods] + [(per, 'persistence', L) for per in D.periods
                                                          if per in ('main', 'dev') for L in C.LEADS]
    else:
        rec = regs[target]
        ok, h, ch = REG.verify(rec)
        if not ok:
            raise Refused(f'{target}: artefact changed since registration: {ch}')
        arm = armlib.Arm(rec['arm_dir'])
        J = job_list(rec['protocols'], D.periods)
        kof = {m['id']: (m['k'], m.get('rep', 0)) for m in rec['members']}
    cpu = {}
    for per, protocol, lead in J:
        jn = job_name(per, protocol, lead)
        fin = os.path.join(od, f'{jn}.parquet')
        if os.path.exists(fin):
            continue
        part = os.path.join(od, f'{jn}.partial.pkl')
        rows, series, done = [], {}, set()
        if os.path.exists(part):
            rows, series = pickle.load(open(part, 'rb'))
            done = {r['basin'] for r in rows}
        t0 = time.process_time(); c0 = arm.seconds if arm else 0.0
        basins = D.basins(per)
        for n, gid in enumerate(basins):
            if gid in done:
                continue
            proto_b = 'gauged' if protocol == 'persistence' else ('ungauged' if protocol == 'ref' else protocol)
            try:
                b = D.batch(gid, per, proto_b, lead)
            except ValueError:
                continue                                  # no labels in this period
            obs = D.obs(gid, per, b)
            if int(np.isfinite(obs).sum()) < C.MIN_OBS_DAYS:
                continue
            masks = D.masks(gid, per, b)
            cls = ','.join(b['classes'])
            base = {'basin': gid, 'period': per, 'classes': cls}
            if arm is not None:
                for mem in arm.members:
                    try:                                  # a failing basin is an error row; it never stops the exam
                        out = arm.run([armlib.strip_batch(b)], mem)[0]
                        m, Q, nc = S.check_output(out, b['n_target'])
                        r = score_row(obs, m, Q, nc, masks)
                    except Exception as e:  # noqa: BLE001
                        r = {'error': f'{type(e).__name__}: {e}'[:300]}
                        m = Q = None
                    r.update({**base, 'row': target, 'member': mem, 'k': kof[mem][0], 'rep': kof[mem][1],
                              'headline': mem == rec['headline'], 'protocol': protocol, 'lead': lead or 0})
                    rows.append(r)
                    if mem == rec['headline'] and m is not None:
                        series[f'{gid}|{jn}'] = np.stack([m, Q[:, 0], Q[:, 4]], 1).astype(np.float16)
            elif protocol == 'ref':
                fb = np.asarray(clim)[b['doy'][b['n_warm']:b['n_warm'] + b['n_target']] - 1]
                m, Q = R.predict_row('a2s_pooled', b, P)
                rows.append({**score_row(obs, m, Q, 0, masks), **base, 'row': 'a2s_pooled', 'member': 'kall',
                             'k': P['a2s_pooled']['k'], 'rep': 0, 'headline': True, 'protocol': 'ungauged', 'lead': 0})
                series[f'a2s_pooled|{gid}|{jn}'] = np.stack([m, Q[:, 0], Q[:, 4]], 1).astype(np.float16)
                if per in ('temporal', 'dev'):
                    for kind in C.REFS_OWN:
                        if per == 'temporal':
                            tb, ty = D.own_train(gid)
                            fit = R.fit_own(kind, [(tb, ty)])
                            m, Q = R.predict_row(kind, b, fit)
                        else:                              # rehearsal: 2-fold over water years on the dev window
                            td_ = bake.target_dates(b)
                            wyt = np.asarray(td_.year + (td_.month >= 10))
                            m = np.full(b['n_target'], np.nan); Q = np.full((b['n_target'], 5), np.nan)
                            for par in (0, 1):
                                fit = R.fit_own(kind, [(b, np.where(wyt % 2 == par, obs, np.nan))])
                                m1, Q1 = R.predict_row(kind, b, fit)
                                sel = wyt % 2 != par
                                m[sel], Q[sel] = m1[sel], Q1[sel]
                        rows.append({**score_row(obs, m, Q, 0, masks), **base, 'row': kind, 'member': 'own',
                                     'k': -1, 'rep': 0, 'headline': True, 'protocol': 'ungauged', 'lead': 0})
                        series[f'{kind}|{gid}|{jn}'] = np.stack([m, Q[:, 0], Q[:, 4]], 1).astype(np.float16)
                series[f'obs|{gid}|{per}'] = obs.astype(np.float16)
            else:                                          # persistence at this lead (gauged)
                fb = np.asarray(clim)[b['doy'][b['n_warm']:b['n_warm'] + b['n_target']] - 1]
                m, _ = R.predict_row('persistence', b, P, fallback=fb)
                rows.append({**score_row(obs, m, None, 0, masks, point=True), **base, 'row': 'persistence',
                             'member': 'none', 'k': 0, 'rep': 0, 'headline': True, 'protocol': 'gauged', 'lead': lead})
            if (n + 1) % 10 == 0:
                pickle.dump((rows, series), open(part + '.tmp', 'wb'))
                os.replace(part + '.tmp', part)
                print(f'{target} {jn} {n + 1}/{len(basins)}', flush=True)
        df = pd.DataFrame(rows)
        df.to_parquet(fin + '.tmp.parquet')
        np.savez_compressed(os.path.join(od, f'{jn}_series.npz'), **series)
        os.replace(fin + '.tmp.parquet', fin)
        if os.path.exists(part):
            os.remove(part)
        cpu[jn] = {'predict_cpu_s': round((arm.seconds - c0) if arm else 0.0, 1),
                   'process_cpu_s': round(time.process_time() - t0, 1)}
        print(f'{target} {jn} done: {len(df)} rows', flush=True)
    if arm is not None:
        ok, h, ch = REG.verify(rec)
        json.dump({'hash_after': h, 'unchanged': ok, 'changed_files': ch, 'cpu': cpu},
                  open(os.path.join(od, 'DONE.json'), 'w'), indent=1)
        if not ok:
            raise Refused(f'{target}: artefact changed DURING the exam: {ch}')
    else:
        json.dump({'cpu': cpu}, open(os.path.join(od, 'DONE.json'), 'w'), indent=1)


# ============================================================================ aggregation
def _sub(g, kind):
    cols = [c for c in g.columns if c.startswith(kind + '_')]
    return g[cols].rename(columns=lambda c: c[len(kind) + 1:])


def aggregate(mode, rid, arms):
    od = outdir(mode, rid)
    frames = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(od, 'rows', '*', '*.parquet')))]
    sc = pd.concat(frames, ignore_index=True)
    sc.to_parquet(os.path.join(od, 'scores.parquet'))
    classes = {b: c.split(',') for b, c in sc.groupby('basin').classes.first().items()}
    regs = REG.registered()
    periods = C.EXAM_PERIODS if mode == 'exam' else ('dev',)
    rng = np.random.default_rng(C.SEED)
    ok_pr, pr_msg = prereg_state()
    out = {'run_id': rid, 'mode': mode, 'finished': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'harness_hash': armlib.harness_hash()[0], 'splits_sha256': td._sha(td.SPLITS), 'prereg': pr_msg,
           'arms': {}, 'boards': {}, 'extremes': {}, 'curves': {},
           'notes': ['medians over basins (rmse, mae, bias, nse, kge, crps, cov50/90, width90); rmse_pooled over all '
                     'labelled basin-days; paired bootstrap over basins of the difference in medians (10,000 '
                     'resamples, default_rng(20261127)); win/loss only when the 95 % interval excludes 0',
                     'crps = 5-quantile approximation (2 x mean pinball loss), degC',
                     'persistence is a point forecast: coverage n/a, crps = MAE',
                     'boards use each arm\'s headline member; curves use every member (mean and sd over repeats)',
                     'extremes: hot = top 5 % observed days per basin-period (selected on the observation: every '
                     'model is biased low there); heatwave = forcing-defined heat-wave days + 3; pnw2021 = heat dome']}
    for k in arms:
        d = json.load(open(os.path.join(od, 'rows', k, 'DONE.json')))
        out['arms'][k] = {'hash': regs[k]['hash'], 'unchanged_after': d['unchanged'], 'protocols': regs[k]['protocols'],
                          'headline': regs[k]['headline'], 'members': regs[k]['members'], **regs[k]['meta'],
                          'exam_cpu': d['cpu']}
    ok = sc['error'].isna() if 'error' in sc else pd.Series(True, index=sc.index)
    for per in periods:
        boards = {'ungauged': (None, [k for k in arms if 'ungauged' in regs[k]['protocols']] + ['a2s_pooled'] +
                               (C.REFS_OWN if per in ('temporal', 'dev') else []))}
        if per in ('main', 'dev'):
            for L in C.LEADS:
                boards[f'gauged_L{L}'] = (L, [k for k in arms if 'gauged' in regs[k]['protocols']] + ['persistence'])
        for bname, (L, rows) in boards.items():
            tab, per_row = {}, {}
            for row in rows:
                proto = 'ungauged' if L is None else 'gauged'
                g = sc[(sc.row == row) & (sc.period == per) & (sc.protocol == proto) & (sc.lead == (L or 0))
                       & sc.headline.astype(bool)]
                nerr = int((~ok[g.index]).sum())
                g = g[ok[g.index]].set_index('basin')
                per_row[row] = g
                s = S.summarize(g)
                s['n_errors'] = nerr
                s['by_class'] = S.by_class(g, classes) if len(g) else {}
                s['kind'] = 'arm' if row in arms else 'reference'
                tab[row] = s
                for kind in KINDS:
                    sub = _sub(g, kind)
                    if len(sub.columns) and sub['n_days'].fillna(0).sum() > 0:
                        sub = sub[sub['n_days'] >= C.MIN_EXT_DAYS]
                        out['extremes'].setdefault(f'{per}/{bname}/{kind}', {})[row] = \
                            S.summarize(sub, cols=('rmse', 'mae', 'bias', 'crps', 'cov90'))
            anchors = ['logistic', 'climatology', 'a2s_pooled'] + (['a2s_own'] if per == 'temporal' else []) \
                if L is None else ['persistence']
            vs = {}
            for row in rows:
                if row not in arms:
                    continue
                vs[row] = {}
                for anc in anchors:
                    if anc == row or anc not in per_row or not len(per_row[anc]):
                        continue
                    vs[row][anc] = S.compare(per_row[row], per_row[anc], rng=rng, classes=classes)
                    for kind in KINDS:
                        a_, b_ = _sub(per_row[row], kind), _sub(per_row[anc], kind)
                        if 'rmse' in a_ and 'rmse' in b_:
                            r = S.paired_bootstrap(a_['rmse'].reindex(a_.index.intersection(b_.index)).values,
                                                   b_['rmse'].reindex(a_.index.intersection(b_.index)).values, rng=rng)
                            r['verdict'] = S.verdict(r, 'lower')
                            vs[row][anc][f'{kind}_rmse'] = r
            out['boards'][f'{per}/{bname}'] = {'rows': tab, 'paired': vs}
        # learning curves (every member; ungauged)
        for k in arms:
            g = sc[(sc.row == k) & (sc.period == per) & (sc.protocol == 'ungauged') & ok]
            if g.member.nunique() < 2:
                continue
            cur = {}
            for kk, gk in g.groupby('k'):
                med = gk.groupby('member').rmse.median()
                hot = gk.groupby('member').hot_rmse.median() if 'hot_rmse' in gk else pd.Series(dtype=float)
                cur[str(int(kk))] = {'n_repeats': int(len(med)), 'rmse_median_mean': float(med.mean()),
                                     'rmse_median_sd': float(med.std(ddof=0)),
                                     'hot_rmse_median_mean': float(hot.mean()) if len(hot) else None,
                                     'hot_rmse_median_sd': float(hot.std(ddof=0)) if len(hot) else None,
                                     'per_member': {m: float(v) for m, v in med.items()}}
            out['curves'][f'{per}/{k}'] = cur
    # series (headline daily predictions) -> one npz per row
    sd = os.path.join(od, 'series'); os.makedirs(sd, exist_ok=True)
    for tdir in sorted(glob.glob(os.path.join(od, 'rows', '*'))):
        tgt = os.path.basename(tdir)
        allz = {}
        for f in glob.glob(os.path.join(tdir, '*_series.npz')):
            z = np.load(f)
            allz.update({k: z[k] for k in z.files})
        if allz:
            np.savez_compressed(os.path.join(sd, f'{tgt}.npz'), **allz)
    out['series'] = {'dir': os.path.relpath(sd, C.HARNESS), 'key': '<basin>|<period>_<protocol>[_L<lead>] -> '
                     '(days, 3) float16 mean, q05, q95 (arms: headline member); __refs__.npz: <row>|<basin>|<job> and '
                     'obs|<basin>|<period>'}
    fn = os.path.join(C.RESULTS, f'{"exam" if mode == "exam" else "rehearsal"}_{rid}.json')
    json.dump(out, open(fn, 'w'), indent=1, default=float)
    return fn, out


# ============================================================================ driver
def drive(mode, named=None, resume=False):
    if mode == 'exam':
        if resume:
            if not os.path.exists(bake.LOCK):
                raise Refused('nothing to resume (no results/EXAM_RUNNING.json)')
            lk = json.load(open(bake.LOCK))
            rid = lk['run_id']
            arms, notes = preflight(None, mode)
            if sorted(arms) != sorted(lk['arms']):
                raise Refused(f'registered arms changed since the run started: {sorted(lk["arms"])} vs {sorted(arms)}')
        else:
            if os.path.exists(bake.LOCK):
                raise Refused('an exam run is in progress (results/EXAM_RUNNING.json); use --resume')
            arms, notes = preflight(named, mode)
            if named:
                raise Refused('the exam scores ALL registered arms; --arm is only for --check / --rehearsal')
            rid = time.strftime('%Y%m%dT%H%M%S')
            json.dump({'run_id': rid, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'),
                       'arms': {k: r['hash'] for k, r in arms.items()}, 'harness_hash': armlib.harness_hash()[0]},
                      open(bake.LOCK, 'w'), indent=1)
    else:
        arms, notes = preflight(named, mode)
        rid = time.strftime('%Y%m%dT%H%M%S') if not resume else sorted(
            glob.glob(os.path.join(C.RESULTS, 'rehearsal_*/')))[-1].rstrip('/').split('rehearsal_')[1]
    for n in notes:
        print(n, flush=True)
    os.makedirs(outdir(mode, rid), exist_ok=True)
    env = dict(os.environ)
    env.pop(td._GUARD_ENV, None)
    for target in ['__refs__'] + sorted(arms):
        if os.path.exists(os.path.join(outdir(mode, rid), 'rows', target, 'DONE.json')):
            continue
        print(f'== {target}', flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), '--worker', target, '--mode', mode,
                              '--run-id', rid], env=env)
        if rc != 0:
            raise Refused(f'worker {target} failed (exit {rc})' + ('; fix and use --resume' if mode == 'exam' else ''))
        print(f'== {target} finished in {time.time() - t0:.0f} s', flush=True)
    fn, out = aggregate(mode, rid, arms)
    if mode == 'exam':
        json.dump({'run_id': rid, 'finished': out['finished'], 'result': os.path.relpath(fn, C.HARNESS),
                   'arms': {k: v['hash'] for k, v in out['arms'].items()}}, open(bake.DONE, 'w'), indent=1)
        os.remove(bake.LOCK)
    print('wrote', fn)
    for b, v in out['boards'].items():
        print(b, {k: round(r['rmse'], 2) if r.get('rmse') is not None else None for k, r in v['rows'].items()})


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--run', action='store_true')
    g.add_argument('--resume', action='store_true')
    g.add_argument('--rehearsal', action='store_true')
    g.add_argument('--freeze-prereg', action='store_true')
    g.add_argument('--worker', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--arm', action='append', default=None)
    ap.add_argument('--mode', default='exam', help=argparse.SUPPRESS)
    ap.add_argument('--run-id', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--rehearsal-resume', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    try:
        if a.worker:
            bake._relock()
            run_worker(a.worker, a.mode, a.run_id)
        elif a.freeze_prereg:
            if os.path.exists(bake.DONE) or os.path.exists(bake.LOCK):
                raise Refused('the exam has started or finished; PREREG.md can no longer be frozen')
            if os.path.exists(PREREG_FROZEN):
                raise Refused(f'PREREG.md is already frozen ({json.load(open(PREREG_FROZEN))["sha256"][:12]}); '
                              'delete results/PREREG_FROZEN.json only if the coordinator re-opens pre-registration '
                              'before the exam')
            txt = open(PREREG).read()
            if 'TO BE FILLED' in txt:
                raise Refused('PREREG.md still has "TO BE FILLED" placeholders')
            json.dump({'sha256': sha(PREREG), 'at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                       'registered_arms': sorted(REG.registered())}, open(PREREG_FROZEN, 'w'), indent=1)
            print('PREREG.md frozen', sha(PREREG)[:12])
        elif a.check:
            arms, notes = preflight(a.arm, 'exam')
            for n in notes:
                print(n)
            print('CHECK PASSED: the exam can run (python3 exam.py --run). Nothing was read from the exam.')
        elif a.run:
            drive('exam', a.arm)
        elif a.resume:
            drive('exam', None, resume=True)
        elif a.rehearsal:
            drive('rehearsal', a.arm, resume=a.rehearsal_resume)
    except Refused as e:
        print('REFUSED:\n' + str(e), flush=True)
        sys.exit(3)


if __name__ == '__main__':
    main()
