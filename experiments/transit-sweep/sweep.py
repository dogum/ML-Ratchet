"""Blind transit sweep: find periodic dips in TESS 2-minute light curves with a box search, then let TransitNet vet them.

    python sweep.py jobs --sector 70 [--limit 500]       list a sector's SPOC light curves for the downloader
    python sweep.py search --run s70 [--device cuda]     search and vet every star in the light-curve store
    python sweep.py search --run s70_inv --invert        control: the same stars with the flux turned upside down
    python sweep.py search --run s70_inj --inject        control: one simulated planet added to each star
    python sweep.py rank --run s70 [--control s70_inv]   apply the rule fixed below; write candidates.csv and summary.json

The released TransitNet (models/transitnet) is used as it is. Nothing here trains, tunes or chooses anything, and no
result of a sweep may be used to choose a model rung. Light curves are read from TransitNet's own store
($ML_RATCHET_WORK/transitnet/data/lc, else models/transitnet/work/data/lc), which models/transitnet/training/fetch.py
fills. Everything a sweep writes goes to $ML_RATCHET_WORK/transit-sweep/<run>/, else work/<run>/ beside this file.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, 'models', 'transitnet'))
import bls                      # noqa: E402
import pipeline as PL           # noqa: E402  (TransitNet's reading pipeline)
import transitnet as tn         # noqa: E402
import transitsim as ts         # noqa: E402

WORK = os.path.abspath(os.path.join(os.environ['ML_RATCHET_WORK'], 'transit-sweep')
                       if os.environ.get('ML_RATCHET_WORK') else os.path.join(HERE, 'work'))
TN_DATA = PL.D                  # TransitNet's work/data/: lc/, toi.csv, pscomppars.csv

# ---------------------------------------------------------------- the rule, fixed on 7 Dec 2026 before any sweep
# A star is searched one sector at a time. Its strongest box goes to TransitNet if the box search scores it VET_SNR or
# more. A vetted signal is a CANDIDATE if all three hold. None of these numbers was tuned on any light curve.
VET_SNR = 7.0                   # box-search SNR needed to be vetted at all
RULE = dict(snr_min=9.0,        # TransitNet's own box SNR after it refines the ephemeris (its exam used >= 7)
            ntr_min=3,          # transits observed, all sectors of the star together
            p_planet_min=0.5)   # TransitNet's planet probability
PMIN, WINDOW = 0.5, 1.5         # shortest period searched (days); running-median window of the pre-search flattening


def flatten(t, f, window=WINDOW):
    """Remove slow variability with TransitNet's own running median, with no transit mask (none is known yet), and drop
    upward outliers (flares, cosmic rays). A dip longer than about a third of the window is partly flattened away."""
    fd = PL.detrend(t, f, np.zeros(len(t), bool), window=window)
    mad = bls.robust_sigma(fd)
    keep = fd - np.median(fd) < 6 * mad
    return t[keep], fd[keep]


def find(secs, device=None):
    """Strongest periodic dip over the star's sectors, each searched alone: bls.peak dict plus the sector, or None."""
    best = None
    for s in secs:
        t, f = flatten(s['t'], s['f'])
        span = float(np.ptp(t)) if len(t) else 0.0
        if len(t) < 2000 or span < 4 * PMIN:
            continue
        per = bls.period_grid(span, pmin=PMIN)
        pk = bls.peak(bls.search(t, f, per, device=device), per)
        pk.update(sector=s.get('sector'), n_periods=len(per))
        if best is None or pk['snr'] > best['snr']:
            best = pk
    return best


def vet(net, secs, pk):
    """TransitNet's reading of the found signal, from the raw sectors (it detrends again, masking the transits)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = net.read([dict(t=s['t'], f=s['f'], c1=s['c1'], c2=s['c2']) for s in secs], pk['period'], pk['t0'],
                     24 * pk['dur'], star=secs[0]['hdr'], period_err=pk['period'] ** 2 * 0.005 / 27)
    keep = ('p_planet', 'p_eb', 'p_blend', 'p_nothing', 'k', 'k_lo', 'k_hi', 'b', 'aR', 'T14_h', 'Rp_earth', 'snr',
            'period', 'epoch', 'depth_ppm', 'n_transits')
    return {k: float(r[k]) for k in keep if k in r}


def passes(row, rule=RULE):
    v = row.get('vet')
    return bool(v and v['snr'] >= rule['snr_min'] and v['n_transits'] >= rule['ntr_min']
                and v['p_planet'] >= rule['p_planet_min'] and row['found']['sde'] >= rule.get('sde_min', -np.inf))


def dev_stars():
    """{tic: {kind, P, name}} for TransitNet's 40 dev readings (20 planets, 20 follow-up false positives). The split is
    TransitNet's own (models/transitnet/training/split.py): its split.json if present, else the same seeded draw redone
    here from real_meta.json. Their stars are left out of TransitNet's exam, so a rule set on them touches no exam star."""
    M = json.load(open(TN_DATA + 'real_meta.json'))
    if os.path.exists(TN_DATA + 'split.json'):
        dev = json.load(open(TN_DATA + 'split.json'))['dev']
    else:                                                    # split.py, line for line
        rng = np.random.default_rng(2026)
        pl = [i for i, m in enumerate(M) if m['kind'] == 'planet' and m['info']['snr'] >= 10
              and np.isfinite([m['k'], m['b'], m['aR']]).all()]
        fp = [i for i, m in enumerate(M) if m['kind'] == 'FP' and m['info']['snr'] >= 10]
        dev = sorted(rng.choice(pl, 20, replace=False).tolist() + rng.choice(fp, 20, replace=False).tolist())
    return {str(M[i]['tic']): dict(kind=M[i]['kind'], P=float(M[i]['P']), name=M[i]['name']) for i in dev}


def inject(secs, rng):
    """Add one simulated planet (TransitNet's own transit physics) to every sector; returns its true parameters."""
    st = PL.star_scalars(secs[0]['hdr'])
    rho = st['rho'] if st['have'] and np.isfinite(st['rho']) and st['rho'] > 0 else 1.41          # g/cm^3; else solar
    P = float(np.exp(rng.uniform(np.log(1.0), np.log(12.0))))
    k = float(np.exp(rng.uniform(np.log(0.02), np.log(0.12))))
    b = float(rng.uniform(0, 0.8))
    aR = float((6.674e-8 * rho * (P * 86400) ** 2 / (3 * np.pi)) ** (1 / 3))
    T0 = float(secs[0]['t'].min() + rng.uniform(0, P))
    for s in secs:
        s['f'] = s['f'] * ts.planet_flux(s['t'], T0, P, k, aR, np.arccos(min(b / aR, 1.0)), 0.35, 0.25)
    return dict(P=P, k=k, b=b, aR=aR, T0=T0)


def same_period(p, q, tol=0.01):
    """True if p is q, half of q or twice q, within tol (a box search often lands on a harmonic)."""
    return any(abs(p / (q * h) - 1) < tol for h in (0.5, 1.0, 2.0))


def store_tics(sector=None):
    out = {}
    for n in sorted(os.listdir(PL.LC)) if os.path.isdir(PL.LC) else []:
        m = re.match(r'(\d+)_s(\d{3})\.npz$', n)
        if m and (sector is None or int(m.group(2)) == sector):
            out.setdefault(m.group(1), []).append(int(m.group(2)))
    return out


# ---------------------------------------------------------------- commands
def cmd_jobs(a):
    """[(tic, sector, uri)] for models/transitnet/training/fetch.py, from MAST's bulk download script for the sector."""
    url = f'https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{a.sector}_lc.sh'
    os.makedirs(WORK, exist_ok=True)
    fn = f'{WORK}/tesscurl_sector_{a.sector}_lc.sh'
    if not os.path.exists(fn):
        r = subprocess.run(['curl', '-sS', '-f', '-L', '-m', '600', '-o', fn + '.part', url], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f'could not fetch {url}: {r.stderr.strip()}')
        os.replace(fn + '.part', fn)
    jobs = [(str(int(m.group(3))), int(m.group(2)), m.group(1)) for m in
            re.finditer(r'uri=(mast:TESS/product/tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits)', open(fn).read())]
    if a.limit:
        jobs = [jobs[i] for i in sorted(np.random.default_rng(0).permutation(len(jobs))[:a.limit])]
    out = f'{WORK}/jobs_s{a.sector}.json'
    json.dump(jobs, open(out, 'w'))
    print(f'{len(jobs)} light curves -> {out}\nnext: python {REPO}/models/transitnet/training/fetch.py {out} 16')


def cmd_search(a):
    assert not (a.invert and a.inject), 'one control at a time'
    d = f'{WORK}/{a.run}'
    os.makedirs(d, exist_ok=True)
    fn = f'{d}/rows.jsonl'
    done = {json.loads(l)['tic'] for l in open(fn)} if os.path.exists(fn) else set()
    tics = store_tics(a.sector)
    dev = dev_stars() if a.split == 'dev' else None
    if dev is not None:
        tics = {k: v for k, v in tics.items() if k in dev}
    todo = [k for k in tics if k not in done][:a.limit or None]
    json.dump(dict(run=a.run, sector=a.sector, invert=a.invert, inject=a.inject, device=a.device or 'numpy',
                   split=a.split, rule=RULE, vet_snr=VET_SNR, pmin=PMIN, window=WINDOW, started=time.strftime('%Y-%m-%d %H:%M:%S')),
              open(f'{d}/run.json', 'w'), indent=1)
    net = tn.TransitNet()
    t0 = time.time()
    print(f'{len(tics)} stars in the store, {len(done)} done, {len(todo)} to do', flush=True)
    with open(fn, 'a') as out:
        for n, k in enumerate(todo):
            row = dict(tic=k) if dev is None else dict(tic=k, dev=dev[k])
            try:
                secs = PL.load(k, sectors=None if a.sector is None else {a.sector})
                if not secs:
                    row['skip'] = 'no usable sector'
                else:
                    row['sectors'] = [s['sector'] for s in secs]
                    if a.invert:
                        for s in secs:
                            s['f'] = 2.0 - s['f']
                    if a.inject:
                        row['truth'] = inject(secs, np.random.default_rng(int(k) % 2 ** 32))
                    pk = find(secs, a.device)
                    row['found'] = pk
                    if pk and pk['snr'] >= VET_SNR:
                        row['vet'] = vet(net, secs, pk)
            except Exception as e:                       # one bad file must not stop a 20,000-star run
                row['error'] = f'{type(e).__name__}: {e}'
            out.write(json.dumps(row) + '\n')
            out.flush()
            if (n + 1) % 100 == 0:
                print(f'{n + 1}/{len(todo)}  {(time.time() - t0) / (n + 1):.2f} s per star', flush=True)
    print('done', len(todo), '%.0fs' % (time.time() - t0))


# The rule for setting a cut on the box search's detection efficiency (SDE), written on 10 Dec 2026 before the dev runs:
# on a 0.5 grid, sde_min is the smallest value at which no inverted dev star passes the rule. It is adopted only if it
# keeps all but at most MAX_LOST of the dev planets the old rule recovered at their catalogue period.
SDE_GRID = np.arange(0.0, 30.01, 0.5)
MAX_LOST = 2


def dev_score(rows, rule):
    """Counts on a dev run under a rule: planets recovered at the catalogue period, false positives passed, injections
    recovered, inverted stars passed (each only where that kind of row is present)."""
    out = dict(stars=len(rows), searched=sum(bool(r.get('found')) for r in rows))
    pl = [r for r in rows if r.get('dev', {}).get('kind') == 'planet' and 'truth' not in r]
    if pl and not any(r.get('inverted') for r in rows):
        out['planets'] = len(pl)
        out['planets_recovered'] = sum(bool(r.get('found')) and passes(r, rule) and same_period(r['vet']['period'], r['dev']['P']) for r in pl)
        fp = [r for r in rows if r.get('dev', {}).get('kind') == 'FP' and 'truth' not in r]
        out['fps'], out['fps_passed'] = len(fp), sum(bool(r.get('found')) and passes(r, rule) for r in fp)
    inj = [r for r in rows if 'truth' in r]
    if inj:
        out['injected'] = len(inj)
        out['injected_recovered'] = sum(bool(r.get('found')) and passes(r, rule) and same_period(r['vet']['period'], r['truth']['P']) for r in inj)
    return out


def cmd_calib(a):
    """Set sde_min on the three dev runs (plain, inverted, injected) by the rule above; write calibration.json."""
    plain, inv, inj = load_rows(a.run), load_rows(a.control), load_rows(a.inject_run)
    for r in inv:
        r['inverted'] = True
    passed_inv = lambda rule: sum(bool(r.get('found')) and passes(r, rule) for r in inv)
    sde_min = next((float(v) for v in SDE_GRID if passed_inv(dict(RULE, sde_min=float(v))) == 0), None)
    new = dict(RULE, sde_min=sde_min) if sde_min is not None else None
    old_s = dict(plain=dev_score(plain, RULE), inverted_passed=passed_inv(RULE), injected=dev_score(inj, RULE))
    new_s = dict(plain=dev_score(plain, new), inverted_passed=passed_inv(new), injected=dev_score(inj, new)) if new else None
    lost = old_s['plain']['planets_recovered'] - new_s['plain']['planets_recovered'] if new else None
    adopted = bool(new) and lost <= MAX_LOST
    sde = lambda rows, kind: sorted(round(r['found']['sde'], 2) for r in rows if r.get('found') and passes(r)
                                    and (kind is None or r.get('dev', {}).get('kind') == kind))
    C = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), runs=[a.run, a.control, a.inject_run], rule_old=RULE,
             sde_grid=[float(SDE_GRID[0]), float(SDE_GRID[-1]), 0.5], max_lost=MAX_LOST, sde_min=sde_min,
             planets_lost=lost, adopted=adopted, old=old_s, new=new_s,
             sde_of_passing=dict(planets=sde(plain, 'planet'), fps=sde(plain, 'FP'), inverted=sde(inv, None),
                                 injected=sde(inj, None)))
    json.dump(C, open(f'{WORK}/{a.run}/calibration.json', 'w'), indent=1)
    print(json.dumps(C, indent=1))


def load_rows(run):
    return [json.loads(l) for l in open(f'{WORK}/{run}/rows.jsonl')]


def known_signals():
    """{tic: [(period, label)]} from the TOI list and the confirmed-planet table, if TransitNet's copies are there."""
    out = {}
    tic = lambda s: str(s).replace('TIC', '').strip().split('.')[0]
    num = lambda x: float(x) if x not in ('', None) else np.nan
    for fn, kt, kp, lab in (('toi.csv', 'TIC ID', 'Period (days)', lambda r: f"TOI-{r['TOI']} {r['TFOPWG Disposition']}"),
                            ('pscomppars.csv', 'tic_id', 'pl_orbper', lambda r: r['pl_name'])):
        if os.path.exists(TN_DATA + fn):
            for r in csv.DictReader(open(TN_DATA + fn, encoding='utf-8', errors='ignore')):
                p = num(r[kp])
                if tic(r[kt]) and np.isfinite(p) and p > 0:
                    out.setdefault(tic(r[kt]), []).append((p, lab(r)))
    return out


def cmd_rank(a):
    rows = load_rows(a.run)
    known = known_signals()
    searched = [r for r in rows if r.get('found')]
    cand = [r for r in searched if passes(r)]
    S = dict(run=a.run, rule=RULE, stars=len(rows), searched=len(searched), errors=sum('error' in r for r in rows),
             vetted=sum('vet' in r for r in rows), candidates=len(cand),
             catalogues=bool(known) or 'toi.csv and pscomppars.csv not found: every candidate is listed as not catalogued')
    for r in cand:
        hits = [lab for p, lab in known.get(r['tic'], []) if same_period(r['vet']['period'], p)]
        r['known'] = '; '.join(hits) if hits else ('other signal on a catalogued star' if r['tic'] in known else '')
    S['candidates_matching_a_catalogued_signal'] = sum(bool(r['known']) and not r['known'].startswith('other') for r in cand)
    S['candidates_not_catalogued'] = sum(not r['known'] for r in cand)
    # recall: of the catalogued signals that the search could have found (period 0.5-13.5 d on a searched star)
    if known:
        tot = hit = 0
        for r in searched:
            for p, lab in known.get(r['tic'], []):
                if PMIN <= p <= 13.5:
                    tot += 1
                    hit += bool(r.get('vet')) and same_period(r['vet']['period'], p) and passes(r)
        S['catalogued_signals_in_range'], S['of_which_recovered_as_candidates'] = tot, hit
    inj = [r for r in searched if 'truth' in r]
    if inj:
        rec = [r for r in inj if r.get('vet') and same_period(r['vet']['period'], r['truth']['P']) and passes(r)]
        S['injected'], S['injected_recovered_as_candidates'] = len(inj), len(rec)
    if a.control:
        c = [r for r in load_rows(a.control) if r.get('found')]
        S['control'] = dict(run=a.control, searched=len(c), candidates=sum(passes(r) for r in c))
    cand.sort(key=lambda r: -r['vet']['p_planet'] * min(r['vet']['snr'], 30))
    d = f'{WORK}/{a.run}'
    cols = ['tic', 'known', 'period', 'epoch', 'depth_ppm', 'n_transits', 'snr', 'p_planet', 'p_eb', 'p_blend',
            'p_nothing', 'k', 'k_lo', 'k_hi', 'Rp_earth', 'b', 'T14_h']
    with open(f'{d}/candidates.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols + ['bls_snr', 'bls_sde', 'sectors'])
        for r in cand:
            w.writerow([r['tic'], r['known']] + [f"{r['vet'][c]:.6g}" if c in r['vet'] else '' for c in cols[2:]]
                       + [f"{r['found']['snr']:.2f}", f"{r['found']['sde']:.2f}", ' '.join(map(str, r['sectors']))])
    json.dump(S, open(f'{d}/summary.json', 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('jobs'); p.add_argument('--sector', type=int, required=True); p.add_argument('--limit', type=int)
    p = sub.add_parser('search'); p.add_argument('--run', required=True); p.add_argument('--sector', type=int)
    p.add_argument('--device'); p.add_argument('--limit', type=int)
    p.add_argument('--invert', action='store_true'); p.add_argument('--inject', action='store_true')
    p.add_argument('--split', choices=['dev'], help="search only TransitNet's 40 dev stars (for setting a rule)")
    p = sub.add_parser('rank'); p.add_argument('--run', required=True); p.add_argument('--control')
    p = sub.add_parser('calib'); p.add_argument('--run', required=True); p.add_argument('--control', required=True)
    p.add_argument('--inject-run', required=True)
    a = ap.parse_args()
    dict(jobs=cmd_jobs, search=cmd_search, rank=cmd_rank, calib=cmd_calib)[a.cmd](a)
