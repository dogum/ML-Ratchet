"""Prior Wars round 2 read against its control and against round 1 (ROUND2_PREREG.md sections 4, 5 and 7.2).

    python compare_rounds.py [<round-2 results folder>]        default: round2_results/

Reads round 1's published results.json, the round-1-settings rerun (round1rerun/results.json) and round 2
(round2/results.json). Writes round2_results/comparison.json and prints the tables in ROUND2_RESULTS.md. Reads no
exam label: only the scored results files. Contrast values are 'arm minus the compared arm' in headline skill
(higher is better), with the paired-bootstrap 95 % interval each run already computed."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ('round1', 'round1rerun', 'round2')
ORDER = ['gridpulse', 'basindetective', 'bldg_recs', 'bldg_bdg2', 'plantdetective', 'energynet']
ARMS = ['P', 'G-dev', 'G-sim', 'G-sim+dev']


def load(d):
    return {'round1': json.load(open(f'{HERE}/results.json')),
            'round1rerun': json.load(open(f'{d}/round1rerun/results.json')),
            'round2': json.load(open(f'{d}/round2/results.json'))}


def headlines(r):
    return {(x['model'], x['arm']): x['value'] for x in r['rows'] if x['kind'] == 'arm' and x['item'] == '_headline'}


def contrasts(r):
    return {(c['model'], c['contrast']): c for c in r['contrasts']}


def main(d):
    R = load(d)
    H = {k: headlines(v) for k, v in R.items()}
    C = {k: contrasts(v) for k, v in R.items()}
    out = {'headlines': [], 'verdicts': [], 'summary': {}}
    for m in ORDER:
        for a in ARMS:
            v = {k: H[k].get((m, a)) for k in RUNS}
            out['headlines'].append(dict(model=m, arm=a, **v,
                                         round2_minus_rerun=None if None in (v['round2'], v['round1rerun'])
                                         else v['round2'] - v['round1rerun']))
        for c in ('C1', 'C2', 'C3', 'C4'):
            row = dict(model=m, contrast=c, arm=C['round2'][(m, c)]['arm'], vs=C['round2'][(m, c)]['vs'])
            for k in RUNS:
                x = C[k].get((m, c))
                row[k] = None if x is None else dict(diff=x['headline_diff'], ci95=x['ci95'], verdict=x['verdict_for_arm'])
            out['verdicts'].append(row)
    pre = [v for v in out['verdicts'] if v['contrast'] in ('C1', 'C2', 'C3')]
    for a, b in (('round1rerun', 'round2'), ('round1', 'round1rerun'), ('round1', 'round2')):
        flips = [f"{v['model']} {v['contrast']}: {v[a]['verdict']} -> {v[b]['verdict']}" for v in pre
                 if v[a] and v[b] and v[a]['verdict'] != v[b]['verdict']]
        out['summary'][f'{a}_vs_{b}'] = {'same': len(pre) - len(flips), 'of': len(pre), 'flips': flips}
    json.dump(out, open(f'{d}/comparison.json', 'w', newline='\n'), indent=1)

    nm = {m: R['round2']['models'][m]['title'] for m in ORDER}
    print('| Model | Arm | Round 1 (published) | Round-1 settings, rebuilt inputs | Round 2 | Round 2 minus rerun |')
    print('|---|---|---|---|---|---|')
    for h in out['headlines']:
        f = lambda x: '' if x is None else f'{x:.3f}'
        print(f"| {nm[h['model']]} | {h['arm']} | {f(h['round1'])} | {f(h['round1rerun'])} | {f(h['round2'])} | "
              f"{'' if h['round2_minus_rerun'] is None else format(h['round2_minus_rerun'], '+.3f')} |")
    print()
    print('| Model | Contrast (arm vs) | Round 1 | Rerun | Round 2 |')
    print('|---|---|---|---|---|')
    for v in out['verdicts']:
        cell = lambda x: '' if x is None else f"{x['verdict']} ({x['diff']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}])"
        print(f"| {nm[v['model']]} | {v['contrast']} ({v['arm']} vs {v['vs']}) | {cell(v['round1'])} | "
              f"{cell(v['round1rerun'])} | {cell(v['round2'])} |")
    print()
    print(json.dumps(out['summary'], indent=1))


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/round2_results'))
