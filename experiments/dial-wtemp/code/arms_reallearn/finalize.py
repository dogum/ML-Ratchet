"""Write ratchet.json + card.md of a final arm from the logged rung evaluations and the final evaluation.
usage: python3 finalize.py <r4|r5>      (needs <arm>/work/eval/final_simval.json from evalrung.py <arm> final all ...)"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl  # noqa: E402

REL = {'r4': ('r1', 'r0'), 'r5': ('r2', 'r0')}          # released rung, and what it builds on
CAND = os.path.join(rl.ROOT, 'work', 'cand')


def j(p):
    return json.load(open(p))


def cpu_h(arm):
    """Single-thread training CPU-hours: every candidate member + every final member except the copied kall."""
    tot, parts = 0.0, {}
    for c in sorted(glob.glob(os.path.join(CAND, f'{arm}_r*'))):
        h = sum(j(f).get('train_cpu_h', 0) for f in glob.glob(os.path.join(c, 'work', 'train', '*.json')))
        parts[os.path.basename(c)] = round(h, 4); tot += h
    d = os.path.join(rl.ROOT, rl.ARMS[arm]['arm_id'])
    h = sum(j(f).get('train_cpu_h', 0) for f in glob.glob(os.path.join(d, 'work', 'train', '*.json'))
            if not f.endswith('kall.json'))
    parts['final (14 members; kall reused)'] = round(h, 4); tot += h
    return tot, parts


def rung_rows(arm):
    rel, _ = REL[arm]
    rows = []
    for r in ('r0', 'r1', 'r2'):
        c = os.path.join(CAND, f'{arm}_{r}')
        sv = j(os.path.join(c, 'work', 'eval', f'{r}_simval.json'))
        sp = j(os.path.join(c, 'work', 'spec.json'))
        dv = sv['dev']['kall|ungauged']
        row = {'id': r, 'change': 'base' if r == 'r0' else rl.CHANGES[(arm, r)][1], 'on': sp['on'] if r != 'r0' else None,
               'spec': sp['spec'], 'dev_rmse': round(dv['rmse'], 4), 'dev_bias': round(dv['bias'], 3),
               'dev_cov90': round(dv['cov90'], 3), 'dev_hot_rmse': round(dv['hot_rmse'], 3),
               'simval_skill': round(sv['simval']['kall']['skill'], 4)}
        if r == 'r0':
            row.update(decision='released' if rel == 'r0' else 'base', why='base recipe (ARMS_GUIDE section 5)')
        else:
            dc = j(os.path.join(c, 'work', 'eval', 'decision.json'))
            pr = dc['paired_rmse']
            why = (f'vs {dc["incumbent"]}: dev kall median RMSE {dc["d_dev_rmse"]:+.3f} degC (paired bootstrap 95 % '
                   f'[{pr["ci95"][0]:+.2f}, {pr["ci95"][1]:+.2f}], {pr["verdict"]}), sim val skill {dc["d_skill"]:+.4f}; '
                   f'hot-day RMSE {dc["hot_cand"]:.2f} vs {dc["hot_inc"]:.2f}')
            row.update(decision='released' if r == rel else dc['decision'], why=why)
        rows.append(row)
    return rows


def curve_md(fs):
    out = ['| k (station-years) | members | dev median RMSE, mean over repeats (sd) | sim val skill (median NSE) |',
           '|---|---|---|---|']
    sv = fs.get('simval', {})
    byk = {}
    for m in rl.members16():
        if m['id'] in sv:
            byk.setdefault(m['k'], []).append(sv[m['id']]['skill'])
    for k, v in fs['curve_dev'].items():
        s = byk.get(int(k), [])
        ss = f'{sum(s) / len(s):.3f}' if s else '-'
        out.append(f'| {k} | {v["n_repeats"]} | {v["rmse_median_mean"]:.3f} ({v["rmse_median_sd"]:.3f}) | {ss} |')
    return '\n'.join(out)


def main():
    arm = sys.argv[1]
    d = os.path.join(rl.ROOT, rl.ARMS[arm]['arm_id'])
    rel, on = REL[arm]
    fs = j(os.path.join(d, 'work', 'eval', 'final_simval.json'))
    tot, parts = cpu_h(arm)
    rows = rung_rows(arm)
    extra = {}
    if arm == 'r4':
        extra['init_from'] = {'path': 'arms_common/pretrained/s1_r0_seed0.pt', 'sha256': rl.sha(rl.PRE),
                              'what': 'S1 base recipe (std bank, seed 0; Phase 2a sanity run), identical for all members'}
        extra['k0_member'] = 'the pretrained model itself (weights/k0.npz = byte copy of pretrained/s1_r0_seed0.npz)'
        notes = (f'single thread; rungs screened on kall ({", ".join(f"{k} {v} h" for k, v in parts.items())}). '
                 'Excludes the shared S1 pretraining (0.119 CPU-h, Phase 2a, arms_common/pretrained) that every '
                 'member starts from.')
    else:
        extra['k0_member'] = ('fallback: the UNTRAINED shared learner (torch default init, seed 0, zero steps, no '
                              'labels, no sims); it predicts about 10 degC everywhere (the head centre)')
        notes = f'single thread; rungs screened on kall ({", ".join(f"{k} {v} h" for k, v in parts.items())})'
    extra['released_spec'] = rl.spec_for(arm, rel, on)
    meta = rl.write_meta(d, arm, rows, rel, tot, notes, extra)
    if arm == 'r5':
        meta['feature_engineering'] = ('shared learner inputs (16 daily + 18 static from the batch) + 2 extra channels: '
                                       'trailing 7- and 30-day mean air temperature (T_mean) from the batch forcing')
        json.dump(meta, open(os.path.join(d, 'ratchet.json'), 'w'), indent=1)
    open(os.path.join(d, 'card.md'), 'w').write(card(arm, meta, rows, fs, parts, tot))
    print(json.dumps({'arm': meta['arm_id'], 'released': rel, 'cpu_h': round(tot, 3)}, indent=1))


def rung_md(rows):
    out = ['| rung | change | on | dev kall median RMSE degC | bias | cov90 | hot RMSE | sim val skill | decision | why |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        out.append(f'| {r["id"]} | {r["change"]} | {r["on"] or "-"} | {r["dev_rmse"]:.3f} | {r["dev_bias"]:+.2f} | '
                   f'{r["dev_cov90"]:.2f} | {r["dev_hot_rmse"]:.2f} | {r["simval_skill"]:.3f} | {r["decision"]} | '
                   f'{r["why"]} |')
    return '\n'.join(out)


def card(arm, meta, rows, fs, parts, tot):
    hd = fs['dev']['kall|ungauged']
    k0 = fs['dev'].get('k0|ungauged', {})
    common = f"""
## Learner (shared, unchanged)
`arms_common/learner.py` (sha256 305884b9...): one LSTM layer, 64 units, quantile head (mean + q05..q95), 730-day
windows (365 warm-up), 4,000 Adam steps x 32 windows, lr 2e-3 cosine to 1e-4, clip 1.0, seed = repeat index. Inputs:
16 daily channels + 18 static, frozen `norm.json`. numpy-only inference (`predict.py` = arms_common template).

## Members (the learning curve)
k0 + the 15 frozen curve subsets (k = 10 x5, 30 x4, 100 x3, 300 x2, 526 x1), labels read only through
`tempdata.LabelBudget` (ledger `labels_used.json`). Each member trains with the full fixed budget. Headline: `kall`.
Dev labels: gate only (never a training target).

## Ratchet (rungs screened on kall; ARMS_GUIDE section 6 rule: keep if dev median RMSE falls > 0.10 degC and sim val
skill falls by no more than 0.01)
{rung_md(rows)}

## Dev learning curve (released rung; 10 dev basins, train years, ungauged; median over basins)
{curve_md(fs)}

Headline `kall` on dev: median RMSE {hd['rmse']:.3f} degC, pooled {hd['rmse_pooled']:.3f}, NSE {hd['nse']:.3f},
KGE {hd['kge']:.3f}, bias {hd['bias']:+.2f}, CRPS {hd['crps']:.3f}, cov90 {hd['cov90']:.2f}, hot-day RMSE
{hd['hot_rmse']:.2f} (bias {hd['hot_bias']:+.2f}), heatwave RMSE {hd['heatwave_rmse']:.2f}.
References on dev: S1 sanity (k = 0) 1.49, P0 2.20, a2s_pooled 2.51, logistic (kall) 2.71, climatology 4.14,
own-basin air2stream (2-fold, own labels) 1.14.

## Compute
{tot:.3f} single-thread CPU-hours of training ({'; '.join(f'{k}: {v} h' for k, v in parts.items())}).
Predict: about 1 s per member on the dev gate; 600-sim val about 9 s per member.
"""
    if arm == 'r4':
        head = f"""# R4: sim pretrain + real fine-tune (`r4_pretrain_finetune`)

**Dial stop 5.** The shared learner starts from the S1 base recipe (trained on 6,000 StreamHeat sims, std bank) and is
fine-tuned on the member's real labels with the same fixed budget as every other arm. The released recipe (rung r1)
keeps sims in the fine-tune: each step draws 24 real windows and 8 std-bank sim windows, so the network keeps seeing
the simulator's physics while it learns real basins.

- **Start point:** `arms_common/pretrained/s1_r0_seed0.pt` (sha256 01121c70...b904), the Phase 2a S1 sanity run
  (seed 0; sim val skill 0.935, dev 1.49 degC). Identical for all 15 members; the member's seed sets only the
  fine-tuning (dropout, window draws).
- **k = 0 member:** the pretrained model itself (no fine-tuning), weights/k0.npz = a byte copy of
  `pretrained/s1_r0_seed0.npz`. Its dev score equals the S1 sanity check exactly
  ({k0.get('rmse', float('nan')):.3f} degC). It is not the registered S1 arm (S1's own rungs may differ).
- **Physics:** none at predict time (no extra channels). Physics enters only through the pretraining and the 25 %
  sim windows during fine-tuning.
"""
        lim = f"""
## Limits
- Ten dev basins: every rung difference here is a bootstrap tie; the 0.10 degC margin is about 2x seed noise.
- Bands from the quantile head; the 25 % sim windows widen them (cov90 {rows[1]['dev_cov90']:.2f} at kall vs
  {rows[0]['dev_cov90']:.2f} without sims), still below nominal on dev.
- The released recipe's sims are the std bank (warm-biased sims, no reservoir physics); the fine-tune cannot fix
  what neither the sims nor the 66 real-train basins contain (e.g. regulated rivers).
- Head-only fine-tuning (r2, rejected on median RMSE) was better on hot days ({rows[2]['dev_hot_rmse']:.2f} vs
  {rows[1]['dev_hot_rmse']:.2f} degC) and on coverage (cov90 {rows[2]['dev_cov90']:.2f}); recorded, not used.
"""
    else:
        head = f"""# R5: black box (`r5_blackbox`)

**Dial stop 6.** The shared learner trained from scratch on the member's real labels only: no simulations, no physics
channels, no pretraining. The released recipe (rung r2) adds two hand-made input channels computed from the batch
forcing: the trailing 7-day and 30-day mean air temperature (a statistical memory feature, the input of the classical
logistic / air2stream models; NOT a physics model output). Normalised with the T_mean constants of `norm.json`.

- **k = 0 member (fallback):** the UNTRAINED shared learner: torch default initialisation with seed 0, zero training
  steps, no labels and no sims. With no labels a black box has nothing to learn; this is what it predicts (about
  10 degC every day, the head's centre). Dev median RMSE {k0.get('rmse', float('nan')):.2f} degC. Chosen over a
  climatology fallback because any climatology needs real labels (it would not be k = 0) and would not be the black-box
  learner. Declared as member `k0` (subset "none"; no ledger labels).
"""
        lim = f"""
## Limits
- Ten dev basins: every rung difference here is a bootstrap tie; r2 cleared the 0.10 degC margin by
  {-(rows[2]['dev_rmse'] - rows[0]['dev_rmse']) - 0.10:.3f} degC.
- The air-memory channels are feature engineering; they make R5 slightly less "black" (no physics, but a domain hint
  that air temperature with lag drives water temperature).
- Bands are too narrow on dev (cov90 {hd['cov90']:.2f} at kall): the quantile head learns training-basin residuals
  (about 0.7 degC) and does not know the error on new basins. Not widened (no widen-only step).
- No physics anchor: expect drift outside the training climate (region and heat-extreme boards).
"""
    return head + common + lim


if __name__ == '__main__':
    main()
