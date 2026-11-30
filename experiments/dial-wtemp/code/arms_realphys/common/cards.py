"""Write card.md for the arms_realphys arms (agent Rb) from the hand-written text below + measured numbers.

usage: python3 cards.py ARM       (after finalize.py and the final dev eval: <arm>/work/eval/final_summary.json)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_lib as T  # noqa: E402

TITLE = {'r1': 'R1: StreamHeat calibrated on the real labels + a learned discrepancy',
         'r2': 'R2: StreamHeat physics as input + a learned residual',
         'r3': 'R3: real labels + a heat-budget penalty in the loss (physics-penalised learner)'}
STOP = {'r1': '4', 'r2': '4-5', 'r3': '4-5'}

WHAT = {
    'r1': """Two steps per curve member, both on that member's real-train labels (read only through
`tempdata.LabelBudget`, ledger `labels_used.json`):

1. **Calibrate the physics.** StreamHeat's 8 thermal parameters (SHADE, WIND_FN, NET, VM, GW_SHARE, GW_DEPTH,
   GW_OFFSET, MELT_T; bounds `streamheat.calibrate.CAL_BOUNDS`; W_ADV kept at its default 0) are fitted **jointly over
   all the member's labelled basins**: ONE parameter set per member. Objective: the mean over basins of the per-basin
   RMSE on the member's labelled days. Differential evolution (popsize 6 = 48 sets, 20 generations, seed = repeat
   index, StreamHeat defaults in the initial population, so the fit cannot end worse than P0 on its own objective).
   The physics run is exactly the predict-time one: `arms_common/physics_shared.py` on the real-train batch
   (`spec_from_batch`, observed discharge), in StreamHeat batch mode (checked equal to 0.0 degC).
2. **Learn the discrepancy.** The shared learner gets the calibrated physics as 4 extra daily inputs (Tw_cal, T_e,
   T_in, log10 beta: the calibrated run's water temperature, equilibrium temperature, inflow temperature and exchange
   number) and is trained in residual mode: its head is centred on Tw_cal, so it learns obs - Tw_cal.

**How the parameters transfer to unseen basins.** Exam basins have no labels, so a per-basin fit cannot be used. The
member's single pooled set is applied unchanged to every basin; what differs between basins is everything the physics
derives from the batch: the spec (`spec_from_batch`: area, elevation, slope, land cover, soils, reservoirs, latitude,
and the climate of the forcing, which sets e.g. the groundwater temperature), the observed discharge and the weather.
Basin-specific corrections beyond that are the learner's job: it sees the static attribute vector and the physics
states, so the discrepancy it learns can depend on basin type. StreamHeat's own dev study found the same: a joint fit
transfers (V4, 1.84 degC on held-out dev basins vs 2.08 uncalibrated) while medians of per-basin fits do not (V3, 2.23).
k0 (no labels): nothing to calibrate, so the defaults (= P0's physics), and the learner trained on simulations.
With default parameters R1's k0 recipe is exactly R2's k0 recipe (same 4 physics channels, same sims, seed 0), so the
two k0 networks are numerically identical (max weight difference 0.0; only the channel name differs). The arms differ
from k = 10 on.""",
    'r2': """StreamHeat with its **default** thermal parameters (exactly P0's physics: `arms_common/physics_shared.py`,
`spec_from_batch`, observed discharge) is run on every batch. Its water temperature Tw_phys and three of its states
(equilibrium temperature T_e, inflow temperature T_in, log10 of the exchange number beta) are 4 extra daily inputs of
the shared learner, which is trained in residual mode on the member's real-train labels: the head is centred on
Tw_phys, so the network learns obs - Tw_phys. No calibration: all of the correction is learned.
k0 (no labels): the same network trained on simulations (std bank sims, `tw_obs` targets) with the same physics
channels computed by `physics_shared` on each sim batch (not the bank's `tw_p0`, which knows the sim's true hydrology).
That k0 member is sim-pretraining-like (R4 territory) and is reported only as the curve's zero point; no real-label
member starts from it. It is numerically identical to R1's k0 (with no labels, R1's calibrated physics is the
defaults).""",
    'r3': """The shared learner with **no physics inputs** (the 34 standard channels only), trained on the member's
real-train labels with an energy-balance penalty added to the loss (`extra_loss` hook). Physics enters only the loss.

**The penalty.** StreamHeat's lumped channel heat budget, linearised around the equilibrium temperature, is
`tau dT/dt = (T_in - T) + beta (T_e - T)`: the stream relaxes toward its steady state
`T_ss = (T_in + beta T_e) / (1 + beta)` with time constant `s = tau / (1 + beta)` (days). For the network's predicted
mean m_t on every target day of every window (labelled or not), the daily heat-budget residual is

    e_t = m_t + s_t (m_{t+1} - m_{t-1}) / 2 - T_ss,t        (degC)

and the penalty is `lambda * sum_t w_t e_t^2 / sum_t w_t / 8^2` (the same /8^2 scale as the MSE term), lambda = 0.25.
T_e, T_in, beta and tau come from StreamHeat with default parameters on the batch (`physics_shared`; aux channels, not
inputs); T_ss is floored at 0 degC (ice). `w_t = exp(-|d ln Q| / 0.2)` down-weights days of fast flow change, where the
budget's steady-inflow assumption (Q_in = Q) fails. A quarter of each step's 32 windows are **unlabelled** real-train
windows (inputs are free; all 66 real-train basins), so the penalty acts where there are no labels: that is where it
can add information.
k0 (no labels): the same loss with simulation labels (std bank sims) in place of real ones, plus the same unlabelled
real collocation windows.""",
}

LIMITS = {
    'r1': ["One pooled parameter set per member: it cannot represent spring-fed or snow-dominated basins and warm "
           "lowland basins at once (StreamHeat dev study: Sagehen, Rio Mora). The learner has to absorb that.",
           "Calibration objective = mean per-basin RMSE: regions with many labelled basins (HUC2 17 holds 47 % of the "
           "pool) dominate the fit.",
           "Small k: 8-10 basins per k = 10 member; the pooled set then reflects those few basins' regions."],
    'r2': ["The default-parameter physics is about 2.2 degC off on dev; the learner must learn the whole correction "
           "from labels, so the bands and the extremes depend on how well the labels cover hot days.",
           "No reservoir thermal physics in StreamHeat: regulated basins rely on the learner alone."],
    'r3': ["The penalty uses default-parameter physics, which is ~2 degC off on dev; a hard constraint would pull "
           "the network toward a wrong budget, so it is soft (lambda 0.25) and the labels dominate at kall.",
           "The penalty constrains only the mean, not the quantiles.",
           "Penalty weight not tuned on small k (the rung rule screens on kall only)."],
}
COMMON_LIMITS = [
    "Bands are the learner's quantile head and are **too narrow on dev** (kall cov90 about 0.5-0.6 vs 0.90 nominal; "
    "small-k members much worse, about 0.15-0.25 at k = 10; the sim-trained k0 is fine at about 0.9): "
    "trained on real labels with a fixed 4,000-step budget, the head fits the training labels' residual spread, which "
    "is much smaller than the error on new basins. No widen-only factor was applied (dev was used for the gate only), "
    "so treat q05-q95 as optimistic. Agent Ra's R5 shows the same (cov90 0.57).",
    "Dev gate = 10 basins: differences under ~0.1 degC are seed noise (ARMS_GUIDE section 8).",
    "Ungauged protocol only (the learner does not read past water temperature).",
]


def f3(x):
    return '' if x is None else f'{x:.3f}' if isinstance(x, float) else str(x)


def main(arm):
    d = T.arm_dir(arm)
    meta = json.load(open(os.path.join(d, 'ratchet.json')))
    S = json.load(open(os.path.join(d, 'work', 'eval', 'final_summary.json')))
    rel = meta['released']
    sv = json.load(open(os.path.join(T.cand_dir(arm, rel), 'work', 'eval', f'{rel}_simval.json')))
    dev = S['dev']
    L = [f'# {meta["arm_id"]}', '', f'**{TITLE[arm]}.** Approach {arm.upper()}, dial stop {STOP[arm]}. Agent Rb '
         f'(Phase 2b, arms_realphys). Released rung: **{rel}**. Shared learner: `arms_common/learner.py` '
         '(one LSTM layer, 64 units, quantile head, 4,000 Adam steps x 32 windows, seed = repeat index), unchanged.',
         '', '## What it is', '', WHAT[arm], '',
         '## Inputs and predict path', '',
         '- Learner inputs: the 16 standard daily channels + the 18-value static vector (ARMS_GUIDE section 2)'
         + {'r1': ' + 4 calibrated-physics channels (Tw_cal, T_e, T_in, log10 beta); residual head on Tw_cal.',
            'r2': ' + 4 default-physics channels (Tw_phys, T_e, T_in, log10 beta); residual head on Tw_phys.',
            'r3': ' only; the physics is in the training loss, not the inputs.'}[arm],
         '- Predict (`predict.py` -> `../common/rp.py`): physics from the batch only (`physics_shared.physics_channels`'
         + (', with the member\'s parameters from `calib/<member>.json`' if arm == 'r1' else '') + '), then the '
         'learner in numpy (float64), floored at 0 degC. Deterministic. StreamHeat\'s numba kernels compile in memory '
         '(no on-disk cache read at predict time).' if arm != 'r3' else
         '- Predict (`predict.py` -> `../common/rp.py`): the learner in numpy (float64) on the batch, floored at '
         '0 degC. No physics at predict time. Deterministic.',
         f'- physics_shared.py sha256 `{T.PS_SHA}`.', '',
         '## Members and labels', '',
         '- 16 members: the 15 frozen curve subsets (`bake.curve_members()`: k = 10 x5, 30 x4, 100 x3, 300 x2, 526 x1), '
         'each trained from scratch on its own labels only (LabelBudget; seed = repeat index), plus **k0** (subset '
         '"none", zero real labels; trained on simulations, see above).',
         '- Same budget for every member: 4,000 steps x 32 windows' + (' (24 labelled + 8 unlabelled collocation '
                                                                        'windows)' if arm == 'r3' else '') + '.',
         '- Dev: gate only (`real_labels.dev_use = ["gate"]`). No widening.', '',
         '## Rungs (ARMS_GUIDE section 6: keep if kall dev median RMSE falls by > 0.10 degC and the frozen sim val '
         'skill falls by no more than 0.01; screened on kall)', '',
         '| rung | change | decision | dev RMSE | bias | cov90 | hot RMSE | sim val skill | why |',
         '|---|---|---|---|---|---|---|---|---|']
    for r in meta['rungs']:
        L.append(f'| {r["id"]} | {r["change"]} | {r["decision"]} | {f3(r.get("dev_rmse"))} | {f3(r.get("dev_bias"))} '
                 f'| {f3(r.get("dev_cov90"))} | {f3(r.get("dev_hot_rmse"))} | {r.get("sim_val_skill")} | {r["why"]} |')
    L += ['', meta.get('rungs_not_tried', ''), '', '## Dev results (10 dev basins, train years, ungauged; medians over basins)',
          '', '| member | k | RMSE | NSE | KGE | bias | CRPS | cov90 | hot RMSE | heatwave RMSE |', '|---|---|---|---|---|---|---|---|---|---|']
    for m in meta['members']:
        v = dev.get(f'{m["id"]}|ungauged')
        if v:
            L.append(f'| {m["id"]} | {m["k"]} | {v["rmse"]:.3f} | {v["nse"]:.3f} | {v["kge"]:.3f} | {v["bias"]:+.2f} | '
                     f'{v["crps"]:.3f} | {v["cov90"]:.2f} | {v["hot"]["rmse"]:.2f} | {v["heatwave"]["rmse"]:.2f} |')
    L += ['', '**Dev learning curve** (median RMSE over the 10 dev basins; mean and sd over repeats):', '',
          '| k | repeats | RMSE mean | sd |', '|---|---|---|---|']
    for k, c in sorted(S['curve_dev'].items(), key=lambda kv: int(kv[0])):
        L.append(f'| {k} | {c["n_repeats"]} | {c["rmse_median_mean"]:.3f} | {c["rmse_median_sd"]:.3f} |')
    if arm == 'r1':
        pc = json.load(open(os.path.join(d, 'work', 'eval', 'physics_only_curve.json')))
        L += ['', '**Calibration alone** (information only, not a decision input: the member\'s calibrated StreamHeat '
              'without the learner, same dev batches):', '', '| k | repeats | physics-only RMSE mean | sd |',
              '|---|---|---|---|']
        for k, c in sorted(pc['curve'].items(), key=lambda kv: int(kv[0])):
            L.append(f'| {k} | {c["n_repeats"]} | {c["rmse_median_mean"]:.3f} | {c["rmse_median_sd"]:.3f} |')
        ck = json.load(open(os.path.join(d, 'calib', 'kall.json')))
        L += ['', f'kall pooled parameters ({ck["n_basins"]} basins, {ck["n_labels"]:,} labels; objective mean '
              f'basin RMSE {ck["objective_mean_basin_rmse"]["default"]:.2f} -> '
              f'{ck["objective_mean_basin_rmse"]["calibrated"]:.2f} degC): '
              + ', '.join(f'{k} {v:.3g}' for k, v in ck['params'].items()) + '. Defaults: '
              + ', '.join(f'{k} {v:.3g}' for k, v in ck['defaults'].items()) + '.']
    ref = S.get('paired_vs_refs', {})
    if ref:
        L += ['', '**Paired bootstrap, kall vs dev references** (median RMSE difference, 95 % interval):', '']
        for k, x in ref.items():
            if isinstance(x, dict) and 'rmse' in x:
                L.append(f'- vs {k}: {x["rmse"]["diff"]:+.2f} degC [{x["rmse"]["ci95"][0]:+.2f}, '
                         f'{x["rmse"]["ci95"][1]:+.2f}]: {x["rmse"]["verdict"]}')
    L += ['', f'**Frozen sim val** (600 sims, released rung, kall member): skill (median NSE) {sv["skill"]:.4f}, median '
          f'RMSE {sv["rmse"]:.2f} degC, cov90 {sv["cov90"]:.2f}. The real-label members are not trained on sims, so '
          'this is a transfer check (real -> sim), not a target.', '',
          '## Compute', '', f'{meta["compute"]["train_cpu_hours"]:.2f} CPU-h in total, one thread '
          f'({meta["compute"]["notes"]}). Predict: see registry exam estimate.', '',
          '## Limits', '']
    L += [f'- {x}' for x in LIMITS[arm] + COMMON_LIMITS]
    open(os.path.join(d, 'card.md'), 'w').write('\n'.join(L) + '\n')
    print('wrote', os.path.join(d, 'card.md'))


if __name__ == '__main__':
    main(sys.argv[1])
