# Arms guide: the shared learner, the banks and the rules (Phase 2b)

This guide is for the four Phase 2b agents who build the arms of the owner's Water Temperature Dial. Phase 2a built the
pieces every arm shares, so that across arms only the **approach** differs. Read `wtemp/WTEMP_BRIEF.md` and
`wtemp/harness/HARNESS.md` first; this page assumes them.

`arms_common/` is **frozen** at READY. Learner arms hash `learner.py` (it is in their `extra_files`), so an edit would
break every registered arm. If something here is wrong, tell the coordinator; do not edit it.

## 1. What is here

```
/home/claude/wtemp/arms_common/
  learner.py         THE shared learner: input pipeline, torch training, numpy predict, hooks, sources, eval_val
  norm.json          FROZEN input standardisation (from the std bank). Never recompute it.
  banks.py           loaders for the banks and the FROZEN simulated validation set
  data/std/          std bank: 6,000 StreamHeat sims (standard prior)                    394 MB
  data/wide/         wide bank: 6,000 sims, SAME seeds, thermal prior x2 (S2)            131 MB own + X.npy hard-linked to std
  data/val/          FROZEN sim validation set: 600 sims (standard prior, other seeds)   79 MB
  MANIFEST.json      sizes, sha256 of every bank file, seeds, provenance, summaries
  pretrained/        s1_r0_seed0.pt / .npz: the S1 base recipe trained once (seed 0); the R4 starting point
  evaluate_dev.py    the dev gate (wraps harness/evaluate.py, which crashes on its reference comparison; section 9)
  templates/predict_learner.py   predict.py template for a learner arm
  build_banks.py, make_norm.py   how the banks and norm were built (do not re-run)
  sanity_s1.py       the Phase 2a sanity check (S1 base recipe, trained once; not an arm)
  tests/test_learner.py          hook tests (work/tests/test_learner.json: all pass)
  work/              Phase 2a outputs (sanity run, candidate folders). Not part of any arm.
  env.sh  STATUS.md  ARMS_GUIDE.md
```

Environment, for every script:

```bash
source /home/claude/wtemp/arms_common/env.sh       # one thread, numba cache, PYTHONPATH (wtemp, harness, streamheat, arms_common)
export NUMBA_CACHE_DIR=/home/claude/wtemp/arms_<you>/.numba     # your own, if you run StreamHeat
```

## 2. The shared learner (fixed for every arm that has a learner)

| Item | Value |
|---|---|
| Core | One LSTM layer, 64 units, dropout 0.1 before the head. 25,990 parameters with no extras (+256 per extra channel). The River Bake-off control. |
| Inputs per day | 16 dynamic channels (`learner.DYN_NAMES`): P/10, log1p P, T_mean, T_min, T_max (/10), SRAD net/150, LRAD_net/50, vp/1000, wind/3, PET/5, (pressure−85)/10, log1p SWE_era5/3, log1p q_mm, a missing-discharge flag, sin and cos of the day of year. Plus the batch's 18-value `static` vector, repeated every day. That makes 34 channels, plus the arm's extras. Everything comes from the harness batch. |
| Normalisation | FROZEN mean and sd per channel in `norm.json`, computed from the std bank. R5 uses it too, so every arm sees identical inputs. |
| Window | 730 days: 365 warm-up + 365 target. The loss uses labelled target days only. Inference runs in 365-day target blocks, each with its own 365-day warm-up. |
| Head | Linear(64 → 6). mean = 10 + 8·o0; q05 = 10 + 8·o1; q25…q95 = q05 + cumulative 8·softplus(o2…o5). The quantiles are monotone by construction. Units are °C. In residual mode, the centre 10 is replaced by the raw extra channel. |
| Loss | MSE(mean)/64 + mean pinball loss (5 quantiles)/8, on labelled target days, plus the arm's optional `extra_loss`. |
| Budget | **4,000 Adam steps × 32 windows**. lr 2e-3 with a cosine decay to 1e-4, gradient clip 1.0, no weight decay, no early stopping (the last step is used). |
| Seed | Seed = the member's repeat index (`rep`). It sets the torch init, dropout and the window draws. k = 0 members use seed 0. |
| Init | Torch default, seeded. Input columns that are constant in the std bank start at zero weight; in practice there are none (`norm.json["zero_init_cols"] = []`). |
| Sim windows | Discharge-gap augmentation: 10 % of bank windows get a NaN gap of 10–120 days, so the missing-discharge flag gets trained. |
| Predict | numpy only (float64). Outputs are floored at 0 °C (water under ice). Deterministic. |
| numpy vs torch | max \|Δ\| = 1.1e-14 °C against torch float64, and 9.9e-6 °C against torch float32 (8 sim and 2 real dev batches). |

`learner.make_cfg(**hooks)` raises `KeyError` if you try to set anything that is not a hook. That is on purpose.

### Hooks: the only knobs an arm may set

| Hook | What it does | Typical arm |
|---|---|---|
| `extras=[...]` | Extra input channels, one value per batch row. Sims: bank channel names (`tw_p0`, `te`, `tin`, `logbeta`, or any `banks.XCH`), or `BankSource(extras_fn=fn(bank, i) -> (T, k))`. Real batches: your `extras_fn(batch) -> (T, k)`. At predict time: `Model.predict(batch, extras)`. | R1, R2 (physics Tw), maybe R3 |
| `extra_norm={name: [mu, sd]}` | Normalisation for extras that are not bank channels. Bank channels use `norm.json`. | R1 |
| `target='residual'`, `residual_of=name` | The head is centred on the raw extra channel (°C), so the network learns obs − physics. | R2 (R1) |
| `init_from=path` | Start from a `.pt` or `.npz`. New extra input columns start at zero weight, so the starting model equals the checkpoint exactly (tested: Δ = 0). | R4 |
| `freeze=['lstm.']` | Keep parameters with these name prefixes fixed (for example, fine-tune the head only). | R4 |
| `train(..., extra_loss=fn)` | `fn(ctx)` returns a scalar torch tensor that is added to the loss. `ctx` holds `x` (raw inputs), `y` (target, NaN = no label), `aux` (channels passed to the loss only), `mean`, `q`, `h` (LSTM hidden states), `src` (source name of each window), `step`, `cfg` and `net`. The penalty sees every day of the window, unlabelled days included. | R3 (energy balance), S3 (domain loss) |
| sources and weights | `train(cfg, [(source, weight), ...])`. Each step draws a fixed share of the 32 windows from each source. | R4 (mix sims while fine-tuning), S3 |
| `seed` | = the repeat index. Set for you by `train_member`. | all |

Sources:

- `learner.BankSource('std'|'wide', target='tw_obs', extras=[...], aux=[...])`: windows from a bank.
- `learner.member_source(arm_dir, member, extras_fn, aux_fn)`: real-train labelled windows, read through LabelBudget.
- `learner.BatchSource(items)`: any list of harness batches with daily targets, or with `y=None` for unlabelled
  inputs (S3).
- `learner.real_label_source(labels)`: what `member_source` uses.

## 3. The banks and the frozen simulated validation set

Every sim is one random basin from `streamheat.generator.generate_basins`:

- The prior alternates WaterSim's `default` prior and jittered `camels` donors.
- The hydrology structure is drawn per basin: HBV, SAC-SMA, VIC-lite or GR4J, with degree-day or energy-balance
  snow.
- The thermal parameters come from the generator's prior. `wide=2` stretches every range two-fold (S2).

Each sim is driven by a **real ERA5-Land forcing window** drawn under the harness rule
(`splits.json['free_forcing']`: 466 CAMELS-US basins, dates ≤ 2015-09-30; `streamheat.rules.free_forcing`). Half of
the windows get the generator's climate perturbation. A sim is 1 warm-up year plus 4 simulated years. Its batch is
built with `bake.make_batch(forcing_df, q_df, spec, start, end, source='sim')`, using the sim's own forcing frame (all
11 `C.DYN` columns), its **simulated** discharge (standing in for observed discharge) and its spec. So a sim batch has
exactly the harness format: T = 1,826 rows, n_warm 365, n_target 1,460.

| Bank | Sims | Seeds | Prior | Use |
|---|---|---|---|---|
| `std` | 6,000 | `default_rng([20261128, 1, chunk])` | standard | S1, R4 pretraining, physics-channel pretraining |
| `wide` | 6,000 | **the same as std** | thermal ranges × 2 | S2 (domain randomisation) |
| `val` | 600 | `default_rng([20261128, 9, chunk])` | standard | **FROZEN** validation set for every arm's rung decisions |

Because std and wide share seeds, they have byte-identical inputs: the same forcing windows, the same discharge, the
same static vector (`X.npy` sha256 `16d21b4a…`, one hard-linked file). Only the thermal parameters and the water
temperatures differ. S2 vs S1 is therefore a clean test of the prior width.

Per-day channels: `X` holds the 11 forcing columns plus `q_mm`. `Y` holds:

- `tw`: the truth;
- `tw_obs`: the truth with sensor noise (AR(1) σ 0.15 °C, ρ 0.7, bias N(0, 0.1), rounded to 0.1 °C). **This is the
  training and validation target**;
- `tw_p0`: StreamHeat with *default* thermal parameters on the same hydrology;
- `te`: the equilibrium temperature;
- `tin`: the inflow temperature;
- `logbeta`: log10 of the exchange number β.

Every row has the physics channels, the warm-up rows included. `B.meta` has the true parameters and labels per sim.

```python
import banks, learner as L
B = banks.Bank('std'); b = B.batch(i); y = B.target(i)            # harness batch + Tw_obs over its target days
pairs = banks.val_pairs()                                          # FROZEN: [(batch, y_obs)] x 600
df, s = L.eval_val(M.predict_many)                                 # s['skill'] = median NSE over the 600 sims
df, s = L.eval_val(lambda bs, ex: M.predict_many(bs, ex), extras_fn=lambda V, i: my_extras(V.batch(i)))
# or, through any arm folder: evaluate.eval_pairs(armlib.Arm(dir), member, banks.val_pairs())   (same numbers)
```

Gauged sims (A1, G1): `b = V.batch(i); b['protocol'] = 'gauged'; b['lead'] = L; b['tw_obs'] = V.channel(i, 'tw_obs')`.
The row-t prediction may use `tw_obs[: n_warm + t - lead + 1]` only, as on real data.

Known sim-vs-real differences (StreamHeat README "Limits"):

- Sims run warm: the 99th percentile of each sim's maximum is 38 °C, while real daily means stay below about 33 °C.
- There are no reservoirs (the sims carry a reservoir *attribute*, but no reservoir thermal physics).
- The network is lumped.
- `tw_p0` on a sim uses the sim's *true* hydrology, so it is better informed than P0 physics on a real basin.

## 4. Training a member

**Zero-label arm (k = 0), e.g. S1:**

```python
import learner as L
m = {'id': 'k0', 'k': 0, 'subset': 'none', 'rep': 0}
net, cfg, rec = L.train_member(ARM, m, [(L.BankSource('std'), 1.0)], arm='s1')    # -> ARM/weights/k0.npz
```

**Real-label arm, all 15 curve members (R5 shown):**

```python
import bake, learner as L
for m in bake.curve_members():                       # k0010_r0..r4, k0030_r0..r3, k0100_r0..r2, k0300_r0..r1, kall
    src, lb = L.member_source(ARM, m)                # LabelBudget(m['subset'], ledger=ARM/labels_used.json, member=m['id'])
    L.train_member(ARM, m, [(src, 1.0)], arm='r5')   # seed = m['rep']; 4,000 steps; ARM/weights/<id>.npz
```

`member_source` reads labels only through `tempdata.LabelBudget`, and the ledger is what `register.py` audits.
`real_train_batch(gid)` gives the inputs over the basin's labelled train years. Windows are drawn as follows:

1. pick a station-year of the subset uniformly;
2. pick a labelled day in it;
3. put that day at a uniform position inside the window's 365 target days.

The loss sees only that member's labels; other days are NaN. Each member is trained **from scratch** (or from the same
`init_from`), with the same 4,000 steps whatever k is. Small k therefore means many passes over few labels; that is
part of what the curve measures.

**With physics extras (R2 shown):**

```python
def phys(b):                       # (T, 1): StreamHeat Tw on this batch, from the batch ONLY (no spec files)
    ...                            # cache per basin under ARM/work/ (labels-free, reused by all 15 members)
src, lb = L.member_source(ARM, m, extras_fn=phys)
L.train_member(ARM, m, [(src, 1.0)], extras=['tw_phys'], extra_norm={'tw_phys': [12.2, 7.0]},
               target='residual', residual_of='tw_phys', arm='r2')
# predict.py: extras(batch) = phys(batch); M.predict(batch, extras)
```

Then write the arm folder:

- `predict.py`: copy `templates/predict_learner.py`. It walks up to find `arms_common/learner.py` and loads
  `weights/<member>.npz`.
- `card.md`.
- `ratchet.json`, with `"extra_files": ["../../arms_common/learner.py"]` (adjust the depth) plus any physics code the
  predict path imports.

Run the dev gate with `python3 arms_common/evaluate_dev.py ARM`, and freeze with `python3 harness/register.py ARM`.
Put rung candidates under `ARM/work/...`: exam.py ignores folders whose path contains `/work/`, while any other
folder holding `ratchet.json` + `predict.py` must be registered.

## 5. Which hooks each arm uses (base recipe r0)

| Arm | Dial | Learner? | Sources | Hooks | Members | Notes |
|---|---|---|---|---|---|---|
| **P0** physics only | – | no | – | – | k0 | StreamHeat defaults on the batch. Write `spec_from_batch` (from `attrs`, `lat`/`lon`, the climate of `forcing`) once, in a shared module, so R1/R2/R3/A1 produce *the same* physics channel. Bands from sim-bank residuals (`tw_p0` vs `tw_obs`) or widen-only on dev. Reference: P0 on dev = 2.20 °C (section 8). |
| **S1** sim-only | 0–2 | yes | `BankSource('std')` | none | k0 | The base recipe = `pretrained/s1_r0_seed0` (the sanity run). Rung idea: a dev-calibrated thermal prior bank (`generator.dev_thermal_prior()`, same seeds → X unchanged, only Y new; check the X hash). |
| **S2** domain randomisation | 0–2 | yes | `BankSource('wide')` | none | k0 | Identical inputs to std; only the thermal prior width differs. |
| **S3** domain adaptation | 3 | yes | `BankSource('std')` + `BatchSource` of **unlabelled** real batches (`y=None`) | `extra_loss` on `ctx['h']` split by `ctx['src']` (e.g. MMD/CORAL between sim and real windows) | k0 | Real inputs only from `bake.free_forcing_basins()` / real-train / dev basins, dates ≤ 2015-09-30 (build with `bake.make_batch(td.forcing(..), td.discharge(..), td.spec(..), ...)`; `td.*` guards end dates, so stop at 2015-09-30). No temperatures. |
| **G1** foundation model zero-shot | – | no | – | – | k0 | Not the learner. Gauged track (needs past Tw), or ungauged with covariates if the model allows. Sim val via gauged sim batches (section 3). |
| **R1** calibration + discrepancy | 4 | yes | `member_source` | `extras=['tw_cal']` (StreamHeat with parameters calibrated on the member's labels) + `target='residual'` | 15 | Calibration is per member, on that member's labels only (a joint fit over its basins; `streamheat.calibrate`, about 30 s per basin). The physics run on unlabelled basins and windows uses the member's parameters. |
| **R2** physics + residual | 4–5 | yes | `member_source` | `extras=['tw_phys']` (P0's physics on the batch) + `target='residual'` | 15 | Rung idea: pretrain the residual on the std bank (`extras=['tw_p0']`, then `init_from`). Then it is also R4-like; say so in the card. |
| **R3** physics-penalised | 4–5 | yes | `member_source` (+ optionally unlabelled real or sim windows for the penalty) | `extra_loss` (energy balance, e.g. mean ≈ (T_in + β·T_e)/(1 + β) on steady days) with `aux` channels (`aux_fn`: StreamHeat T_e, T_in, log β on the batch); not inputs | 15 | The penalty acts on unlabelled days too; that is where it adds information. Pick the weight by the rung rule, not on the exam. |
| **R4** sim pretrain + real fine-tune | 5 | yes | `member_source` (optionally + `BankSource('std')`) | `init_from='…/arms_common/pretrained/s1_r0_seed0.pt'` (or S1's released weights; record which, with sha256), optional `freeze` | 15 | The seed sets only the fine-tuning. The fine-tune uses the same fixed budget and schedule as everyone else. |
| **R5** black box | 6 | yes | `member_source` | none | 15 | The control: real labels only, no physics, no sims. |
| **A1** data assimilation | – | no | – | – | k0 | EnKF on StreamHeat with observed Tw up to t − lead (gauged, leads 1/3/7). Tune on gauged sim batches and the dev gate. |

The approach is the only difference: same inputs, same budget, same seeds, same scoring. Use only the listed hooks.
A rung must never change the learner's architecture, budget, optimiser or normalisation.

## 6. The rung rule (at most 2 rungs per arm)

- `r0` is the base recipe in the table above. On top of it an arm may try **at most 2 rungs** (`r1`, `r2`), one
  change each, in order. Each is judged against the incumbent. Log every rung, kept or rejected, in `ratchet.json`
  with its numbers and reason.
- A rung may change approach knobs only: sources and their weights, extras, target, `extra_loss` form or weight,
  `init_from`, `freeze`, the bank's simulator prior, or the physics calibration. It may not change the fixed learner.
- **Decisions use only two things:**
  - the **frozen sim val set**: `skill` = median NSE over the 600 sims against `tw_obs`, from `learner.eval_val` or
    `evaluate.eval_pairs`;
  - the **dev gate**: `evaluate_dev.py`, headline member, median RMSE over the 10 dev basins, with its paired
    bootstrap.
  Nothing else: not the exam, and not your own real-train holdouts dressed up as a gate.
- **Real-label arms (R1–R5) and S3:** keep a rung if the headline (kall) dev median RMSE falls by **> 0.10 °C** AND
  the sim val skill does not fall by more than **0.01**.
- **Sim-only arms (S1, S2):** keep a rung if the sim val skill rises by **> 0.01** AND the dev median RMSE does not
  rise by more than 0.10 °C (the classic ML Ratchet rule), *or* it passes the real-label rule above.
- **Non-learner arms (P0, G1, A1):** P0 has no rungs (it is "uncalibrated" by definition). G1 and A1 use the
  real-label rule (A1 on gauged lead 3).
- **Why 0.10 °C and not the harness's suggested 0.05 °C:** retraining S1's base recipe with seed 1 instead of 0 moved
  the dev median RMSE by 0.06 °C (section 8), so 0.05 °C is inside seed noise. 0.01 of sim val skill is 10 times its
  seed noise (0.001).
- **Screening, to save compute:** decide real-label rungs on the headline member `kall` alone, optionally with
  `k0030_r0` as information. Train all 15 members only for the released rung.

## 7. Compute (one thread, measured)

| Item | CPU |
|---|---|
| One training run (4,000 steps × 32 windows), sim bank | 430 s ≈ **7.2 min** (0.11 s/step; 0.02 s of it is window sampling) |
| One training run, real labels (kall) | ≈ 6.7 min (sampling 0.001 s/step; the source builds in 6 s; 250 MB RSS) |
| With StreamHeat extras | plus ~0.05–1 s per basin-batch, once per basin. Cache it: the physics is label-free, so compute it once for all 66 real-train basins and reuse it across members (R1 is the exception: its parameters differ per member). |
| Predict: dev gate | 0.7 s per member |
| Predict: frozen sim val (600 sims) | 8.6 s per member |
| Predict: exam | a few seconds per member (registry estimate) |
| **Zero-label arm** (1 member × r0 + 2 rungs) | ≈ 25 min |
| **Real-label arm** (rungs screened on kall, then 15 members for the released rung) | ≈ (1 + 2 + 15) × 7 min ≈ **2.1 h**. Full 15 members for every rung: ≈ 5.3 h (avoid). |
| R1 calibration | about 30 s per basin per member (DE): the k = 300/526 members calibrate up to 66 basins, so budget about 1 h of calibration per arm |

Memory: a training process uses 300–700 MB (the banks are memory-mapped). Run each member as its own `setsid nohup`
job with `nice`. Use `bash -c 'echo $$ > pidfile; exec …'` so the pid file holds the real PID. Never `pkill -f`.

## 8. Sanity check (Phase 2a; S1 base recipe, trained once; NOT an arm)

Frozen sim val (600 sims, against Tw_obs; medians over sims):

| Row | RMSE °C | NSE (skill) | KGE | bias | CRPS | cov90 |
|---|---|---|---|---|---|---|
| **S1 sanity (shared learner, std bank, seed 0)** | **1.80** | **0.935** | 0.857 | +0.07 | 0.87 | 0.944 |
| P0-style physics on the sim (`tw_p0`: default thermal parameters, the sim's *true* hydrology) | 1.72 | 0.943 | 0.857 | +0.14 | 1.36 (point) | – |
| air2stream pooled (a2s_pooled, real-train fit) | 2.86 | 0.829 | 0.760 | −1.37 | 1.41 | 0.798 |
| logistic (registered arm, kall) | 2.95 | 0.822 | 0.768 | −1.19 | 1.47 | 0.786 |
| climatology (registered arm, kall) | 4.99 | 0.562 | 0.533 | −2.49 | 2.55 | 0.906 |

Dev gate (10 dev basins, train years, ungauged; medians over basins):

| Row | RMSE °C | pooled | NSE | KGE | bias | CRPS | cov90 | hot RMSE (bias) | heatwave RMSE |
|---|---|---|---|---|---|---|---|---|---|
| **S1 sanity (k = 0)** | **1.49** | 1.56 | 0.952 | 0.902 | +0.19 | 0.78 | 0.97 | 1.61 (−0.01) | 1.70 |
| P0 reference (StreamHeat defaults, WaterData spec, observed Q) | 2.20 | 2.54 | 0.887 | 0.828 | +0.23 | 1.68 (point) | – | 2.07 (−0.78) | 2.13 |
| air2stream pooled | 2.51 | 2.64 | 0.873 | 0.791 | −1.41 | 1.23 | 0.87 | 4.25 (−2.72) | 2.59 |
| logistic (kall) | 2.71 | 2.80 | 0.858 | 0.77 | −1.45 | 1.32 | 0.84 | 3.41 (−1.91) | 2.59 |
| climatology (kall) | 4.14 | 3.99 | 0.628 | 0.63 | −0.16 | 1.97 | 0.98 | 5.64 (−5.54) | 5.41 |
| own logistic, 2-fold (own-basin labels; information only) | 1.55 | 1.62 | 0.936 | 0.95 | +0.05 | 0.74 | 0.88 | 1.85 (−1.43) | 1.71 |
| own air2stream, 2-fold (information only) | 1.14 | 1.20 | 0.962 | 0.975 | −0.01 | 0.55 | 0.87 | 1.26 (−0.51) | 1.05 |

Paired bootstrap (S1 sanity minus reference, median RMSE, 95 % interval):

- vs a2s_pooled: −1.02 °C [−1.51, −0.01], a **win**;
- vs own logistic: −0.05 [−0.25, +0.25], a tie;
- vs own air2stream: +0.36 [+0.17, +0.60], a loss.

The P0 reference here runs over every labelled train year with the WaterData spec. StreamHeat's README V0 figure
(2.08 °C) is the validation half only, on non-ice days.

**Seed noise** (S1 base recipe retrained with seed 1; `work/sanity_s1_seed1/sanity.json`):

| | seed 0 | seed 1 | Δ |
|---|---|---|---|
| sim val skill (median NSE, 600 sims) | 0.9353 | 0.9343 | 0.001 |
| sim val median RMSE °C | 1.800 | 1.811 | 0.011 |
| dev median RMSE °C | 1.494 | 1.437 | 0.057 |
| dev bias °C | +0.19 | +0.06 | 0.13 |
| dev hot / heatwave RMSE °C | 1.61 / 1.70 | 1.61 / 1.78 | 0.01 / 0.08 |
| dev cov90 | 0.969 | 0.975 | |

Single dev basins move by up to ±0.34 °C between seeds: Mill Cr CA −0.34, Sagehen CA +0.30. The sim val set
resolves differences of about 0.003 in skill. The dev gate resolves about 0.1 °C. Training takes 0.119 h and
0.128 h of CPU for the two seeds.

## 9. Must-knows

1. **Use `arms_common/evaluate_dev.py`, not `harness/evaluate.py`.** The harness script crashes in its paired
   comparison with the dev references: the persistence row has 3 leads per basin, so its index has 30 rows against
   the arm's 10 (`ValueError: operands could not be broadcast together with shapes (10,) (30,)`). The wrapper runs
   the harness's own `run_arm` with that block skipped, then adds `paired_vs_refs` per (row, lead). The outputs are
   the same files in `<arm>/work/eval/`. Reported to the coordinator; the harness is not edited.
2. **`learner.py` and `norm.json` are frozen.** Their sha256 are in `STATUS.md`. Learner arms list `learner.py` in
   `extra_files`; `Model` reads only the weights `.npz`, which carry the normalisation, so `norm.json` is not read at
   predict time.
3. **Predict from the batch only.** register.py refuses data-file reads at predict time. A physics arm must build its
   StreamHeat spec from `batch['attrs']`, `lat`, `lon` and the forcing, not from `td.spec(gid)`; the `uid` is opaque.
   Write that `spec_from_batch` once (the P0 agent) and share it, so P0, R1, R2, R3 and A1 run the same physics.
4. **The extra last row.** Batches have T = n_warm + n_target + 1 rows; the last row's `q_mm` is NaN, and its date
   can be 2015-10-01. When you read inputs with `td.forcing` / `td.discharge` yourself, stop at 2015-09-30, or the
   guard raises.
5. **Candidate folders go under `work/`.** exam.py refuses any unregistered folder `arms_*/<x>/` or
   `arms_*/<g>/<x>/` that holds `ratchet.json` + `predict.py`, unless its path contains `/work/`.
6. **The banks are read-only** (chmod a-w, hashes in MANIFEST.json, `banks.verify(name)` checks them). A new
   simulator prior (an S1/S2 rung) means a new bank in *your* folder. With the same seeds and the same thermal-prior
   keys, `X.npy` is unchanged, so hard-link it and simulate only `Y`. Check the hash. Disk: about 130 MB per new Y.
7. **R4's pretrained start** is `pretrained/s1_r0_seed0.pt`: S1's base recipe, seed 0, sim val skill 0.935, dev
   1.49 °C. If S1 releases a better rung before R4 trains, R4 may start from that instead. Either way, record the
   path and its sha256 in ratchet.json and card.md, and keep it identical across the 15 members.
8. **Only the ungauged protocol** is supported by the learner. A1 (and G1, if it forecasts) are the gauged arms.
9. **Sims are not reality.** S1 already beats the pooled classical baselines on dev (1.49 vs 2.51–2.71 °C). It is
   worse than own-basin air2stream (1.14), a row that uses that basin's own labels. What to watch: bands (sim cov90
   0.94, dev 0.97, slightly wide) and regulated basins (no reservoir physics).
10. **Disk budget.** The banks are 585 MB on disk. Each training checkpoint is about 0.3 MB, so keep them. Do not
    copy the banks.
