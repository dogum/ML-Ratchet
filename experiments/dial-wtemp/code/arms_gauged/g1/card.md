# G1: Chronos, a time-series foundation model, zero-shot (gauged track)

**Approach:** G1 (no dial stop: a *generic prior*, used as a lens). **Group:** gauged. **Real-train labels:** 0.
**Member:** k0 (headline). **Released rung:** r1, Chronos-2 Small with the air temperature as a covariate.

## What it is
A pretrained forecasting network from Hugging Face, used as is. It has learned "what time series tend to do next"
from a large corpus of unrelated real and synthetic series (energy, traffic, weather, retail, ...). It knows nothing
about rivers, heat budgets or this project's data, and it is never trained or fine-tuned here. Given a stream's
recent observed water temperature and the basin's air temperature, it forecasts the water temperature 1, 3 and 7 days
ahead. Comparing it with persistence (copy the last observation) and with A1 (the heat-budget physics corrected by the
same observations) shows how much a generic statistical prior extracts from the record alone.

## Model, licence and credits
| item | value |
|---|---|
| model (released, r1) | `autogluon/chronos-2-small` (Chronos-2 Small, ~28 M parameters, encoder-only with group attention across the target and covariates; patches of 16 days; quantile head 0.01..0.99). Weights `models/chronos-2-small/model.safetensors`, sha256 `492290ae82bb89f9769e3479ce90b3179de1f33e600c34daa0352531538b23cd` |
| r0 model (not released) | `amazon/chronos-bolt-small` (Chronos-Bolt Small, T5 encoder-decoder, ~48 M parameters; quantiles 0.1..0.9). sha256 `06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd`. Weights removed from this folder after r1 was released (disk); code in `work/r0/predict.py`; re-downloadable from Hugging Face |
| **licence** | **Chronos-2 and Chronos-Bolt weights: Apache License 2.0** (model cards on huggingface.co; neither repository is gated; downloaded without a login on 2026-11-28). The weights are redistributed here unmodified under Apache-2.0; `models/chronos-2-small/README.md` is the original model card. Copyright Amazon.com, Inc. or its affiliates |
| code | `chronos-forecasting` 2.3.2 (Apache-2.0, Amazon), with transformers 5.24.1, accelerate, huggingface_hub, safetensors, tokenizers, hf_xet (Apache-2.0), einops, rich, typer (MIT), regex (Apache-2.0 + CNRI-Python), shellingham (ISC); installed in `../.venv` (system site packages visible; torch is the system 2.15.0+cpu, numpy/pandas the system ones; nothing shared was changed). The venv's site-packages are in `extra_files`, so they are hashed with the arm |
| citation | Ansari et al. (2024), "Chronos: Learning the Language of Time Series", TMLR; Ansari et al. (2025), "Chronos-2: From Univariate to Universal Forecasting", arXiv:2510.15821; Chronos-Bolt (Amazon, 2024) |

`numpy_only: false`: inference needs torch + transformers; porting the network to numpy was out of scope.
Predict time runs offline (`HF_HUB_OFFLINE=1`); everything it reads is in this folder or in `../.venv` (hashed).

## Inputs (only what the gauged protocol allows)
For target row r and lead L, the origin is s = r − L.
- **Target context:** `tw_obs[s − 511 : s + 1]` (512 days; NaN = missing; left-padded with NaN before the batch
  start). Nothing after row s is read, so the row-r forecast uses `tw_obs[: n_warm + t − lead + 1]` only
  (register.py's causality test checks this).
- **Covariate (r1):** the batch's daily mean air temperature (ERA5-Land `T_mean`, forcing column 1) over the same 512
  context days (past) and over the forecast days s+1 .. r (future). Same-day weather is an input in both protocols
  (a hindcast; HARNESS.md rule 7), so the forecast "knows" the weather up to the target day, as A1 does. Days after the
  target day are not given, so each lead is its own forward pass.
- No discharge, no attributes, no physics.

Context length 512 days was fixed before any scoring, for CPU and memory (Bolt's maximum 2,048 was 5x slower and
used 1.8 GB). Origins are batched 64 at a time; peak RSS 0.87 GB (dev gate).

## Outputs
- mean = the model's median (Chronos forecasts quantiles; its point forecast is the median).
- q05, q50, q95 native; q25/q75 interpolated between the 0.2/0.3 and 0.7/0.8 levels. Floored at 0 °C and sorted.
  No widening (dev cov90 0.93 / 0.90 / 0.90 at leads 1 / 3 / 7 as is).
- Fallback if an origin has no finite observation at all in its 512-day context (only at the very start of a
  record): max(0, 7-day mean air temperature) with fixed ±1.5/±4 °C bands. Label-free.

## Ratchet
Rule (ARMS_GUIDE section 6, non-learner arm, lead 3): keep a rung if the dev median RMSE at lead 3 (10 dev basins,
`arms_common/evaluate_dev.py`) falls by > 0.10 °C AND the gauged sim val skill at lead 3 (median NSE vs Tw_obs) does
not fall by more than 0.01. Sim val = a fixed subset of the FROZEN val set, every 20th sim (30 of 600), the same for
both rungs (Chronos on one shared thread is slow).

Dev gate (10 dev basins, train years, median RMSE °C; paired bootstrap vs persistence):

| rung | change | L1 | L3 | L7 | dev CRPS L1/L3/L7 | hot-day RMSE L1/L3/L7 | sim skill L1/L3/L7 (30 sims) | decision |
|---|---|---|---|---|---|---|---|---|
| persistence | last observation | 0.728 | 1.497 | 2.027 | point | 0.68 / 1.40 / 2.21 | 0.979 / 0.911 / 0.843 | reference |
| r0 | Chronos-Bolt Small, univariate | 0.728 (tie) | 1.353 (win) | 1.778 (win) | 0.356 / 0.660 / 0.852 | 0.77 / 1.52 / 2.01 | 0.9817 / 0.9291 / 0.8931 | base |
| **r1** | **Chronos-2 Small + air-temperature covariate** | **0.648 (win)** | **0.987 (win)** | **1.212 (win)** | 0.313 / 0.470 / 0.571 | 0.85 / 1.16 / 1.28 | **0.9877 / 0.9705 / 0.9544** | **released** |

r1 vs r0: lead-3 dev −0.366 °C (paired bootstrap 95 % [−0.705, −0.283], a win), sim skill +0.041; better at every
lead on both. Sim RMSE L1/L3/L7: r0 0.98 / 1.84 / 2.30, r1 0.83 / 1.27 / 1.42 (persistence 1.02 / 2.07 / 2.77).
For information, A1 (EnKF on StreamHeat, registered) on the same dev basins: 0.715 / 1.122 / 1.336; G1 r1 minus A1 =
−0.07 / −0.14 / −0.12 °C, all **ties** (95 % intervals include 0). A1 is better on the hot days (0.62 / 0.87 / 1.06)
and on sims (skill 0.994 / 0.986 / 0.980 on the same 30 sims; the sims are StreamHeat's own world).

**Caveat on r1:** it changes the model *and* adds the covariate (Chronos-Bolt cannot take covariates, so the covariate
needs Chronos-2). A Chronos-2 univariate run, which would separate the two, was not made (≈1.5 CPU-h per dev gate).
At most two rungs are allowed; r2 was not tried.

## Compute
- Training: none (0 CPU-h).
- Rung evaluation, one thread: r0 dev 2,117 s, r0 sim val 592 s, r1 dev 4,803 s, r1 sim val 4,600 s: **3.36 CPU-h**,
  plus about 1.2 CPU-h lost to two container restarts and ~0.1 h of timing tests.
- Predict (r1): 0.031 s CPU per target day per lead (4.4 s per 128 origins at full context); each lead is its own
  pass. Main exam estimate ≈ 3.3 CPU-h (44 basins × 2,922 days × 3 leads); the registry has the harness's estimate.
  r0 (Bolt) was about 6× cheaper (one pass for all leads, 0.014 s per origin).

## Limits
- It sees only the temperature record and the air temperature. No discharge, snowmelt, groundwater or shading:
  regime changes that do not show in air temperature (a dam release, a snowmelt pulse) reach it only through the
  record, with the lead's delay.
- Missing days and the long winter gaps of some gauges shrink the useful context; NaN handling is the model's own.
- Zero-shot means no adaptation: biases of the generic prior stay. It is worse than A1 on the hottest days (hot-day
  RMSE at lead 3: 1.16 vs 0.87 °C): it regresses towards the recent level, where physics follows the heat budget.
- Gauged track only: no forecast without an observed record.
- Not numpy-only; it needs torch and transformers. CPU-heavy: about 6× r0's cost.
