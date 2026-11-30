# R5: black box (`r5_blackbox`)

**Dial stop 6.** The shared learner trained from scratch on the member's real labels only: no simulations, no physics
channels, no pretraining. The released recipe (rung r2) adds two hand-made input channels computed from the batch
forcing: the trailing 7-day and 30-day mean air temperature (a statistical memory feature, the input of the classical
logistic / air2stream models; NOT a physics model output). Normalised with the T_mean constants of `norm.json`.

- **k = 0 member (fallback):** the UNTRAINED shared learner: torch default initialisation with seed 0, zero training
  steps, no labels and no sims. With no labels a black box has nothing to learn; this is what it predicts (about
  10 degC every day, the head's centre). Dev median RMSE 7.10 degC. Chosen over a
  climatology fallback because any climatology needs real labels (it would not be k = 0) and would not be the black-box
  learner. Declared as member `k0` (subset "none"; no ledger labels).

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
| rung | change | on | dev kall median RMSE degC | bias | cov90 | hot RMSE | sim val skill | decision | why |
|---|---|---|---|---|---|---|---|---|---|
| r0 | base | - | 1.327 | +0.02 | 0.57 | 1.81 | 0.859 | base | base recipe (ARMS_GUIDE section 5) |
| r1 | sample windows basin-uniformly (not station-year-uniformly) | r0 | 1.593 | -0.08 | 0.47 | 1.93 | 0.857 | rejected | vs r0: dev kall median RMSE +0.266 degC (paired bootstrap 95 % [-0.09, +0.34], tie), sim val skill -0.0015; hot-day RMSE 1.93 vs 1.81 |
| r2 | extra inputs: trailing 7- and 30-day mean air temperature (no physics) | r0 | 1.222 | -0.07 | 0.56 | 1.83 | 0.860 | released | vs r0: dev kall median RMSE -0.105 degC (paired bootstrap 95 % [-0.27, +0.44], tie), sim val skill +0.0010; hot-day RMSE 1.83 vs 1.81 |

## Dev learning curve (released rung; 10 dev basins, train years, ungauged; median over basins)
| k (station-years) | members | dev median RMSE, mean over repeats (sd) | sim val skill (median NSE) |
|---|---|---|---|
| 0 | 1 | 7.104 (0.000) | -0.230 |
| 10 | 5 | 2.208 (0.553) | - |
| 30 | 4 | 1.742 (0.321) | - |
| 100 | 3 | 1.542 (0.108) | - |
| 300 | 2 | 1.342 (0.075) | - |
| 526 | 1 | 1.222 (0.000) | 0.860 |

Headline `kall` on dev: median RMSE 1.222 degC, pooled 1.786, NSE 0.966,
KGE 0.891, bias -0.07, CRPS 0.691, cov90 0.56, hot-day RMSE
1.83 (bias -0.83), heatwave RMSE 1.78.
References on dev: S1 sanity (k = 0) 1.49, P0 2.20, a2s_pooled 2.51, logistic (kall) 2.71, climatology 4.14,
own-basin air2stream (2-fold, own labels) 1.14.

**Reading the curve.** Without a prior the black box needs labels: 2.21 degC at k = 10 with a large spread between
repeats (sd 0.55; repeat r4 3.27, the worst), 1.74 at k = 30, 1.54 at k = 100, 1.34 at k = 300 and 1.22 at kall.
It is still falling at kall, so more station-years would probably help. Compared with R4 (sim pretrain + fine-tune,
same learner) on the same dev basins: R4 1.40 / 1.42 / 1.39 / 1.34 / 1.35 at k = 10 / 30 / 100 / 300 / all, so R5
is behind below k = 300, level at k = 300 and ahead only at kall (a tie by the 10-basin bootstrap). The pooled RMSE
at kall (1.79 vs R4 1.57) and cov90 (0.13-0.56 over the curve vs R4 0.85-0.95) favour R4 even there: R5 kall wins 6 of
the 10 dev basins, but the median hides three where it misses badly (camels_07301500 2.51 vs R4 1.69,
camels_08377900 2.74 vs 1.35, camels_10343500 3.41 vs 2.77 degC), and its bands are far too narrow. Sim val skill 0.860 (R4 0.929):
R5 never sees a sim, so this is out-of-distribution for it, not a training target.

## Compute
2.183 single-thread CPU-hours of training (r5_r0: 0.1269 h; r5_r1: 0.1307 h; r5_r2: 0.1358 h; final (14 members; kall reused): 1.7897 h).
Predict: about 1 s per member on the dev gate; 600-sim val about 9 s per member.

## Limits
- Ten dev basins: every rung difference here is a bootstrap tie; r2 cleared the 0.10 degC margin by
  0.005 degC.
- The air-memory channels are feature engineering; they make R5 slightly less "black" (no physics, but a domain hint
  that air temperature with lag drives water temperature).
- Bands are too narrow on dev (cov90 0.56 at kall): the quantile head learns training-basin residuals
  (about 0.7 degC) and does not know the error on new basins. Not widened (no widen-only step).
- No physics anchor: expect drift outside the training climate (region and heat-extreme boards).
