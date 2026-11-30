# R4: sim pretrain + real fine-tune (`r4_pretrain_finetune`)

**Dial stop 5.** The shared learner starts from the S1 base recipe (trained on 6,000 StreamHeat sims, std bank) and is
fine-tuned on the member's real labels with the same fixed budget as every other arm. The released recipe (rung r1)
keeps sims in the fine-tune: each step draws 24 real windows and 8 std-bank sim windows, so the network keeps seeing
the simulator's physics while it learns real basins.

- **Start point:** `arms_common/pretrained/s1_r0_seed0.pt` (sha256 01121c70...b904), the Phase 2a S1 sanity run
  (seed 0; sim val skill 0.935, dev 1.49 degC). Identical for all 15 members; the member's seed sets only the
  fine-tuning (dropout, window draws).
- **k = 0 member:** the pretrained model itself (no fine-tuning), weights/k0.npz = a byte copy of
  `pretrained/s1_r0_seed0.npz`. Its dev score equals the S1 sanity check exactly
  (1.494 degC). It is not the registered S1 arm (S1's own rungs may differ).
- **Physics:** none at predict time (no extra channels). Physics enters only through the pretraining and the 25 %
  sim windows during fine-tuning.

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
| r0 | base | - | 1.518 | -0.40 | 0.54 | 1.83 | 0.875 | base | base recipe (ARMS_GUIDE section 5) |
| r1 | mix the std sim bank into fine-tuning: 8 of 32 windows per step are sims | r0 | 1.350 | -0.07 | 0.85 | 1.92 | 0.929 | released | vs r0: dev kall median RMSE -0.168 degC (paired bootstrap 95 % [-0.52, +0.21], tie), sim val skill +0.0546; hot-day RMSE 1.92 vs 1.83 |
| r2 | freeze the LSTM (pretrained on sims): fine-tune the head only | r1 | 1.455 | -0.02 | 0.95 | 1.57 | 0.928 | rejected | vs r1: dev kall median RMSE +0.105 degC (paired bootstrap 95 % [-0.17, +0.38], tie), sim val skill -0.0014; hot-day RMSE 1.57 vs 1.92 |

## Dev learning curve (released rung; 10 dev basins, train years, ungauged; median over basins)
| k (station-years) | members | dev median RMSE, mean over repeats (sd) | sim val skill (median NSE) |
|---|---|---|---|
| 0 | 1 | 1.494 (0.000) | 0.935 |
| 10 | 5 | 1.403 (0.050) | - |
| 30 | 4 | 1.423 (0.053) | - |
| 100 | 3 | 1.394 (0.110) | - |
| 300 | 2 | 1.345 (0.002) | - |
| 526 | 1 | 1.350 (0.000) | 0.929 |

Headline `kall` on dev: median RMSE 1.350 degC, pooled 1.565, NSE 0.955,
KGE 0.860, bias -0.07, CRPS 0.682, cov90 0.85, hot-day RMSE
1.92 (bias -1.14), heatwave RMSE 1.86.
References on dev: S1 sanity (k = 0) 1.49, P0 2.20, a2s_pooled 2.51, logistic (kall) 2.71, climatology 4.14,
own-basin air2stream (2-fold, own labels) 1.14.

**Reading the curve.** The pretrained start does most of the work: 10 station-years already take the dev median RMSE
from 1.49 (k = 0) to 1.40, the repeats agree closely (sd 0.05 at k = 10), and every further label buys little
(1.39 at k = 100, 1.35 at k = 300 and kall; total gain about 0.15 degC, about 2.5x the S1 seed noise). The k = 100
repeats spread more (sd 0.11) than the other k. Bands stay usable at every k (cov90 0.85-0.95), and sim val skill
stays near the pretrained model's (0.929 vs 0.935 at kall). For comparison, the R5 black box (same learner, no sims)
on the same dev basins: 2.21 / 1.74 / 1.54 / 1.34 / 1.22 at k = 10 / 30 / 100 / 300 / all. R4 is ahead below
k = 300, level at k = 300, and behind only at kall (1.35 vs 1.22; a tie by the 10-basin bootstrap).

## Compute
2.134 single-thread CPU-hours of training (r4_r0: 0.126 h; r4_r1: 0.1325 h; r4_r2: 0.0696 h; final (14 members; kall reused): 1.8063 h).
Predict: about 1 s per member on the dev gate; 600-sim val about 9 s per member.

## Limits
- Ten dev basins: every rung difference here is a bootstrap tie; the 0.10 degC margin is about 2x seed noise.
- Bands from the quantile head; the 25 % sim windows widen them (cov90 0.85 at kall vs
  0.54 without sims), still below nominal on dev.
- The released recipe's sims are the std bank (warm-biased sims, no reservoir physics); the fine-tune cannot fix
  what neither the sims nor the 66 real-train basins contain (e.g. regulated rivers).
- Head-only fine-tuning (r2, rejected on median RMSE) was better on hot days (1.57 vs
  1.92 degC) and on coverage (cov90 0.95); recorded, not used.
