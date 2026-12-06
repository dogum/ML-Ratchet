# GPSQuake v1.0 (`r8_svgp_cls`) | Reviewer A, first pass

- **Model:** GPSQuake, version 1.0, released rung `r8_svgp_cls`
- **Base commit:** `74bf84d` (worktree `mlr-gpsq2`; unrelated uncommitted doc edits by others were present and not read where they belong to reviewer B)
- **Date:** 2026-12-06
- **Reviewer:** A (independent; `docs/audits/reviews/reviewer-b/` not read)
- **Protocol:** [`SKILL.md`](../../SKILL.md), severity rubric in [`README.md`](../../README.md)
- **Probe:** [`gpsquake_v1_0_probe.py`](gpsquake_v1_0_probe.py) (numpy/scipy + the model module; 28 s on one thread)

**Verdict: MINOR HYGIENE.** No probe found a bug in standardization, export, causality, loss or exam scoring that changes a
published number. The code matches the logs: all 8 rungs replay, every exam number in `model.yaml` and the card matches
`training/logs/exam.json`, PyTorch and TypeScript reproduce NumPy to `<= 4.3e-10`. Four things need attention: (A) the
earthquake/slow-slip split depends on the step being within about 5 days of the supplied epoch, and the cards do not say so;
(B) the public API and the site instrument return a class with no post-event data; (C) the dev "leave-one-out 71.4 %"
coverage is an arithmetic identity, not a check; (D) two Cascadia sites appear in dev and exam under different receiver IDs.
Several published sentences are factually wrong (listed at the end).

The real dev and exam windows (`work/real_splits.npz`), the simulated banks and the noise pool are not in the repository.
Every real-data probe below runs on the six shipped exam examples (`models/gpsquake/examples/`) unless stated.

## The 10 checks

| # | Check | Result | Evidence (one line) |
|---|---|---|---|
| 1 | Intended use and information boundary | FINDING (A, B) | Real Noto steps moved 10 d off the epoch are called slow slip at P = 1.000; with no post-event day the model still returns "seasonal" (P 0.39–0.51), reachable from the site sliders. |
| 2 | Weights, standardization, sensitivity | PASS | 1,278 finite floats (63 + 3 + 1,065 + 147); all 147 displacement-head slots are exactly 0; `svgp_x_std` min 0.087; SVGP head moves logits by at most 0.61. |
| 3 | PyTorch ↔ NumPy ↔ TypeScript parity | PASS | Torch physics-GP logits 6.1e-11 rel, full probs 4.0e-12; site test 3.48e-11 (18 cases); 36 extra perturbed cases 4.3e-10; f32 vs f64 weights 5.0e-8. |
| 4 | Causality / look-ahead | PASS (within contract) | Nothing past +60 d enters exam windows; centring and noise scale use only t ≤ −15 / ≤ −25 d. The epoch is label-derived by design (see A). |
| 5 | Metadata-only / scrambled signal | PASS | y = 0 with each example's timestamps, gaps and sigmas: seasonal 6/6 (P 0.893–0.913); rows permuted in time: seasonal 6/6. |
| 6 | Train-vs-real alignment and splits | FINDING (D) | No shared station ID across 8 groups, but ALBH/AL2H/ALB4 (0–18.5 m) and BCNS/PGC5 (7.3 m) are co-located: 10/70 exam ETS windows sit on 2 dev ETS sites. |
| 7 | Loss, seeds, reproducibility | PASS by reading; replay UNMEASURED | NumPy and torch seeded in every trainer (101–103, 204–208) and bank (1001–2201); banks absent, so no retrain replay. |
| 8 | Rung arithmetic | PASS | 8/8 logged decisions reproduce; r5 cleared the +0.01 margin by 0.0009; r8 sits exactly on the dev FAR gate (0.16 vs 0.12). |
| 9 | Twin-test triage | UNMEASURED | `dev_twin_test.py` output lives in `work/`; only `ratchet.yaml` val2 numbers are available (r8 sim F1 0.846). |
| 10 | Calibration and intervals | FINDING (C) | Widen factors [2.65, 1.524, 2.027] are ≥ 1 and match the log; exam coverage numbers match; the quoted LOO dev coverage is 15/21 for any data. |

## Findings

### A. The supplied epoch, not the transient's shape, decides "earthquake" vs "slow slip" for steps [UNDOCUMENTED LIMIT]

- **What failed?** The earthquake hypothesis only has onset days −3..+3 at full prior weight plus ±5, ±8, ±12 at
  `log_eq_off_weight = −6.64` (`gpsquake.py:33-41`, `:563-564`). Their total prior mass is 0.00112, and the trained value
  sits 5.2 % from its training bound of −7. The slow-slip grid spans −18..+18 d with uniform weight and a 4-day
  half-duration (`gpsquake.py:47-48`), which is close to a step. A sharp step away from t = 0 is therefore explained as
  slow slip. `model.yaml` says only that the window "assumes a candidate epoch t=0 is supplied".
- **What changed when tested?** (probe section D)
  - Real Noto steps re-timed relative to t = 0: J968 (84.2 mm) and J263 (17.9 mm) stay "earthquake" (P = 1.000) for
    −5..+5 d, and become "slow slip" with P = 1.000 at ±10 and ±20 d.
  - A synthetic E+N step added to quiet HSRE becomes "slow slip" at P 0.99–1.00 when it is 15–20 d from the epoch,
    for 5, 10 and 30 mm. A 5 mm step is already "slow slip" (P 0.93) at +5 d.
  - A tanh ramp (τ = 10 d) is "slow slip" at every onset from −20 to +20 d, so ramp shape is recognised.
  - A sustained 10 mm East offset at +30 d on HSRE (antenna-like) gives "slow slip", P = 0.998.
- **What consequence remains unmeasured?** Exam earthquake epochs are catalogue dates, so earthquake recall is not
  affected. 8 of the 10 quiet-station false alarms in `exam.json` were "slow slip". That fits this mechanism, but the
  per-station exam inputs are not in the repository, so I could not confirm it. Accuracy with an epoch that is off by
  days (any operational use) is unmeasured.

### B. Input guardrails: predictions without post-event data, in Python and on the site [MINOR HYGIENE]

- **What failed?** `predict_single` and `GPSQuake.predict` (`gpsquake.py:527`, `:937-966`) have no minimum-data check.
  The site sliders allow "post-event days" down to 7 and "gap after event" up to 15 days
  (`site/src/instruments/gpsquake/ui.ts:53-81`). Together they remove every observation at t ≥ 0. The TypeScript
  `predict` (`net.ts:452`) has no NaN-row filter. Python's class API drops NaN rows. Neither API rejects data outside
  [−365, +60] d.
- **What changed when tested?** (probe section E, plus ad hoc TypeScript run)
  - With no post-event observation, all six examples return "seasonal" (P = 0.39–0.51), with σ of 338–463 mm on E.
    That includes J968, whose real horizontal offset is 84 mm. A single observation returns "seasonal" (P 0.416) with σ 504 mm.
    The wide σ is honest; the class label is not.
  - All-NaN input (class API) and empty arrays raise `IndexError: too many indices`, which does not say what is wrong.
    One NaN passed to `predict_single` raises a Cholesky `ValueError`.
  - TypeScript `predict` with one NaN row returns NaN for all three probabilities. Python drops the row and returns finite
    output on all 6 examples.
  - Appending 120 realistic synthetic days beyond +60 to HSRE (fitted trend + annual term + matched white noise) moved
    P(seasonal) from 0.900 to 0.821. The class did not change.
- **What consequence remains unmeasured?** None on the exam: every exam window had ≥ 25 post-event days and no NaN.
  The exposure is the site UI corner case and direct API use.

### C. The "leave-one-out dev coverage 71.4 %" is an identity, not a calibration check [MINOR HYGIENE]

- **What failed?** `exam.py:67-81` sets the widening to the 16th of 21 sorted dev z-scores. It then counts leave-one-out
  hits against the 15th of the remaining 20. For any 21 distinct scores where the 1.0 floor does not bind, exactly 15 hit.
  The card (`MODEL_CARD.md:65`), NOTEBOOK and `meta_json` quote "LOO dev 68 % coverage 71.4 % on each component" as
  verification.
- **What changed when tested?** (probe section J) Over 2,000 random sets of 21 scores, the LOO hit count was 15 every
  time (0.7143). The real exam coverage was 92.5 % pooled on earthquakes (Noto 95.0 %, Kamchatka 52.6 %, Kamchatka
  North 12.5 %) and 97.9 % on quiet stations. These numbers match `exam.json` and are disclosed as limits.
- **What consequence remains unmeasured?** No published number changes. The dev data needed for a real held-out check
  (for example leave-one-event-out: Simeonof vs Amatrice) is not in the repository.

### D. Co-located receivers across dev and exam ETS; "year" disjointness holds only for event classes [MINOR HYGIENE]

- **What failed?** `split.py:430-445` checks disjointness by 4-character station ID only. In `splits.json`:
  - Dev ETS station ALBH and exam ETS stations AL2H and ALB4 are 0.0 m and 18.5 m apart.
  - Dev BCNS and exam PGC5 are 7.3 m apart.
  - Within the exam, AL2H and ALB4 both appear for the 2023-04-16 episode, so the same ground motion is counted twice.
  - `model.yaml` `split.dev` says dev has "zero overlap with noise pool or exam by station, event, and year". Event classes
    are year-disjoint. Quiet windows are not.
- **What changed when tested?** (probe section K)
  - 10 of 70 exam ETS windows lie on the two physical sites that supply 6 of 25 dev ETS windows. Their windows do not
    overlap in time: dev covers 2010–2014 and exam 2017–2023.
  - 80 of 80 exam quiet windows share calendar days with dev quiet windows (dev epochs 2013–2024, exam 2012–2024).
  - Kamchatka stations are 136–1,496 km from the epicentre. The nearest quiet station is 5,397 km away (6,685 km from
    Noto). The noise-pool coordinates are not in `splits.json`.
- **What consequence remains unmeasured?** Dev only gated rungs and set p2 simulator ranges. No dev window was a
  training sample, so the bias is probably small. Per-window exam predictions are not stored, so I could not recompute
  ETS recall (0.786) without these 10 windows, or the bootstrap clustered by physical site.

## Other measured items (no finding)

- **Weights.**
  - Groups: 63 GP hyperparameters, 3 widen factors, 1,065 active SVGP values and 147 displacement-head values.
    All 147 are exactly 0, so `exp(clip(0)) = 1` and the physics-GP displacement is untouched. This confirms the card.
  - Three values sit within 8 % of a training bound: `log_eq_off_weight` (5.2 %), `gamma_sse_u` 1.134 (98.2 % of
    [0.05, 1.2]) and `sig_a2[E]` (5.9 %).
  - On the six examples the SVGP head is nearly a constant bias (+0.17, −0.19, −0.15). Exceptions: JORD and HSRE, max
    |Δlogit| 0.61. Out-of-support inputs (MGRB `post_ratio` z = 12.2, UKU1 `vh_sse` z = 9.5) get the bias only.
- **Invariances.** Row shuffling and a (100, −50, 30) mm offset change nothing (0.0).
- **Class-conditional simulator augmentations.** `simbank.py:135` adds near-quake outages only to earthquake windows.
  `simbank.py:154` adds prior ETS ramps only to slow-slip windows. Measured effects on real inputs are small:
  - A 2–10 mm prior ramp at −300..−200 d raises P(slow slip) by at most +0.035 on HSRE and +0.115 on JORD.
  - Dropping days 0..14 raises P(eq) on JORD from 0.066 to 0.244. The physics-only path moves the same way
    (0.057 → 0.186), so the learned head is not the cause.
- **Up component.** The simulator's slow-slip |U|/H ratio has a median of 0.82 (p90 1.8; 3,000 p2 draws), and the learned
  vertical slow-slip prior is at its bound. UKU1 (a Kamchatka quake, 3.3 mm) is called slow slip (P 0.731) on an 11 mm
  Up estimate. With Up set to zero it becomes seasonal (P 0.783). Whether real Cascadia ETS vertical/horizontal ratios
  match is not measurable here.
- **Documented single-station limits reproduce.**
  - 1-day and 5-day 60 mm glitches are absorbed (P(seasonal) 0.90).
  - A 10-day 60 mm glitch gives "earthquake" with a −35.6 mm offset.
  - A sustained 5 mm step at t = 0 gives "earthquake" (P 0.919).
- **Noise robustness.** Adding white noise (E/N σ, 3× on Up; 20 draws) changes nothing on J263 up to 4 mm. At 4 mm, JORD
  flips to seasonal 15/20 times, UKU1 is seasonal 13/20 times and HSRE gets 2/20 earthquake calls.
- **Rungs.**
  - All 8 decisions reproduce under both the stated FAR rule (+0.04) and the coded one (`ratchet.py`: +0.041).
  - r7 fails the MAE gate: 3.133 mm against a 3.015 mm limit.
  - The val2 scores imply a Brier skill of 0.468–0.639, all inside [0, 1].
  - The released chain rests on r5, which cleared the +0.01 margin by only +0.0009.
- **Simulator physics checks** (`training/physics_check.py`, run in memory):
  - Okada Table 2 worst relative error 3.86e-4; dip-90 limit 2.22e-6; point-source limit 2.20e-6; 2-D screw 3.58e-7.
  - "GeoClaw" uz 7.41e-6. This compares against a transcription of the dtopotools formula, not a GeoClaw run.
  - PSD slopes −0.9965 and −1.9423.
- **Published exam numbers.** Every metric, CI, count and coverage figure in `model.yaml` and the card that I checked
  matches `exam.json` (macro-F1 0.845 [0.798, 0.889], Brier 0.2291, the MAEs, 95/108, 55/70, 10/80, 42/42, 53/66, 319 components).
- **Demo.** `demo.py` output matches `tests/golden/gpsquake.txt` on all six rows. The site `examples.json` Python fields
  match to rounding (≤ 4.9e-4).

## Reproduction

```sh
# from the repository root
OPENBLAS_NUM_THREADS=1 python -X utf8 docs/audits/reviews/reviewer-a/gpsquake_v1_0_probe.py
cd site && node --test --experimental-strip-types tests/parity.test.ts   # gpsquake: 18 cases, 3.48e-11
```

Two checks were run ad hoc outside the probe because they need torch or node:

- **PyTorch parity.** `training/gp_torch.PhysicsKernelGPModule` was rebuilt from the shipped weights. Parameter
  round-trip error 5.9e-16. Run with `pack_compressed_bank` on the six examples, it matched `predict_single` (physics
  part) to 6.1e-11 on logits, 1.4e-10 mm on displacement and 4.9e-11 mm on σ. Adding the SVGP head in torch matched the
  full probabilities to 4.0e-12.
- **TypeScript parity.** `net.ts` `predict` was run on 36 extra cases against Python with float32-roundtripped weights:
  epoch shift, E/N swap, shuffled rows, σ ×5, 2 mm noise, pre-truncation and the no-post-data UI corner. Worst relative
  difference 4.3e-10. Six NaN-row cases returned NaN probabilities in TypeScript.

## Not measured

- Anything that needs `work/`: dev and exam windows, the noise pool (1,210 / 206 windows, its coordinates and dates),
  simulated banks, rung files and dev-twin output. That covers seed replay of any rung, the val2 bootstrap noise on the
  r5 margin (+0.0009), per-window exam predictions, ETS recall without the co-located sites, and a held-out dev
  calibration check.
- The first exam pass (N = 257). `exam.py` overwrites `logs/exam.json`, and the file has one commit, so the first-pass
  numbers (macro-F1 0.831, MAE 28.10 mm) exist only as prose. I could not verify that weights and calibration were
  unchanged between passes.
- The Kamchatka coordinate radius (0.0075–0.015° giving the same 11 matches) and the GEOF/GITG glitch sizes. Both need
  NGL `DataHoldings.txt`, `steps.txt` and `.tenv3` files, which were not downloaded.
- Exam selection effect: quiet stations were required to have no entry in `steps.txt` ever. The 12.5 % false-alarm rate
  may be optimistic for typical stations.
- Real Cascadia ETS vertical/horizontal ratios against the simulator's (median 0.82).

## Factually wrong or imprecise published text

1. `site/src/lib/model-families.ts:376` says "none of the 21 dev earthquakes exceeds 150 mm". Three do: AB07 218.4 mm,
   AC28 218.4 mm and AC12 266.9 mm (Simeonof, `splits.json`). The bake-off doc repeats this.
2. `MODEL_CARD.md:51` gives the slow-slip grid as "τ_ramp ∈ {7, 14, 24, 40} d". The code's half-durations are
   {4, 7.5, 13, 22} d (`gpsquake.py:48`, `net.ts:24`). The card's numbers match only a ~1.8τ rise time, which it does not define.
3. `model.yaml` physics checks and the card call the Okada Table 2 figure 3.86e-4 a "max abs error". It is the maximum
   relative error.
4. The simulator ranges in `model.yaml` and the card differ from the code (`simulator.py`, `simbank.py` p2):
   - Mw "5.5–9.0" vs drawn 5.7–8.6, so Mw 8.8 is outside the simulated range;
   - τ_post "[3, 45] d" vs 3–60 d;
   - slow-slip τ "[5, 35] d" vs 4.5–26 d;
   - prior ETS "[−340, −140] d" vs −340..−150 d.
5. `model.yaml` `split.dev`: "zero overlap ... by station, event, and year". This holds by station ID and for event
   classes only. Quiet windows share calendar years (80/80), and two dev ETS sites recur in the exam under other IDs.
6. Card, `model.yaml` and site: "continuous-UTC marginalization cut dev earthquake MAE from 3.07 to 2.52 mm". 3.07 is r2,
   and r5 also changed the training bank, guard and kernel. The like-for-like ablation r4_discrete → r5 is 3.02 → 2.52 mm.
7. Card and `meta_json`: "LOO dev 68 % coverage 71.4 %" is presented as verification. It holds for any data (Finding C).
