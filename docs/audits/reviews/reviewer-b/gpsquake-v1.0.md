# GPSQuake v1.0 | Epoch tolerance, input guardrails and one shared Cascadia site

**Reviewer B, first pass. Verdict: MINOR HYGIENE.** Model snapshot `cf9e709`, audit checkout `74bf84d`, released rung `r8_svgp_cls`. Intended use: given one station's daily East/North/Up series over [−365, +60] days around a candidate epoch taken from a catalog, say whether the ground stepped (earthquake), ramped (slow slip) or did neither, and by how many millimetres. The +60 days make this a retrospective tool, not a real-time detector. The raw NGL series are not in the repository, so this pass used the six packaged exam stations, the committed splits and logs, synthetic-backdrop simulations and the public NGL `DataHoldings.txt` and Kamchatka catalog. Nothing in `models/gpsquake` was changed. [Reproduction probe](gpsquake_v1_0_probe.py)

## 1. The earthquake class needs the epoch within about five days

*What failed.* The earthquake hypotheses sit at whole days −3 to +3, plus ±5, ±8 and ±12 with a log prior weight of −6.64 each. The slow-slip grid covers −18 to +18 days. Training placed every simulated earthquake within ±1.5 days of t = 0 and every slow slip within ±14 days. A step that arrives 7 to 10 days from the supplied epoch therefore has no well-weighted step hypothesis, and the steepest ramp absorbs it. [Hypothesis grids](../../../../models/gpsquake/gpsquake.py#L33) · [Off-centre prior](../../../../models/gpsquake/gpsquake.py#L563) · [Simulated epoch jitter](../../../../models/gpsquake/training/simbank.py#L76)

*What changed.* I moved the analyst's epoch and dropped points that fell outside [−365, +60].

| Epoch error | J968 (Noto, 84.2 mm) | J263 (Noto, 17.9 mm) | MGRB (Cascadia ETS) |
|---|---|---|---|
| 0 d | earthquake 1.00, error 2.0 mm | earthquake 1.00, error 0.8 mm | earthquake 1.00 |
| ±3 d | earthquake 1.00, error 2.0 mm | earthquake 1.00, error 0.6–0.8 mm | slow slip 1.00 / earthquake 0.92 |
| −7 d / +7 d | **slow slip 1.00, error 15.9 mm** / earthquake, 5.9 mm | earthquake 0.92 / 1.00 | slow slip 1.00 both |
| ±10 d | **slow slip 1.00, error 16.8 / 17.1 mm** | slow slip 1.00, error 3.6 / 3.4 mm | slow slip 0.90 / earthquake 0.99 |

The quiet station HSRE stayed seasonal at every shift (P(eq) ≤ 0.01). On 40 simulated earthquakes and 40 slow slips (p2 signals, synthetic backdrops), earthquake recall fell from **0.975 at the true epoch to 0.900 at ±5 days and 0.525 at ±10 days**. The share of earthquakes called slow slip rose from 0.025 to 0.475, and median horizontal error rose from 1.62 to 4.03–4.40 mm. Slow-slip recall moved from 0.825 to 0.750–0.825.

*What remains unmeasured.* The exam used exact catalog dates for all 108 earthquakes, so it does not test this tolerance. The card says an epoch must be supplied. It does not say that an error of a week can turn an 84 mm coseismic step into a confident slow slip. Real origin-time uncertainty is under a day, so this matters for users who take epochs from tremor, InSAR or a step detector. Absolute rates on synthetic backdrops are not comparable to `val2`, which uses real backdrops that are not committed. **Undocumented limit.**

## 2. The public API accepts inputs outside its contract without warning

*What failed.* `GPSQuake.predict` drops NaN rows. It does not check the time span, the presence of a pre-event baseline, or that the weights file loaded. [Predict](../../../../models/gpsquake/gpsquake.py#L954) · [Silent fallback](../../../../models/gpsquake/gpsquake.py#L931)

*What changed.* Each line below uses J968's inputs unless stated.
- **Absolute MJD times** instead of days from the epoch gave *earthquake, P = 1.00*, displacement (1038, −2683, −43) mm and no warning. Truth is (−54, 64) mm.
- **Post-event days only** (no t < 0) gave *earthquake, P = 0.998*, horizontal error 70.7 mm against 68% bars of 25.9 / 15.1 mm.
- **Missing weights file** loads textbook `r1` parameters and only notes this in `meta`. MGRB flipped from earthquake to slow slip and its Up estimate moved by 55.9 mm. HSRE's P(slow slip) rose from 0.09 to 0.44. J968's horizontal error doubled from 2.00 to 4.25 mm.
- **Empty or all-NaN input** raises `IndexError` (the message is about array indexing) rather than a clear `ValueError`.
- The **TypeScript port** has no finite-row filter. One NaN position made all 11 outputs NaN, where Python drops the row. The committed browser UI only feeds packaged complete series, so nothing reaches it today. [TS compression](../../../../site/src/instruments/gpsquake/net.ts#L202)

*What remains unmeasured.* The exam called `predict_single` on complete windows with the weights present, so no exam number changes. **Minor hygiene.**

## 3. Two Cascadia sites appear in both dev and exam under different IDs

*What failed.* Cascadia stations were split by station ID. [Station split](../../../../models/gpsquake/training/split.py#L312) Using the coordinates in `splits.json`:
- dev `ALBH` shares a monument with exam `AL2H` (0 m) and exam `ALB4` (18 m);
- dev `BCNS` sits 7 m from exam `PGC5`.

Six of 25 dev ETS windows and 10 of 70 exam ETS windows come from these two sites. `AL2H` and `ALB4` are also both exam windows for the same 2023-04-16 episode. All other groups had zero station-ID and zero sub-kilometre overlaps.

*What changed.* No data days are shared: dev episodes are 2010, 2011 and 2014, and exam episodes run from 2017 to 2023. Labels come from tremor, not GNSS. Dev was used for the gate, for the `p2` slow-slip amplitude priors and for error-bar widening. That is site-level exposure, not sample leakage.

*What remains unmeasured.* `exam.json` stores no per-window predictions and the raw series are not local, so I could not re-score slow-slip recall without these 10 windows (or without the duplicate one). **Minor hygiene.**

## 4. The leave-one-out coverage check cannot fail

*What failed.* `exam.py` fits each widening factor as the 16th of 21 sorted dev z-scores. It then reports leave-one-out coverage using the 15th of the remaining 20. [Calibration](../../../../models/gpsquake/training/exam.py#L71)

*What changed.* On 2,000 random sets of 21 scores where the factor exceeds 1, the check returned exactly 15/21 = 71.4% every time. So the card's "LOO dev 68% coverage 71.4% on each component" restates the rank rule. It is not evidence of calibration. The real per-stratum coverage is already in the card and reproduces from `exam.json`: Noto 95.0% (285/300), Kamchatka 52.6% (10/19, North 1/8). The factors are widen-only (2.65, 1.524, 2.027). [Card claim](../../../../models/gpsquake/MODEL_CARD.md#L65)

*What remains unmeasured.* Nothing further. **Minor hygiene (reporting).**

## 5. Measured approximations and documentation drift

- **5-day pre-event bins.** The docstring calls the bins exact. Compared with 1-day nodes everywhere (same centring and spike guard), all six labels held. Changes measured:
  - Noto horizontal: ≤ 0.02 mm;
  - JORD horizontal: 0.68 mm;
  - class probability: up to 0.168 (UKU1);
  - Up: up to 8.81 mm (MGRB), 4.39 mm (UKU1);
  - sigma: up to 1.40 mm.

  Most of the change comes through the empirical-Bayes noise scale, whose pre-event degrees of freedom change with the node count. [Binning](../../../../models/gpsquake/gpsquake.py#L183)
- **Head and displacement.** The card says the Sparse GP head leaves displacement untouched. That holds for the conditional amplitudes. The reported displacement is still a probability-weighted average, so switching the head off moved JORD's horizontal by 0.354 mm and UKU1's Up by 0.636 mm. [Claim](../../../../models/gpsquake/model.yaml#L58)
- **Card versus code.**

  | Item | Card or `model.yaml` | Code |
  |---|---|---|
  | Empirical-Bayes noise window | t ≤ −15 d | t ≤ −25 d ([line](../../../../models/gpsquake/gpsquake.py#L556)) |
  | Ramp grid | {7, 14, 24, 40} d | {4, 7.5, 13, 22} d |
  | Simulated magnitude | Mw 5.5–9.0 | U(5.7, 8.6) |
  | τ_post | [3, 45] d | [3, 60] d |
  | `p2` τ_sse | [5, 35] d | [4.5, 26] d |

  `widen_mm` is a dimensionless multiplier, so the `_mm` suffix is misleading.
- **Parameters at training bounds.** `tau_sse_h[2]` = 10.32 mm against a floor of 10 (2% into the log range). `gamma_sse_u` = 1.134 against a cap of 1.2 (98%).

## Checks that passed

- **Weights:** 1,278 stored floats, all finite. Sparse GP `x_std` ranges from 0.087 to 3.60. All 147 displacement-head slots are zero.
- **Head inputs:** the metadata-like features (three noise scales, the post-event observed fraction) move any class probability by ≤ 0.003 when replaced by the example median. The largest single-feature effect was 0.097, from the slow-slip amplitude. On four of six examples the inducing kernel is ≤ 0.55, and on two (UKU1, MGRB) it is ≤ 0.032, so the head adds little beyond its bias there.
- **Missing days near the epoch:** removing days 0–13 raised P(eq) for JORD from 0.066 to 0.244 (control gap: 0.066), and no labels changed. Setting the observed-fraction feature alone moved probabilities by ≤ 0.0003. The rise comes from physical ambiguity, not from a gap shortcut.
- **No signal:** zero or constant series gave seasonal, 0.000 mm on 6/6 examples. 120 time-permuted series gave 101 seasonal, 19 earthquake and 0 slow slip. MGRB alone gave 11/20 earthquake, a noisy-station false-alarm mode rather than a shortcut.
- **Formal sigma:** halving, doubling or omitting it changed no label. Probabilities moved by up to 0.176 and horizontal by up to 1.15 mm. Row order had no effect (difference exactly 0).
- **Parity:**
  - Torch training module vs NumPy: 3.1e-12 in probability, 2.4e-10 mm in displacement.
  - TypeScript vs NumPy, 18 cases including shifted epochs: 4.8e-11 relative.
  - Float32 browser weights vs the float64 release: 7.5e-7.
  - Same-seed retraining of both trainers on a small synthetic bank: identical to the bit.
- **Ladder:** all 8 logged decisions replay under the stated rule. `r5_utc_qp` cleared the +0.01 margin by only 0.0009. Bootstrap noise on `val2` is unmeasured because the bank is not committed. `r8` passed the false-alarm gate at exactly +1 window (0.16 vs 0.12).
- **Exam arithmetic:** recomputing from `exam.json` reproduces:
  - macro-F1 0.8452 (13 missed earthquakes: 7 called slow slip, 6 seasonal);
  - accuracy 0.8527;
  - all-earthquake MAE 2.033 mm;
  - pooled coverage 0.9248.

  Every `model.yaml` exam value matches its log after rounding.
- **Kamchatka join:** replaying the coordinate match against today's NGL holdings gave 6, 11, 11, 11 and 12 stations at radii of 0.005° to 0.02°. All 8 committed stations appear from 0.0075° up, and their catalog offsets match.
- **Splits:** zero station-ID overlap across all eight groups. No noise or quiet station has an NGL `steps.txt` entry.
- **Not verified:** the quiet stratum's 28,236 mm summed false displacement could not be tied to the GEOF and GITG glitch sizes, because the per-station predictions are not logged.

Run from the repository root with NumPy, SciPy, PyYAML. PyTorch and Node 22+ are optional. `--catalogs` is optional and points at a folder holding NGL `DataHoldings.txt` and the Kamchatka Zenodo CSV. Runtime is about 70 s.

```sh
OPENBLAS_NUM_THREADS=1 python -X utf8 -B docs/audits/reviews/reviewer-b/gpsquake_v1_0_probe.py --catalogs <dir>
```
