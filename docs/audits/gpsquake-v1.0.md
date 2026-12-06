# GPSQuake v1.0 | Epoch tolerance, input guardrails and two shared Cascadia sites

**Cross-checked by two reviewers. Verdict: MINOR HYGIENE.** Model base `74bf84d` (release snapshot `cf9e709`, rung `r8_svgp_cls`). The two passes ran independently, with separate probes; reviewer A did not read reviewer B's report. Neither found a defect in standardization, export, causality, loss or exam scoring, and no published exam number changes. Both found the same four issues. The raw NGL series and the `work/` banks are not in the repository, so the probes used the six packaged exam stations, the committed splits and logs, simulations on synthetic backdrops, and (reviewer B only) NGL's public `DataHoldings.txt` and the Kamchatka Zenodo catalogue. No tenv3 files were downloaded. [Reviewer A report](reviews/reviewer-a/gpsquake-v1.0.md) · [probe](reviews/reviewer-a/gpsquake_v1_0_probe.py) · [Reviewer B report](reviews/reviewer-b/gpsquake-v1.0.md) · [probe](reviews/reviewer-b/gpsquake_v1_0_probe.py)

Intended use: given one station's daily East/North/Up series over [−365, +60] days around a candidate epoch, say whether the ground stepped (earthquake), ramped (slow slip) or did neither, and by how many millimetres. The +60 days make it a retrospective tool.

## 1. The earthquake class needs the epoch within about five days (undocumented limit)

*What failed.* The earthquake hypotheses sit at −3 to +3 days in half-day steps, plus ±5, ±8 and ±12 days with a log prior weight of −6.64 each (0.00112 of the prior; the fitted value sits 5 % from its training bound). The slow-slip grid has onsets from −18 to +18 days with half-durations from 4 days. Training put every simulated earthquake within ±1.5 days of t = 0. A step 7–20 days from the supplied epoch has no well-weighted step hypothesis, and the steepest ramp absorbs it. [Grids](../../models/gpsquake/gpsquake.py#L33) · [Off-centre prior](../../models/gpsquake/gpsquake.py#L563) · [Simulated epoch jitter](../../models/gpsquake/training/simbank.py#L76)

*What changed when tested.*
- J968 (Noto, 84.2 mm): earthquake at P = 1.00 for epoch errors from −5 to +5 days. At ±10 days it is slow slip at P = 1.00, with 16.8–17.1 mm horizontal error instead of 2.0 mm (both reviewers). At −7 days it is already slow slip (B).
- J263 (Noto, 17.9 mm): slow slip at P = 1.00 at ±10 days (both).
- 40 simulated earthquakes (B): recall 0.975 at the true epoch, 0.900 at ±5 days, 0.525 at ±10 days; the share called slow slip rose from 0.025 to 0.475.
- Synthetic 5–30 mm steps 15–20 days off the epoch: slow slip at P = 0.99–1.00 (A).
- The quiet station HSRE stayed seasonal at every shift (P(eq) ≤ 0.01).

*What remains unmeasured.* The exam used catalogue dates for all 108 earthquakes, so it does not test this. Reviewer A notes that 8 of the 10 quiet-station false alarms were slow slip, which fits the same mechanism, but per-window predictions are not logged.

## 2. The public API accepts inputs outside its contract (minor)

*What failed.* `GPSQuake.predict` drops NaN rows but does not check the time span, the presence of a pre-event baseline, post-event coverage, or that the weights file loaded. [Predict](../../models/gpsquake/gpsquake.py#L954) · [Weights fallback](../../models/gpsquake/gpsquake.py#L931)

*What changed when tested.*
- Absolute MJD times: earthquake at P = 1.00 with a (1038, −2683) mm displacement and no warning (B).
- Post-event days only: earthquake at P = 0.998, 70.7 mm horizontal error (B).
- No post-event days (possible on the site with post-event days = 7 and a 15-day gap): seasonal at P = 0.39–0.51 with 338–463 mm bars; J968's 84 mm quake shows as seasonal (A).
- Missing weights file: loads textbook `r1` parameters and notes it only in `meta`; MGRB flips from earthquake to slow slip and its Up moves 55.9 mm (B).
- Empty or all-NaN input raises `IndexError` rather than a clear `ValueError` (both).
- The TypeScript port has no finite-row filter: one NaN row makes every output NaN (both). The site feeds only complete packaged series today.

*What remains unmeasured.* Nothing for the exam, which called the model on complete windows with the weights present.

## 3. Two Cascadia sites recur between dev and exam under different IDs (minor)

*What failed.* Stations were split by ID. [Split](../../models/gpsquake/training/split.py#L312) From the coordinates in `splits.json`, dev `ALBH` shares a monument with exam `AL2H` (0 m) and `ALB4` (18.5 m), and dev `BCNS` sits 7.3 m from exam `PGC5`. These two sites supply 6 of 25 dev and 10 of 70 exam slow-slip windows. `AL2H` and `ALB4` are both exam windows for the 2023-04-16 episode, so one site-episode counts twice. Reviewer A also found that all 80 exam quiet windows share calendar years with a dev quiet window (different stations).

*What changed when tested.* No data days are shared: dev slow-slip episodes are Aug 2010, Aug 2011 and Nov 2014; exam episodes run from Mar 2017 to Apr 2023. Labels come from tremor, not GNSS. Dev was used for the gate, the `p2` slow-slip priors and the error-bar widening, so this is site-level exposure, not sample leakage. All other groups had zero station-ID and zero sub-kilometre overlaps.

*What remains unmeasured.* Slow-slip recall (0.786) without these 10 windows, or without the duplicate one: `exam.json` stores no per-window predictions.

## 4. The leave-one-out coverage check cannot fail (minor, reporting)

*What failed.* `exam.py` sets each widening factor at the 16th of 21 sorted dev z-scores, then checks each held-out score against the 15th of the other 20. [Calibration](../../models/gpsquake/training/exam.py#L71) A score of rank 15 or below always passes and one of rank 16 or above always fails, so the result is 15/21 = 71.4 % for any 21 distinct scores.

*What changed when tested.* Both reviewers drew 2,000 random sets of 21 scores: 15/21 every time. The card presented this 71.4 % as verification. The real coverage numbers reproduce from `exam.json`: pooled 92.5 %, Noto 95.0 % (285/300), Kamchatka 52.6 % (10/19).

## 5. Approximations and text that did not match the code

- **5-day pre-event bins** (called exact in a docstring): against 1-day nodes, all six labels held; Noto horizontal moved ≤ 0.02 mm, class probabilities up to 0.168 (UKU1), Up up to 8.81 mm (MGRB), mostly through the empirical-Bayes noise scale (B).
- **The head and displacement:** the reported displacement is probability-weighted, so switching the head off moved JORD's horizontal by 0.35 mm and UKU1's Up by 0.64 mm (B). UKU1, a 3.3 mm Kamchatka quake, is called slow slip because of an 11 mm Up estimate; with Up set to zero it is seasonal (A).
- **Parameters at bounds:** `gamma_sse_u` at 98 % of its range, `tau_sse_h[2]` at 2 %, `log_eq_off_weight` at 5 % (both).
- **Class-specific simulator details:** near-quake outages appear only in earthquake windows and earlier slow-slip ramps only in slow-slip windows; on real inputs they move P(slow slip) by at most +0.115 (A).
- **Text versus code** (all fixed, see Resolution):

| Item | Was | Code or data |
|---|---|---|
| Simulated magnitude | Mw 5.5–9.0 | U(5.7, 8.6); Kamchatka's 8.8 is outside |
| Afterslip τ_post | [3, 45] d | log-uniform [3, 60] d |
| `p2` slow-slip τ | [5, 35] d | [4.5, 26] d |
| Earlier ETS cycle | t ∈ [−340, −140] d | [−340, −150] d |
| Slow-slip ramp grid | {7, 14, 24, 40} d | half-durations {4, 7.5, 13, 22} d |
| Empirical-Bayes noise window | t ≤ −15 d | t ≤ −25 d (−15 d is the centring median) |
| Okada Table 2 check | "max abs error" 3.86e-4 | maximum relative error |
| UTC marginalization | cut dev MAE 3.07 → 2.52 mm | 3.07 is `r2`; like-for-like `r4_discrete` → `r5` is 3.02 → 2.52 mm |
| Largest dev earthquake | "none exceeds 150 mm" (site, bake-off) | three do: AC12 266.9, AB07 218.4, AC28 218.4 mm |
| `split.dev` | zero overlap by station, event and year | by station ID only; see finding 3 |

## Checks that passed

- **Weights:** 1,278 stored floats, all finite; all 147 displacement-head slots are exactly 0 (both).
- **Parity:** PyTorch vs NumPy 4.0e-12 in probability (A), 3.1e-12 (B); TypeScript vs NumPy 3.48e-11 on the 18 site cases, 4.3e-10 on 36 extra perturbed cases (A), 4.8e-11 (B); float32 browser weights vs release 7.5e-7 (B).
- **Invariances:** row order and a constant offset change nothing (exactly 0). Zero or constant series give seasonal, 0 mm. With y = 0 but each example's own timestamps, gaps and sigmas, all six examples are seasonal (P 0.89–0.91), so timing metadata alone does not carry the label (A). The metadata-like head features move probabilities by ≤ 0.003 (B).
- **Causality:** removing days 0–13 raised JORD's P(eq) from 0.066 to 0.244 with no label change; the observed-fraction feature alone moved probabilities by ≤ 0.0003 (B).
- **Seeds:** same-seed retraining of both trainers on a small synthetic bank is bit-identical (B). Seed replay of the logged rungs needs `work/` banks.
- **Ladder:** all 8 logged keep/reject decisions replay under the stated rule (both). `r5_utc_qp` cleared the +0.01 margin by only +0.0009, and the released chain rests on it; bootstrap noise on `val2` is unmeasured. `r8` passed the false-alarm gate at exactly +1 window.
- **Exam arithmetic:** macro-F1 0.8452, accuracy 0.8527, all-earthquake MAE 2.033 mm and pooled coverage 0.9248 reproduce from `exam.json`; every exam value in `model.yaml` and the card matches the log (both). The demo matches its golden file (A).
- **Kamchatka join:** replaying the coordinate match against today's NGL holdings gives 6, 11, 11, 11 and 12 stations at radii 0.005°–0.02°; all 8 committed stations appear from 0.0075° up, with matching catalogue offsets (B).

## Not measured

- Anything needing `work/` data: `val2` and exam re-runs, seed replay of rungs, noise-pool coordinates and dates.
- Per-window exam output (not logged): finding 3's effect on recall, finding 1's link to quiet false alarms, and the GEOF/GITG share of the 28,236 mm summed quiet false displacement.
- The first exam pass (N = 257): its log was overwritten, so its numbers exist only as prose in the card and notebook.

## Resolution (6 Dec 2026)

| Finding | Real? | Action | Effect on the published exam |
|---|---|---|---|
| 1. Epoch tolerance | Yes | **Documented** in `model.yaml` limits and the card's failure modes, with the numbers above. A wider step grid needs a retrain and waits for the owner. | None (catalogue epochs) |
| 2. Input guardrails | Yes | **Documented** in the card and limits. Code guardrails (refuse absolute times, no pre-event or no post-event data, missing weights; NaN filter in TypeScript) are a follow-up; the audit pass does not change model code. | None |
| 3. Shared Cascadia sites | Yes | **Documented**: `split.dev` in `model.yaml` and the card now say the split is by station ID and name the two sites. A re-score without them needs per-window output and waits for the owner. | Unmeasured (10 of 70 exam slow-slip windows) |
| 4. LOO coverage identity | Yes (reporting) | **Fixed text**: the card no longer presents 71.4 % as evidence. `exam.py` is unchanged. | None |
| 5. Text versus code | Yes (text) | **Fixed** in `model.yaml`, the card, the lab, `site/src/lib/model-families.ts`, the bake-off page and write-up. | None |
