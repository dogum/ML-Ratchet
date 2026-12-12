# Water-forcing run log

Written by `run_arm.py` (and `analysis.py`): every start, finish and crash, with the git commit, the PREREG.md sha256 and the runner's sha256. "dev" lines are the runner check on the 52 dev basins with exam-window values replaced (no exam number); "exam" lines touch exam rows. Hand-written notes (crash fixes) are marked as such.

- 2026-12-12T04:03:55Z dev E: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 9941dc04e78f (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 7654dc95417fc594
- 2026-12-12T04:08:23Z dev E: CRASH in stage bd: RuntimeError: E bd failed
- 2026-12-12T04:08:58Z dev E: start, stages bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py c82ac53f3e0adce2
- 2026-12-12T04:11:21Z dev E: CRASH in stage bd: RuntimeError: E bd failed
- 2026-12-12T04:11:33Z dev E: start, stages bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 6174464ebddf2865
- 2026-12-12T04:13:48Z dev E: finished; output work/water-forcing-dev/_out/E
- 2026-12-12T04:14:06Z dev D-PT-refit: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 6174464ebddf2865
- 2026-12-12T04:15:46Z dev E check (stop rule 2): FAIL (flowcast_summary, flowcast_per_basin, flowcast_peaks, basindetective_rescore, basindetective_exam_json, basindetective_per_basin, gr4j_calibration, model_yaml); git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:19:00Z dev D-PT-refit: finished; output work/water-forcing-dev/_out/D-PT-refit
- 2026-12-12T04:19:00Z dev N-PT-refit: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:23:21Z dev N-PT-refit: finished; output work/water-forcing-dev/_out/N-PT-refit
- 2026-12-12T04:23:22Z dev D-all-refit: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:28:40Z dev D-all-refit: finished; output work/water-forcing-dev/_out/D-all-refit
- 2026-12-12T04:28:41Z dev D-lvl-refit: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:33:57Z dev D-lvl-refit: finished; output work/water-forcing-dev/_out/D-lvl-refit
- 2026-12-12T04:33:58Z dev D-PT-frozen: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:33:58Z dev N-PT-frozen: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:33:58Z dev D-all-frozen: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:33:58Z dev D-lvl-frozen: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:39:21Z dev D-all-frozen: finished; output work/water-forcing-dev/_out/D-all-frozen
- 2026-12-12T04:39:23Z dev D-PT-frozen: finished; output work/water-forcing-dev/_out/D-PT-frozen
- 2026-12-12T04:39:28Z dev N-PT-frozen: finished; output work/water-forcing-dev/_out/N-PT-frozen
- 2026-12-12T04:39:35Z dev D-lvl-frozen: finished; output work/water-forcing-dev/_out/D-lvl-frozen
- 2026-12-12T04:39:40Z dev analysis: start; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T04:40:08Z dev analysis: finished; FlowCast mixed; BasinDetective mixed
- 2026-12-12T04:40:51Z code freeze (hand-written note): the dev runner check passed (all nine tags and the analysis ran end to end on dev basins with exam-window values replaced; results/dev_runner_check.json). sha256 of run_arm.py (470517cf95e3bf89), analysis.py (65385864f055eb12) and fetch_nwm_main.py (b880e53715313302) appended to results/PREREG_FROZEN.json, with the entry points for reference. No exam row has been touched. Fixes found by the dev check before the freeze: the scikit-learn shim installed before exam_v11.main (exam.py imports scikit-learn at import time); the BD stage resumes at the bootstrap if exam_v11's outputs exist; check-e tolerates missing basins.
- 2026-12-12T04:40:57Z exam E: start, stages setup, coverage, gr4j, flow, peaks, detective, bd, flowcast, collect; git 42e116b163cc (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T05:16:19Z exam E: finished; output experiments/water-forcing/results/E
- 2026-12-12T05:16:25Z exam E check (stop rule 2): FAIL (flowcast_per_basin, basindetective_exam_json, basindetective_per_basin); git 81d6c0f64692 (uncommitted changes); PREREG 872b8ae25c870dca; run_arm.py 470517cf95e3bf89
- 2026-12-12T05:45:00Z stopped after the E check (hand-written note). results/E_check.json says pass = false and is left as the runner wrote it. The three comparisons PREREG section 9.2 names all pass: FlowCast main summary 337/337 numbers at 1e-6; BasinDetective exam_v11_rescore.json 535/535 at 1e-9 relative; 115/115 in-scope model.yaml baseline values at their printed digits. The runner's three stricter extra groups differ: (1) camels_10023000 peak_abs_err_pct_median, written to the collected CSV with 7 significant digits as 1329.247; the work parquet holds 1329.24730213, which rounds to the shipped 1329.2473; (2) Budyko-Fu d_logq and d_rr at camels_01123000 and camels_11274630, 1.2e-7 to 3.6e-6 absolute, and through them the two Budyko-Fu r2 values in exam_v11.json (2.6e-7 and 8.8e-8 relative). Recomputing realfeats.budyko_delta with float64 instead of float32 means moves these values by 3e-8 to 1e-7; the shipped values differ from both, so the cause looks numeric (library version or summation order in BasinDetective's training code, called unchanged), not the runner. No forcing arm has run. No code changed after the freeze. Waiting for the owner to decide whether stop rule 2 is met.
