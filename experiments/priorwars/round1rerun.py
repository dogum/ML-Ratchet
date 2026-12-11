"""Prior Wars round 2's control (PW_PROFILE=round1rerun; ROUND2_PREREG.md 7.2): round 1's settings, rerun on the same
rebuilt inputs and the same GPU as round 2, so round 2 can be read against it instead of round 1's published numbers.
Every harness constant stays round 1's (n_estimators 2, R_max(F) contexts, the 1,024-row G-sim context, Amendment A3).
Only two things change, and neither changes a prediction: fits run in the harness process (CUDA cannot be used across a
fork) and the test batch is 4,096 rows (test rows attend only to the context)."""
SETTINGS = dict(
    FORK=False,
    PREDICT_BS=4096,
)
