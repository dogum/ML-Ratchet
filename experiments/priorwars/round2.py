"""Prior Wars round 2 settings (PW_PROFILE=round2). The reasons and the rules are in ROUND2.md.

Round 1 (18-19 Nov 2026) ran TabPFN-v2 on one CPU core under a 2 GiB cap, and its write-up says to read every TabPFN
arm as a lower bound. Round 2 lifts only the limits that the CPU and the memory cap set. Everything else is round 1's:
the weights (TabPFN-v2, open), the arms, the adapters, the exam rows, the tuning rules, the metrics, the bootstrap.

These values were fixed on 7 Dec 2026, before any round-2 fit, from the hardware and from TabPFN-v2's published size
(10,000 rows), not from any score. harness.py reads SETTINGS into its module constants when PW_PROFILE=round2.
"""
SETTINGS = dict(
    N_EST=8,                     # was 2 ("CPU budget")
    ROW_CAP=10_000,              # was R_max(F) = 1,024 to 2,560 rows, from the 2 GiB cap. 10,000 is TabPFN-v2's stated size
    SIMDEV_MAX=10_000,           # G-sim+dev total rows (was 2,560, then R_max(F + 1))
    SIMDEV_SIM_MAX=8192,         # simulated rows in G-sim+dev: G-sim's chosen context, at most this (was 1,024)
    CTX_LADDER=[1024, 2048, 4096, 8192],   # G-sim context (was 1,024 only; Amendment A3 dropped 2,048 for CPU cost)
    LC_KS_ALL=(5, 10, 20, 40, 80, 160, 320, 640, 1280),   # two more learning-curve points, for the larger dev sets
    PREDICT_BS=4096,             # test rows per batch (memory only; halves on an out-of-memory error)
    FORK=False,                  # fits run in the harness process: CUDA cannot be used across a fork
)
