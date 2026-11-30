# arms_reallearn compute log (agent Ra: R4, R5)

Single-thread CPU (process time), one thread per job, `nice`, 2 shared cores. Training CPU is the learner's
own counter (`train_cpu_h`, carried across `.resume`); steps lost between the last 250-step resume save and a
container kill (04:12, 07:15) were redone and are counted once; the killed partial CPU is not counted (at most
~0.01 h per job per restart).

## R4 `r4_pretrain_finetune`

| item | members | CPU-h |
|---|---|---|
| train, rung candidate r4_r0 | kall | 0.126 |
| eval (dev gate + 600-sim val), r4_r0 | | 0.006 |
| train, rung candidate r4_r1 | kall | 0.133 |
| eval (dev gate + 600-sim val), r4_r1 | | 0.003 |
| train, rung candidate r4_r2 | kall | 0.070 |
| eval (dev gate + 600-sim val), r4_r2 | | 0.005 |
| train, final folder (14 members; kall = screened candidate checkpoint, k0 = pretrained copy, 0 CPU) | k0010_r0 0.138, k0010_r1 0.127, k0010_r2 0.133, k0010_r3 0.132, k0010_r4 0.131, k0030_r0 0.130, k0030_r1 0.123, k0030_r2 0.120, k0030_r3 0.121, k0100_r0 0.126, k0100_r1 0.128, k0100_r2 0.134, k0300_r0 0.134, k0300_r1 0.129 | 1.806 |
| eval final (dev gate, all 16 members + 600-sim val of k0, kall) | | 0.009 |
| eval partial (early look: dev gate, k0010_r0..r3) | | 0.001 |
| register.py (audit + smoke + determinism) | | 0.002 |
| (ratchet.json `train_cpu_hours`: training only, candidates + final) | | 2.134 |
| **total R4** | | **2.160** |

## R5 `r5_blackbox`

| item | members | CPU-h |
|---|---|---|
| train, rung candidate r5_r0 | kall | 0.127 |
| eval (dev gate + 600-sim val), r5_r0 | | 0.006 |
| train, rung candidate r5_r1 | kall | 0.131 |
| eval (dev gate + 600-sim val), r5_r1 | | 0.003 |
| train, rung candidate r5_r2 | kall | 0.136 |
| eval (dev gate + 600-sim val), r5_r2 | | 0.006 |
| train, final folder (14 members; kall = screened candidate checkpoint, k0 = untrained init, 0 CPU) | k0010_r0 0.134, k0010_r1 0.126, k0010_r2 0.132, k0010_r3 0.130, k0010_r4 0.129, k0030_r0 0.130, k0030_r1 0.118, k0030_r2 0.119, k0030_r3 0.122, k0100_r0 0.126, k0100_r1 0.129, k0100_r2 0.135, k0300_r0 0.132, k0300_r1 0.127 | 1.790 |
| eval final (dev gate, all 16 members + 600-sim val of k0, kall) | | 0.008 |
| eval partial (early look: dev gate, k0010_r0..r3) | | 0.001 |
| register.py (audit + smoke + determinism) | | 0.001 |
| (ratchet.json `train_cpu_hours`: training only, candidates + final) | | 2.183 |
| **total R5** | | **2.209** |

**Both arms: 4.37 CPU-h** (the shared S1 pretraining R4 starts from, 0.119 CPU-h in Phase 2a, is not included).
