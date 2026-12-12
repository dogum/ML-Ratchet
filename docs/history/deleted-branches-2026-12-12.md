# Merged branches approved for deletion on 12 Dec 2026

The owner asked to delete the remote branches already merged into `main`, keeping the five most recent merged ones,
the unmerged ones and `main`. The cloud session that prepared this list could push only to its own branch (GitHub
answered 403), so the deletion is run from the owner's machine, in a clone that has this file (`main` once this
branch is merged, or `claude/hopeful-keller-e2x7ot` before):

```bash
git fetch origin
sed -n 's/^| [0-9-]* | `\([^`]*\)`.*/\1/p' docs/history/deleted-branches-2026-12-12.md | xargs git push origin --delete
```

Every branch below was merged (its tip is an ancestor of `main`) and has a pull request,
so its commits are in `main` and GitHub can restore it from the pull request page ("Restore branch").
To recreate one by hand: `git push origin <tip>:refs/heads/<branch>`.

Kept: `main`; unmerged `blink`, `codex/roomsense`, `claude/signalpilot-795798` (PR #41), `claude/hopeful-keller-e2x7ot`;
the five most recent merged: `claude/gpu-priorwars-r2-transit-sweep`, `claude/project-thread-s3bzon`,
`claude/project-thread-rhi89t`, `cursor/gpsquake-8e53`, `claude/gpsquake-lab-audit`.

| Last commit | Branch | Tip | Pull request |
|---|---|---|---|
| 2026-11-29 | `claude/wtemp-dial` | `e1c6fe514a23a68229decd1fd2427b085743225b` | #36 |
| 2026-11-27 | `feat/bridgesense` | `af93d4e1857d15700ce9f44960c48860eabe0f7b` | #14 |
| 2026-11-27 | `claude/site-observatory` | `c735bad814e1d69972ccb284bd8468ac809c4012` | #35 |
| 2026-11-27 | `claude/lawfinder-road-sign-gate` | `a22e69d062ac593e444e7d6d9407773baccbe682` | #34 |
| 2026-11-27 | `claude/imports-treetwin-roomsense` | `f299ed647ee400f1e83582359db3dd3fbcbab7fe` | #21 |
| 2026-11-27 | `claude/demandcast-per-output-gate` | `9ec5a3c9c2e1aa387f20ac634c684ef3009639ab` | #33 |
| 2026-11-27 | `claude/audit-water` | `f4cc32d369e31353ff1966b08b132b34f64dff57` | #25 |
| 2026-11-27 | `claude/audit-vehicle` | `e30f8bb082d1718ad2f2a431169ea76574571443` | #22 |
| 2026-11-27 | `claude/audit-science` | `ea231aef5d85b8013b257002a3aa0fbd4050bc93` | #27 |
| 2026-11-27 | `claude/audit-grid` | `9f958c1b2e73223c85f7c468edd213a17ec490af` | #23 |
| 2026-11-27 | `claude/audit-fu-waterfire-0d3a75` | `a28126ae32247efd5ef659b2c9a0d6ee1866e139` | #32 |
| 2026-11-27 | `claude/audit-fu-vehicle-80e158` | `5e04e6369156c2b10be284dfa44ac6b38710ae56` | #29 |
| 2026-11-27 | `claude/audit-fu-science-c2c8fc` | `529f3c3100ead5614d86ea3a187bb63d35a61785` | #31 |
| 2026-11-27 | `claude/audit-fu-grid-d1c7e6` | `327fd5858e0e1b133ef0ce34bbf871ce61682d2d` | #30 |
| 2026-11-27 | `claude/audit-fu-building-07a501` | `b92d00000bf62b17bdc1c1a531842be440cc5f2a` | #28 |
| 2026-11-27 | `claude/audit-fire` | `1c6685612db77b59f23b65a56a0e8ffeaad2c645` | #26 |
| 2026-11-27 | `claude/audit-building` | `78871ae0d68a779f3da9495e43ba513afff19463` | #24 |
| 2026-11-26 | `docs/ml-audit` | `5a3bedfc9c430ee2358ef8067f9198840dbb3ae7` | #20 |
| 2026-11-25 | `feat/treetwin` | `bca1827f7a431dadc72b324b2962bd614fa1733d` | #19 |
| 2026-11-25 | `claude/bakeoff-vehicle-supp` | `a1021d1a872afa18eab3300255bc7b63fae86ea5` | #16 |
| 2026-11-25 | `claude/bakeoff-vehicle-round2` | `d950c0aa05c5b5fccd4ff0b488c50406fc867a60` | #18 |
| 2026-11-25 | `claude/bakeoff-river-round2` | `d010bb8c66b03ef830753a27329ec6d59483d23e` | #17 |
| 2026-11-24 | `claude/bakeoffs-import` | `b4820ecc8ae4043d6acb7fbaf6d3969d2faaadb0` | #15 |
| 2026-11-22 | `claude/firepilot-p2-gate-exam` | `ce8d7ad1e61fbe106b06bb7aec0560b164dad862` | #12 |
| 2026-11-22 | `claude/fire-rescore` | `dcb1b82a1518ba92e7ba92a3b5a9887da0ac24eb` | #9 |
| 2026-11-22 | `claude/fire-rebuild` | `0459e911f80cae49857b3d7257bb61515d1545e5` | #8 |
| 2026-11-22 | `claude/fire-physics-p2` | `238ea61b99099dc0205ebec4cdd6c6046b8c280b` | #10 |
| 2026-11-22 | `claude/fire-p2-rescore` | `29e5f484424fad4553ef5b9b2eb47bda5396ed01` | #11 |
| 2026-11-22 | `claude/bbatch-import-f81034` | `ba8081fe9cc9dcdebe8ffb10ade1235d564a5343` | #13 |
| 2026-11-21 | `claude/wildfire-import` | `8a14f1f52708fceb3d242c7bb9e0c39895047c64` | #7 |
| 2026-11-18 | `claude/watershed-import-c7f0d8` | `6bd134992b1d6169069fae13d77d9ec5a37d53d6` | #6 |
| 2026-11-17 | `cursor/wakenet-model-a3e8` | `3bdcd90c47143efb3379dfc0233e94558fee7433` | #2 |
| 2026-11-17 | `codex/stormnet` | `1d48a2c7d36fac3037446500fcd7f3ab8ef31673` | #4 |
| 2026-11-17 | `claude/building-round2` | `16bfa8015359ee1432c79ba28ffca99780ec76db` | #5 |
| 2026-11-17 | `claude/building-project-084426` | `eb19a6576c530e885d15c4cf66b3f9fd92836b33` | #3 |
| 2026-11-16 | `claude/admiring-faraday-76imog` | `3ee948214de22499b378db8b2c5814d19c3e84df` | #1 |
