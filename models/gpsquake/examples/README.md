# GPSQuake real exam examples

Six held-out real daily GNSS windows drawn by fixed seed (`20261205`) from the
exam split (never used for training or model selection):

| # | ID | Station | Episode | Truth | Source |
|---|---|---|---|---|---|
| 0 | `noto_near_J968` | `J968` | Noto M7.5 (2024-01-01) | Earthquake (84.2 mm horiz) | Zenodo 15479300 (CC BY 4.0) |
| 1 | `noto_mid_J263` | `J263` | Noto M7.5 (2024-01-01) | Earthquake (17.9 mm horiz) | Zenodo 15479300 (CC BY 4.0) |
| 2 | `kamchatka_UKU1` | `UKU1` | Kamchatka M8.8 (2025-07-29) | Earthquake (3.3 mm horiz) | Zenodo 20129865 (CC BY 4.0) |
| 3 | `cascadia_ets_1_JORD` | `JORD` | Cascadia ETS 2019 (2019-11-18) | Slow-slip ETS (PNSN tremor) | PNSN Tremor (Zenodo 24205435) |
| 4 | `cascadia_ets_2_MGRB` | `MGRB` | Cascadia ETS 2019 (2019-11-18) | Slow-slip ETS (PNSN tremor) | PNSN Tremor (Zenodo 24205435) |
| 5 | `seasonal_quiet_HSRE` | `HSRE` | Quiet seasonal (2020-03-07) | Seasonal / noise only (0.0 mm) | NGL step-free quiet station |

Daily ENU time series come from the Nevada Geodetic Laboratory (NGL) IGS20 archive
(Blewitt, Hammond & Kreemer, 2018, *EOS* 99, doi:10.1029/2018EO104623).
Independent coseismic displacement truth comes from CC BY 4.0 Zenodo records
15479300 (Noto 2024) and 20129865 (Kamchatka 2025); Cascadia ETS timing comes from
the PNSN tremor catalog (Zenodo 24205435, CC BY 4.0).
