## 10. BuildingDetective (RECS, annual)  (`bldg_recs`)

BuildingDetective, RECS homes from annual totals (12 features; the released 'annual' network).

Targets = floor area (log10 m2), year built (sim: exact; RECS: midpoint of the survey's range, as the model's own
evaluate.eval_recs), heating group (electric = heat pump or resistance, fuel = fuel or district, none). Dev = the
1,848 RECS dev respondents; exam = the 7,401 RECS exam respondents. Sim pool = bank f2 annual shards 0-59 (R9 bank);
frozen sim set = shards 900-904.

- Feature table: 12 columns. Dev rows: 1848. Exam rows: 7401 (7401 bootstrap units).
- Fitted targets: `logA` (reg), `year` (reg), `heatgrp` (multi).
- Scored items (metric): floor area (mape); heating fuel vs electric (acc); vintage (mae).
- Headline: mean of floor-area MdAPE (%, negated) and heating-group accuracy (%); vintage MAE reported, not in the headline.
- Bootstrap unit: per exam unit; 7401 units.
- Card baselines re-scored beside the arms: none.
- C-dev: yes (ridge / logistic, section 4).
- LC k values: [5, 10, 20, 40, 80, 160, 320, 640, 1280].

**Tuning results (dev and frozen simulated set only):**

- P on dev: headline 26.9982. P on the 400 frozen-sim rows: 27.5215.
- G-dev cross-validation inside dev: raw 31.3521; norm 31.3645 -> **norm**.
- C-dev cross-validation inside dev: headline 30.9072.
- G-sim on the frozen simulated set: raw@1024 25.5942; norm@1024 25.7820; norm@2048 26.4581; norm@4096 26.6372; norm@8192 26.8512 -> **norm @ 8192 rows**.

