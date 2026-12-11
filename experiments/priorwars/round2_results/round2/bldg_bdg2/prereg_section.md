## 11. BuildingDetective (BDG2, monthly)  (`bldg_bdg2`)

BuildingDetective, BDG2 buildings from monthly meter input (112 features; the released 'monthly' network).

Targets = floor area (log10 m2), year built, primary use (12 simulator classes; residential_* read as lodging, as in
the model's own evaluate.eval_bdg2). Dev = the 52 BDG2 dev buildings; exam = the 1,428 BDG2 exam buildings with a usable
2017 year. Sim pool = bank f2 shards 0-59 (the release R9 bank); frozen sim set = shards 900-904.

- Feature table: 112 columns. Dev rows: 52. Exam rows: 1428 (1428 bootstrap units).
- Fitted targets: `logA` (reg), `year` (reg), `use` (multi).
- Scored items (metric): floor area (mape); primary use (acc); year built (mae).
- Headline: mean of floor-area MdAPE (%, negated) and primary-use accuracy (%); year built reported, not in the headline.
- Bootstrap unit: per exam unit; 1428 units.
- Card baselines re-scored beside the arms: none.
- C-dev: yes (ridge / logistic, section 4).
- LC k values: [5, 10, 20, 40].

**Tuning results (dev and frozen simulated set only):**

- P on dev: headline -16.5342. P on the 400 frozen-sim rows: 18.3703.
- G-dev cross-validation inside dev: raw -7.4590; norm -6.8150 -> **norm**.
- C-dev cross-validation inside dev: headline -16.1384.
- G-sim on the frozen simulated set: raw@1024 16.0559; norm@1024 16.0955; norm@2048 17.3905; norm@4096 20.3329; norm@8192 21.1752 -> **norm @ 8192 rows**.

