# Climatology (dumb baseline, harness test arm)

- **What:** the pooled day-of-year mean daily water temperature of the member's real-train labels, smoothed with a
  31-day circular window. The same value for every basin on a given date: it knows the season, nothing else.
- **Inputs used:** day of year only.
- **Bands:** empirical quantiles of the training residuals, in 4 bins of the predicted temperature.
- **Real labels:** one member per frozen learning-curve subset (k = 10 ... 526 station-years); labels read through
  `tempdata.LabelBudget` (ledger `labels_used.json`). Dev labels: not used.
- **Training:** `fit.py`, about a minute on one thread. No ladder.
- **Limits:** ignores weather, discharge and basin; a floor that every arm should beat.
