# Air-to-water logistic regression (classical baseline)

- **What:** Mohseni, Stefan & Erickson (1998, Water Resources Research 34, 2685): daily mean water temperature as an
  S-curve of air temperature, Tw = mu + (alpha - mu) / (1 + exp(gamma (beta - Ta))). Ta is the trailing w-day mean
  of ERA5-Land daily mean air temperature; w in {1, 3, 5, 7, 10, 14} days is chosen by least squares.
- **Pooled:** one parameter set for all basins (an "ungauged" regional fit); nothing basin-specific.
- **Bands:** empirical residual quantiles in 4 bins of the prediction.
- **Real labels:** one member per frozen learning-curve subset (k = 10 ... 526 station-years) via
  `tempdata.LabelBudget` (ledger `labels_used.json`). Dev labels: not used.
- **Training:** `fit.py`, about two minutes on one thread.
- **Limits:** no discharge, no snowmelt, no groundwater, no basin attributes: it cannot tell a spring-fed creek from
  a shallow sunny river at the same air temperature. Weekly fits in the paper; daily here.
