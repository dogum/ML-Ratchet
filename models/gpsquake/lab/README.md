# GPSQuake offline lab

Open `index.html` in a browser. It contains the released weights, the six real exam stations, embedded fonts, and the exam, ladder and bake-off tables. Pick a station; add noise, cut the record after the event, drop days, or inject a one-day glitch. The Gaussian process reruns locally.

The site uses the same numerical and UI source in `site/src/instruments/gpsquake/`. Rebuild the packs with `python models/gpsquake/web/export_instrument.py`, then run `node models/gpsquake/web/build_lab.mjs` with the site's npm dependencies installed. The tables are filled from `training/logs/exam.json`, `model.yaml`, `ratchet.yaml` and `experiments/gpsquake-compare/results/exam_results.json`.
