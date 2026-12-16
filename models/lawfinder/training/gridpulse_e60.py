"""GridPulse v1.0's inertia reading after 60 s on the GB exam events, for the grid exam's GridPulse row.

exam_grid.py read GridPulse's own exam output (gridpulse/work/logs/exam_gb_predictions.parquet). A fresh checkout has
none, so this rebuilds E_60 from the released numpy weights the way models/gridpulse/training/rescore_gb_labels.py
does (no training, labels unused). Run as its own process: GridPulse's training modules shadow LawFinder's names.

usage: python3 gridpulse_e60.py   -> WORK/results/gridpulse_exam_E60.parquet (event_id, E_60 in GVA s)
"""
import os, sys
from _paths import ROOT, REPO

GP = os.path.join(REPO, "models", "gridpulse", "training")
sys.modules.pop("_paths")   # LawFinder's; GridPulse's common imports its own
sys.path = [GP] + [x for x in sys.path if os.path.abspath(x or ".") != os.path.dirname(os.path.abspath(__file__))]
os.chdir(GP)
import numpy as np
import griddata as gd
import gridpulse_np as GPN
import rescore_gb_labels as RS

ev = gd.events("GB", split="exam").reset_index(drop=True)
df, w = RS.inputs(ev)
mu, _ = GPN.forward(RS.REL, w, np.full(len(w), 60), np.ones(len(w)), np.full(len(w), 50.0), df.demand.values)
df["E_60"] = np.exp(mu[:, 1]) / 1e3
df[["event_id", "E_60"]].to_parquet(f"{ROOT}/results/gridpulse_exam_E60.parquet", index=False)
print(len(df), "events ->", f"{ROOT}/results/gridpulse_exam_E60.parquet")
