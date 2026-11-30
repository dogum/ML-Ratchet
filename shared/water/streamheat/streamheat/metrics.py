"""Scores for daily water temperature (NaNs in obs are skipped)."""
import numpy as np


def _pair(sim, obs):
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    ok = np.isfinite(sim) & np.isfinite(obs)
    return sim[ok], obs[ok]


def rmse(sim, obs):
    s, o = _pair(sim, obs)
    return float(np.sqrt(np.mean((s - o) ** 2))) if len(o) else np.nan


def bias(sim, obs):
    s, o = _pair(sim, obs)
    return float(np.mean(s - o)) if len(o) else np.nan


def nse(sim, obs):
    s, o = _pair(sim, obs)
    return float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)) if len(o) > 1 else np.nan


def kge(sim, obs):
    s, o = _pair(sim, obs)
    if len(o) < 2:
        return np.nan
    r = np.corrcoef(s, o)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def all_metrics(sim, obs):
    s, o = _pair(sim, obs)
    return {'rmse': rmse(s, o), 'nse': nse(s, o), 'kge': kge(s, o), 'bias': bias(s, o), 'n': int(len(o)),
            'mae': float(np.mean(np.abs(s - o))) if len(o) else np.nan}
