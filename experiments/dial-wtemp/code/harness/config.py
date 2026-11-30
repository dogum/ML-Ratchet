"""Water Temperature Dial harness: paths, windows and constants (single source of truth for every harness script).
Importing it sets the one-thread environment and puts /home/claude/wtemp on sys.path (for tempdata)."""
import os
import sys

HARNESS = os.path.dirname(os.path.abspath(__file__))
WTEMP = os.path.dirname(HARNESS)                       # code/ (cloud: /home/claude/wtemp)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(WTEMP)))   # repository root (imported 29 Nov 2026)
for k, v in (('ML_RATCHET_WATER', os.path.join(REPO, 'shared', 'water')),   # cloud: /home/claude/water ('OMP_NUM_THREADS', '1'), ('MKL_NUM_THREADS', '1'),
             ('OPENBLAS_NUM_THREADS', '1'), ('NUMBA_NUM_THREADS', '1'),
             ('NUMBA_CACHE_DIR', os.path.join(HARNESS, '.numba')), ('PYTHONDONTWRITEBYTECODE', '1')):
    os.environ.setdefault(k, v)
sys.dont_write_bytecode = True
if WTEMP not in sys.path:
    sys.path.insert(0, WTEMP)
import tempdata as td  # noqa: E402

RESULTS = (os.path.join(HARNESS, 'results') if os.path.isdir(os.path.join(HARNESS, 'results'))
           else os.path.join(os.path.dirname(WTEMP), 'results'))   # repo: experiments/dial-wtemp/results
REGISTRY = os.path.join(HARNESS, 'registry')
LOGS = os.path.join(HARNESS, 'logs')
ARMS_GLOB = [os.path.join(WTEMP, 'arms_*', '*'), os.path.join(WTEMP, 'arms_*', '*', '*'),
             os.path.join(HARNESS, 'arms_ref', '*')]

# ------------------------------------------------------------------ windows
TRAIN, EXAM, WARM = td.TRAIN, td.EXAM, td.WARM
# period -> (window, which basins). 'region' spans every year with forcing and labels (the region is never seen).
PERIODS = {
    'dev': (td.TRAIN, 'dev'),                 # dev gate: dev basins, train years
    'main': (td.EXAM, 'exam'),                # main exam: held-out basins x exam years
    'temporal': (td.EXAM, 'real_train'),      # temporal exam: real-train basins x exam years
    'region': (('1980-10-01', td.EXAM[1]), 'region'),   # region-shift exam: held-out HUC2 basins, all years
}
EXAM_PERIODS = ('main', 'temporal', 'region')
LEADS = (1, 3, 7)                             # gauged track (observed water temperature up to day t - lead)
MIN_OBS_DAYS = 100                            # a basin-period is scored when it has >= 100 labelled days
MIN_EXT_DAYS = 5                              # ... and an extremes subset when it has >= 5 labelled extreme days

# ------------------------------------------------------------------ inputs / outputs
DYN = td.DYN
# the 11 WaterSim-spec attributes (same as the River Bake-off, so StreamHeat sims and real basins match) and the
# 18-value static vector (attributes transformed + 7 climate indices of the batch's own forcing; FlowCast's recipe)
ATTR_NAMES = ['area_km2', 'elev_mean_m', 'elev_range_m', 'slope_mkm', 'forest_frac', 'soil_porosity', 'ksat_cmh',
              'carbonate_frac', 'reservoir_storage_frac', 'irrigation_frac', 'urban_frac']
STATIC_NAMES = ['log_area', 'elev_mean_km', 'elev_range_km', 'log_slope_mkm', 'forest_frac', 'soil_porosity',
                'log_ksat_cmh', 'carbonate_frac', 'reservoir_frac', 'irrigation_frac', 'urban_frac',
                'log_p_mean', 'pet_mean', 'log_aridity', 'frac_snow', 'hp_freq', 'lp_freq', 't_mean_c']
QKEYS = ['q05', 'q25', 'q50', 'q75', 'q95']
QLEVELS = [0.05, 0.25, 0.50, 0.75, 0.95]
OUT_KEYS = ['mean'] + QKEYS
CLASSES = ['snow', 'arid', 'humid', 'regulated', 'large']

SEED = 20261127                               # split / curve / bootstrap seed (the Dial's start date)
NBOOT = 10000
REFS_UNGAUGED = ['clim_pooled', 'logistic_pooled', 'a2s_pooled']
REFS_OWN = ['clim_own', 'logistic_own', 'a2s_own']          # temporal board only (the basin's own train years)
REFS_GAUGED = ['persistence']
