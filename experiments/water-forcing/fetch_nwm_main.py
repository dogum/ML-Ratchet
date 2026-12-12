"""NWM v3.0 retrospective for the main exam window only (water-forcing, 12 Dec 2026).

The frozen plan (PREREG.md, section 12) needs NWM at the CAMELS gauges for WY1990-99: it is a forcing-independent
baseline of rows F2, F6, F9-F15 and F16, and arm E must reproduce its shipped values. The full `nwm` stage of
data/build.py fetches 1980-2023 (about 385,000 range requests, many hours). This wrapper runs the stage's own scripts
unchanged with fetch_nwm.PERIODS cut to 1989-10-01..1999-10-31 (121 months; October 1999 so that build_nwm.py can
close the local-time day of 30 Sep 1999). The files go where the full stage puts them (raw/nwm/chanobs_hourly/
<YYYY-MM>.parquet, proc/nwm/), so a later full stage run only adds the missing months and rebuilds the daily files.

    ML_RATCHET_WATER=<data root> python -I experiments/water-forcing/fetch_nwm_main.py
"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = os.path.join(REPO, 'shared', 'water', 'data', 'scripts')
PERIODS = [('1989-10-01', '1999-10-31')]


def main():
    spec = importlib.util.spec_from_file_location('fetch_nwm', os.path.join(SCRIPTS, 'fetch_nwm.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.PERIODS = PERIODS
    mod.main()
    r = subprocess.run([sys.executable, '-I', os.path.join(SCRIPTS, 'build_nwm.py')], env=dict(os.environ))
    return r.returncode


if __name__ == '__main__':
    sys.exit(main())
