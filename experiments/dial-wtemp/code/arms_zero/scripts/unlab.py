"""S3's unlabelled real input pool: forcing + discharge of the free-forcing basins (466 CAMELS-US basins allowed for
simulation training; includes the 66 real-train and 10 dev basins), dates <= 2015-09-30, NO water temperature.
One window per basin: 1 warm-up year + 6 target water years, start water year drawn with default_rng([20261128, 33])
from WY1996..WY2010 (target ends at 2015-09-29 at the latest, so the batch's extra row is <= 2015-09-30)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/claude/wtemp/harness')
import bake  # noqa
import tempdata as td  # noqa
import learner as L  # noqa

SEED = [20261128, 33]
NY = 6


def pool_batches(log=print):
    gids = sorted(bake.free_forcing_basins())
    rng = np.random.default_rng(SEED)
    out = []
    for g in gids:
        wy = int(rng.integers(1996, 2011))                    # first target water year
        s0 = pd.Timestamp(f'{wy - 1}-10-01')
        s1 = pd.Timestamp(f'{wy + NY - 1}-09-30')
        if s1 >= pd.Timestamp('2015-09-30'):
            s1 = pd.Timestamp('2015-09-29')
        f0 = s0 - pd.Timedelta(days=365)
        try:
            f = td.forcing(g, str(f0.date()), str((s1 + pd.Timedelta(days=1)).date()))
            q = td.discharge(g, str(f0.date()), str((s1 + pd.Timedelta(days=1)).date()))
            b = bake.make_batch(f, q[['Q_mm', 'Q_cms']], td.spec(g), s0, s1, uid=f'unlab:{g}', source='real',
                                period='unlab')
        except Exception as e:  # noqa: BLE001
            log(f'skip {g}: {type(e).__name__} {str(e)[:80]}')
            continue
        out.append(b)
    log(f'unlabelled real pool: {len(out)} basins')
    return out


def pool_source(log=print):
    return L.BatchSource([{'batch': b, 'y': None} for b in pool_batches(log)], name='real_unlab')
