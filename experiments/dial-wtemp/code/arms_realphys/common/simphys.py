"""Label-free physics channels on std-bank sims (agent Rb), for the zero-real-label k0 members.

The k0 members train on sims (bank labels tw_obs; no real labels). Their physics channels must be the ones the arm sees
at predict time: physics_shared on the batch (spec_from_batch, default thermal parameters), NOT the bank's tw_p0
(which uses the sim's true hydrology; ARMS_GUIDE section 3). So we run physics_shared on bank batches once and cache.

Sims: std bank indices 0..N-1 (N = 2000; 4,000 steps x 32 windows = 128k windows, so ~64 draws per sim).
Cache: <GROUP>/work/cache/<ps_sha12>/sim_std/phys.npy  float32 (N, T, 5) channels CH, plus done.npy (bool N). Resumable.

usage: python3 simphys.py [N]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_lib as T  # noqa: E402

CH = ['tw_phys', 'te', 'tin', 'logbeta', 'tau_d']
N_SIM = 2000
D = os.path.join(T.CACHE, 'sim_std')


def _channels(b):
    import pandas as pd
    out = T.PS.run(b, None)
    ts = out['ts'].reindex(pd.DatetimeIndex(np.asarray(b['dates']).astype('datetime64[D]')))
    return np.stack([ts['Tw'].values, ts['T_e'].values, ts['T_in'].values,
                     np.log10(np.maximum(ts['beta'].values.astype(float), 1e-6)), ts['tau_d'].values], 1)


def build(n=N_SIM):
    import banks
    B = banks.Bank('std')
    os.makedirs(D, exist_ok=True)
    pp, dp = os.path.join(D, 'phys.npy'), os.path.join(D, 'done.npy')
    if not os.path.exists(pp):
        np.lib.format.open_memmap(pp, mode='w+', dtype=np.float32, shape=(n, B.T, len(CH))).flush()
        np.save(dp, np.zeros(n, bool))
    P = np.load(pp, mmap_mode='r+')
    done = np.load(dp)
    t0 = time.process_time()
    for i in range(n):
        if done[i]:
            continue
        b = B.batch(i)
        assert len(b['dates']) == B.T, (len(b['dates']), B.T)
        P[i] = _channels(b).astype(np.float32)
        done[i] = True
        if i % 100 == 99 or i == n - 1:
            P.flush()
            np.save(dp + '.tmp.npy', done)
            os.replace(dp + '.tmp.npy', dp)
            print(f'{i + 1}/{n} cpu {time.process_time() - t0:.0f}s', flush=True)
    P.flush()
    return P


_P = {}


def load():
    if 'P' not in _P:
        done = np.load(os.path.join(D, 'done.npy'))
        assert done.all(), f'sim physics cache incomplete: {done.sum()}/{len(done)}'
        _P['P'] = np.load(os.path.join(D, 'phys.npy'), mmap_mode='r')
    return _P['P']


def extras_fn(names):
    """BankSource extras_fn(bank, i) -> (T, k) physics_shared channels (names as in the arm: tw_phys/tw_cal -> tw_phys)."""
    from rp import PS_NAME
    j = [CH.index(PS_NAME[n]) for n in names]

    def fn(bank, i):
        return np.asarray(load()[i][:, j], np.float64)
    return fn


def r3_aux_fn(bank, i):
    """R3 aux (T, 3) on a sim, the same formula as train_lib.r3_aux on a real batch."""
    p = np.asarray(load()[i], np.float64)
    ch = {c: p[:, k] for k, c in enumerate(CH)}
    q = np.asarray(bank.X[i, :, bank_q_index()], np.float64)
    return T.r3_aux_from(ch, q)


def bank_q_index():
    import banks
    return banks.XCH.index('q_mm')


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_SIM
    build(n)
