"""A box search for periodic dips (box least squares, Kovacs et al. 2002), batched over trial periods.

TransitNet vets a dip once someone has found it: it needs a period, an epoch and a duration. This is the finding step.
For each trial period the light curve is folded and binned, and every box of a few widths and every start bin is tried.
The score of a box holding n of the N points, whose mean-subtracted flux sums to s, is

    snr = -s / (sigma * sqrt(n * (1 - n / N)))        (dips only: s < 0)

which is the depth of the box divided by its standard error for white noise of scatter sigma.

One code path runs on numpy or on torch (CPU or CUDA): pass device=None for numpy, 'cuda' or 'cpu' for torch. The work
is periods x points, about 2 x 10^8 for one TESS sector (10,000 periods, 18,000 points): seconds per star in numpy,
which is what makes a whole sector (about 20,000 stars) a GPU job. numpy only unless a device is asked for.
"""
import numpy as np

WIDTHS = (1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 45)     # box widths in bins: 0.33 % to 15 % of the period at 300 bins
NB = 300


def period_grid(span, pmin=0.5, pmax=None, q_ref=0.01, oversample=2.0):
    """Trial periods (days), uniform in frequency. The step keeps a box of q_ref of the period from smearing by more
    than 1 / oversample of its width across the whole span. pmax defaults to span / 2 (two transits)."""
    pmax = pmax or span / 2
    df = q_ref / (oversample * span)
    return 1.0 / np.arange(1.0 / pmax, 1.0 / pmin, df)[::-1]


def robust_sigma(y):
    return 1.4826 * float(np.median(np.abs(y - np.median(y))))


def search(t, f, periods, device=None, nb=NB, widths=WIDTHS, min_pts=5, chunk_cells=3e7):
    """t (days), f (flux, flattened to about 1), periods (days) -> dict of arrays, one value per period:
        snr       the best box's signal-to-noise
        t0        its centre, as a time inside the first period after t.min()
        dur       its width (days)
        depth     its depth (out-of-box mean minus in-box mean)
    The whole light curve is treated as one series; flatten it first (sweep.flatten)."""
    t = np.asarray(t, np.float64)
    y = np.asarray(f, np.float64)
    y = y - y.mean()
    sigma = robust_sigma(y)
    N = len(t)
    tref = float(t.min())
    out = {k: np.empty(len(periods)) for k in ('snr', 't0', 'dur', 'depth')}
    if device is None:
        xp, kw, T, Y = np, {}, t - tref, y
        cat = lambda a, b: np.concatenate([a, b], 1)
        cumsum = lambda a: np.cumsum(a, 1)
        maxarg = lambda a: (a.max(1), a.argmax(1))
        host = lambda a: a
    else:
        import torch
        xp, kw = torch, dict(dtype=torch.float64, device=device)
        T, Y = torch.as_tensor(t - tref, **kw), torch.as_tensor(y, **kw)
        cat = lambda a, b: torch.cat([a, b], 1)
        cumsum = lambda a: torch.cumsum(a, 1)
        maxarg = lambda a: tuple(a.max(1))
        host = lambda a: a.cpu().numpy()
    wmax = max(widths)
    K = max(1, int(chunk_cells // N))
    for i0 in range(0, len(periods), K):
        P = periods[i0:i0 + K]
        k = len(P)
        Pt = P[:, None] if device is None else torch.as_tensor(P, **kw)[:, None]
        ph = T[None, :] / Pt
        b = xp.floor((ph - xp.floor(ph)) * nb)
        b = (b.astype(np.int64) if device is None else b.long()).clip(0, nb - 1)
        row = (np.arange(k)[:, None] if device is None else torch.arange(k, device=device)[:, None]) * nb
        flat = (b + row).reshape(-1)
        Yk = (np.broadcast_to(Y, (k, N)) if device is None else Y.expand(k, N)).reshape(-1)
        s = xp.bincount(flat, weights=Yk, minlength=k * nb).reshape(k, nb)
        c = xp.bincount(flat, minlength=k * nb).reshape(k, nb)
        c = c.astype(np.float64) if device is None else c.double()
        z = np.zeros((k, 1)) if device is None else torch.zeros((k, 1), **kw)
        S = cumsum(cat(z, cat(s, s[:, :wmax])))            # wrap-around: a box may straddle phase 0
        C = cumsum(cat(z, cat(c, c[:, :wmax])))
        best = None
        for w in widths:
            sw = S[:, w:w + nb] - S[:, :nb]
            nw = C[:, w:w + nb] - C[:, :nb]
            ok = (nw >= min_pts) & (nw <= 0.5 * N) & (sw < 0)
            den = xp.sqrt((nw * (1 - nw / N)).clip(1e-9))
            sn = xp.where(ok, -sw / den, xp.zeros_like(sw)) / sigma
            m, a = maxarg(sn)
            n_at = nw[np.arange(k), a] if device is None else nw.gather(1, a[:, None])[:, 0]
            s_at = sw[np.arange(k), a] if device is None else sw.gather(1, a[:, None])[:, 0]
            cand = (m, a, xp.zeros_like(m) + w, n_at, s_at)
            if best is None:
                best = cand
            else:
                up = m > best[0]
                best = tuple(xp.where(up, x, y_) for x, y_ in zip(cand, best))
        m, a, w, n_at, s_at = (host(x) for x in best)
        sl = slice(i0, i0 + k)
        out['snr'][sl] = m
        out['t0'][sl] = tref + (a + 0.5 * w) / nb * P
        out['dur'][sl] = w / nb * P
        with np.errstate(divide='ignore', invalid='ignore'):
            out['depth'][sl] = np.where(n_at > 0, -s_at * N / (n_at * (N - n_at)), 0.0)
    return out


def peak(res, periods):
    """The strongest period, with the detection efficiency of its peak: (snr - median) / robust scatter of the spectrum."""
    j = int(np.argmax(res['snr']))
    sde = (res['snr'][j] - np.median(res['snr'])) / max(robust_sigma(res['snr']), 1e-9)
    return dict(period=float(periods[j]), t0=float(res['t0'][j]), dur=float(res['dur'][j]), depth=float(res['depth'][j]),
                snr=float(res['snr'][j]), sde=float(sde))
