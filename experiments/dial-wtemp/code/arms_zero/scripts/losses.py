"""S3 domain-alignment losses on the shared learner's hidden states ctx['h'] (B, 730, 64), split by ctx['src'].
CORAL (Sun & Saenko 2016, Deep CORAL): match the first two moments of the hidden-state distribution of sim windows
and unlabelled real windows over the 365 target days of each window (the warm-up half is excluded: it only spins
the state up). Here both moments are matched: mean term = mean_j (mu_s - mu_r)_j^2, covariance term =
mean_jk (C_s - C_r)_jk^2 (= ||C_s - C_r||_F^2 / H^2, Deep CORAL's 1/(4 d^2) up to the constant 4)."""
WARM = 365
REAL = 'real_unlab'


def _stats(z):
    mu = z.mean(0)
    zc = z - mu
    C = zc.T @ zc / max(z.shape[0] - 1, 1)
    return mu, C


def coral_parts(h, src):
    import torch
    m = torch.tensor([s == REAL for s in src])
    if m.sum() == 0 or (~m).sum() == 0:
        z = h.sum() * 0.0
        return z, z
    H = h.shape[-1]
    hs = h[~m][:, WARM:].reshape(-1, H)
    hr = h[m][:, WARM:].reshape(-1, H)
    mus, Cs = _stats(hs)
    mur, Cr = _stats(hr)
    return ((mus - mur) ** 2).mean(), ((Cs - Cr) ** 2).mean()


def make_coral(lam_mean, lam_cov):
    def fn(ctx):
        a, b = coral_parts(ctx['h'], ctx['src'])
        return lam_mean * a + lam_cov * b
    fn.desc = f'CORAL on target-day hidden states: {lam_mean} x mean term + {lam_cov} x covariance term'
    return fn
