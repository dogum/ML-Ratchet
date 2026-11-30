"""Agent Z rung recipes (one change per rung, judged in order against the incumbent; ARMS_GUIDE.md section 6).
Each 'build' returns (sources, hooks); hooks may hold 'extra_loss' (passed to learner.train) and 'note'."""
import os
import learner as L

PRE = '/home/claude/wtemp/arms_common/pretrained/s1_r0_seed0.npz'


def _zbank(name):
    import zbanks
    return zbanks.ZBank(name)


def _s3(lam_mean, lam_cov, w_real=0.25):
    import unlab, losses
    fn = losses.make_coral(lam_mean, lam_cov)
    return ([(L.BankSource('std'), 1 - w_real), (unlab.pool_source(), w_real)],
            {'extra_loss': fn, 'note': f'S3: std bank {1 - w_real:.2f} + unlabelled real inputs {w_real:.2f} of the 32 '
                                        f'windows; {fn.desc}'})


RECIPES = {
    ('s1', 'r0'): {'note': 'S1 base recipe: std bank, seed 0 = arms_common/pretrained/s1_r0_seed0 (Phase 2a sanity run)',
                   'copy_npz': PRE},
    ('s1', 'r1'): {'note': 'S1 r1: bank with the dev-calibrated thermal prior (devp; same seeds, X identical to std)',
                   'build': lambda: ([(L.BankSource(_zbank('devp')), 1.0)], {'note': 'S1 r1: devp bank'})},
    ('s1', 'r2'): {'note': 'S1 r2: sources devp 0.5 + std 0.5 (16 + 16 windows per step); else as r1',
                   'build': lambda: ([(L.BankSource(_zbank('devp')), 0.5), (L.BankSource('std'), 0.5)],
                                     {'note': 'S1 r2: devp 0.5 + std 0.5'})},
    ('s2', 'r0'): {'note': 'S2 base: wide bank (thermal prior x2), else the S1 recipe',
                   'build': lambda: ([(L.BankSource('wide'), 1.0)], {})},
    ('s2', 'r1'): {'note': 'S2 r1: sources std 0.5 + wide 0.5 (16 + 16 windows per step)',
                   'build': lambda: ([(L.BankSource('std'), 0.5), (L.BankSource('wide'), 0.5)], {})},
    ('s2', 'r2'): {'note': 'S2 r2 (on r0; r1 rejected): devpw bank = dev-calibrated thermal prior stretched x2 '
                           '(same seeds, X identical to std) in place of the wide bank (std prior x2)',
                   'build': lambda: ([(L.BankSource(_zbank('devpw')), 1.0)], {'note': 'S2 r2: devpw bank'})},
    ('s3', 'r0'): {'note': 'S3 base: std 24 + unlabelled real 8 windows/step, CORAL lam_mean 10, lam_cov 300',
                   'build': lambda: _s3(10.0, 300.0)},
    ('s3', 'r1'): {'note': 'S3 r1: CORAL weights x10 (lam_mean 100, lam_cov 3000); else as r0',
                   'build': lambda: _s3(100.0, 3000.0)},
    ('s3', 'r2'): {'note': 'S3 r2 (on r0; r1 rejected at -0.090 degC): CORAL weights x100 (lam_mean 1000, lam_cov 30000); '
                           'else as r0',
                   'build': lambda: _s3(1000.0, 30000.0)},
}
