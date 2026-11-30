"""Tests of the shared learner's hooks and data paths (short runs; not the fixed budget). Writes only under
arms_common/work/tests/. usage: python3 tests/test_learner.py  -> work/tests/test_learner.json"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, '/home/claude/wtemp/harness')
import numpy as np  # noqa: E402
import learner as L  # noqa: E402
import banks  # noqa: E402

OUT = os.path.join(HERE, 'work', 'tests')
R = {}


def cfg_of(**kw):
    c = L.make_cfg(**kw)
    c['_allow_short'] = True
    return c


def p(*a):
    print(*a, flush=True)


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    V = banks.val_bank()
    bs = [V.batch(i) for i in range(4)]
    # 1. fixed hyperparameters cannot be overridden
    try:
        L.make_cfg(H=128)
        R['fixed_guard'] = False
    except KeyError:
        R['fixed_guard'] = True
    # 2. base run, then exact resume: 300 steps uninterrupted == 250 + restart + 50
    c = cfg_of(seed=3)
    src = lambda: [(L.BankSource('std'), 1.0)]  # noqa: E731
    n1, _ = L.train(c, src(), os.path.join(OUT, 'a.pt'), steps=300, log=lambda s: None)
    rp = os.path.join(OUT, 'b.pt')

    class Stop(Exception):
        pass

    def stopper(ctx):
        if ctx['step'] == 260:
            raise Stop()
        return ctx['mean'].sum() * 0.0
    try:
        L.train(c, src(), rp, steps=300, log=lambda s: None, extra_loss=stopper)
    except Stop:
        pass
    n2, _ = L.train(c, src(), rp, steps=300, log=lambda s: None, extra_loss=lambda ctx: ctx['mean'].sum() * 0.0)
    R['resume_exact_max_abs_weight_diff'] = float(max((a - b).abs().max().item() for a, b in
                                                     zip(n1.state_dict().values(), n2.state_dict().values())))
    # 3. numpy == torch
    npz = L.export(n1, c, os.path.join(OUT, 'a.npz'))
    R['np_check'] = L.np_check(n1, c, npz, bs)
    # 4. init_from with two NEW extra channels: identical predictions at step 0 (new columns start at zero weight)
    c2 = cfg_of(seed=0, extras=['tw_p0', 'te'], init_from=os.path.join(OUT, 'a.pt'))
    n3 = L.build_net(c2)
    L.load_init(n3, c2['init_from'])
    npz3 = L.export(n3, c2, os.path.join(OUT, 'c.npz'))
    ex = [np.stack([V.channel(i, 'tw_p0'), V.channel(i, 'te')], -1) for i in range(4)]
    o1 = L.Model(npz).predict_many(bs)
    o3 = L.Model(npz3).predict_many(bs, ex)
    R['init_from_new_extras_max_abs_diff'] = float(max(np.max(np.abs(a['mean'] - b['mean'])) for a, b in zip(o1, o3)))
    # 5. residual target + freeze + extra_loss with aux channels (an R3-like penalty on the steady-state mix)
    seen = {}

    def penalty(ctx):
        aux = ctx['aux']                     # (B, 730, 3): te, tin, logbeta
        beta = 10 ** aux[..., 2]
        steady = (aux[..., 1] + beta * aux[..., 0]) / (1 + beta)
        seen['aux_shape'] = list(aux.shape)
        return 0.01 * ((ctx['mean'][:, 365:] - steady[:, 365:]) ** 2).mean() / 64.0
    c4 = cfg_of(seed=1, extras=['tw_p0'], target='residual', residual_of='tw_p0', freeze=['lstm.'],
                init_from=os.path.join(OUT, 'a.pt'))
    n4, rec4 = L.train(c4, [(L.BankSource('std', extras=['tw_p0'], aux=['te', 'tin', 'logbeta']), 1.0)],
                       os.path.join(OUT, 'd.pt'), steps=100, log=lambda s: None, extra_loss=penalty)
    sd0 = L.build_net(c4)
    L.load_init(sd0, c4['init_from'])
    R['freeze_lstm_unchanged'] = bool(all((n4.state_dict()[k] == sd0.state_dict()[k]).all() for k in n4.state_dict()
                                          if k.startswith('lstm.')))
    R['extra_loss_called'] = seen
    R['extra_loss_last'] = rec4['hist'][-1]['extra']
    npz4 = L.export(n4, c4, os.path.join(OUT, 'd.npz'))
    R['np_check_residual'] = L.np_check(n4, c4, npz4, bs, [V.channel(i, 'tw_p0')[:, None] for i in range(4)])
    # 6. mixed sources (sims + real labels) through LabelBudget, smallest subset (smoke only; scratch ledger)
    import tempdata as td
    t0 = time.time()
    lb = td.LabelBudget('k0010_r0', ledger=os.path.join(OUT, 'labels_used.json'), member='k0010_r0')
    lab = lb.labels()
    rs = L.real_label_source(lab)
    R['real_source'] = {'k': lb.k, 'basins': len(lab), 'labels': rs.n_labels, 'groups': len(rs.pool),
                        'build_s': round(time.time() - t0, 1)}
    c5 = cfg_of(seed=0)
    t0 = time.process_time()
    n5, rec5 = L.train(c5, [(rs, 0.5), (L.BankSource('std'), 0.5)], os.path.join(OUT, 'e.pt'), steps=50,
                       log=lambda s: None)
    R['mixed'] = {'windows_per_source_per_step': rec5['windows_per_source_per_step'],
                  'cpu_s_per_step': round((time.process_time() - t0) / 50, 3), 'last': rec5['hist'][-1]}
    # 7. a real dev batch with a discharge gap predicts finite values
    import bake
    b = bake.dev_batch(bake.dev_basins()[0])
    b['q_mm'][500:600] = np.nan
    o = L.Model(npz).predict(b)
    R['gap_batch_finite'] = bool(all(np.isfinite(o[k]).all() for k in o))
    R['ok'] = bool(R['fixed_guard'] and R['resume_exact_max_abs_weight_diff'] == 0.0
                   and R['np_check']['max_abs_diff_degC_torch_float64'] < 1e-9
                   and R['np_check']['max_abs_diff_degC_torch_float32'] < 1e-3
                   and R['init_from_new_extras_max_abs_diff'] < 1e-9 and R['freeze_lstm_unchanged']
                   and R['np_check_residual']['max_abs_diff_degC_torch_float64'] < 1e-9 and R['gap_batch_finite'])
    json.dump(R, open(os.path.join(OUT, 'test_learner.json'), 'w'), indent=1, default=float)
    p(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    main()
