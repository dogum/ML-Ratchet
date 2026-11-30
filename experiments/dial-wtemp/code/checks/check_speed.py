"""Speed (one thread) -> speed.json"""
import time
from _common import sh, np, write
from streamheat import generator, batch

wd = sh._ws.wd()
b = wd.basins('camels', split='dev')[0]
f = (wd.forcing(b), wd.forcing_meta(b))
sp = wd.spec(b)
sh.simulate(sp, f, '2001-10-01', '2010-09-30')       # warm numba


def tm(fn, n=5):
    t = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t) / n


res = {}
res['simulate_basin_decade_s'] = tm(lambda: sh.simulate(sp, f, '2001-10-01', '2011-09-30'))
res['simulate_basin_decade_nolabels_s'] = tm(lambda: sh.simulate(sp, f, '2001-10-01', '2011-09-30', labels=False))
h = sh.ws.simulate(sp, f, '2000-10-01', '2011-09-30', labels=False)
res['watersim_hydrology_decade_s'] = tm(lambda: sh.ws.simulate(sp, f, '2000-10-01', '2011-09-30', labels=False))
res['heat_only_decade_s'] = tm(lambda: sh.simulate(sp, f, '2001-10-01', '2011-09-30', hydro=h, labels=False))
prep = batch.prepare_hydro(sp, f, '2001-10-01', '2011-09-30')
rng = np.random.default_rng(0)
pl = [{'SHADE': rng.uniform(0, .8), 'WIND_FN': rng.uniform(.3, 1.5), 'NET': rng.uniform(.5, 4), 'AW': rng.uniform(3, 10)}
      for _ in range(1000)]
res['batch_1000_thermal_sets_decade_s'] = tm(lambda: batch.simulate_batch(prep, pl), 2)
pl2 = [dict(p, GW_DEPTH=rng.uniform(1, 20)) for p in pl[:200]]
res['batch_200_sets_new_inflow_each_decade_s'] = tm(lambda: batch.simulate_batch(prep, pl2), 2)
t = time.time()
bank = generator.generate_bank(40, rng=1, years=4, prior='default', forcing='weather')
res['bank_per_basin_4yr_weather_s'] = (time.time() - t) / 40
t = time.time()
bank = generator.generate_bank(20, rng=2, years=4, prior='mix', forcing='mix')
res['bank_per_basin_4yr_mix_s'] = (time.time() - t) / 20
res['realtime_factor_simulate'] = 10 * 365.25 * 86400 / res['simulate_basin_decade_s']
res['kernel_note'] = f'NSUB = {sh.core.NSUB} sub-steps per day; numba {sh.core.HAVE_NUMBA}'
print(res)
write('speed.json', res)
