"""WaterSim: a verified daily hydrology simulator for ML Ratchet's Watershed project.

    from watersim import simulate, generate_basins, list_models, routing, reservoir
    out = simulate(spec, forcing, start, end, model='hbv', snow='degree_day', routing='uh')
"""
from ._nb import HAVE_NUMBA, check_cache as _check_cache, clear_cache
_check_cache()
from . import routing, reservoir, pet, snow, metrics, signatures, weather, generator, forcing, realdata, calibrate, noise
from . import phase2, reservoir_task
from .simulate import simulate, simulate_batch, simulate_many, simulate_network, list_models, prepare_run
from .generator import generate_basins, params_from_attributes
from .weather import generate_weather, fit_climate
from .spec import fill_spec, build_bands, param_table, resolve_params

# 1.1.0 (11 Dec 2026): the Phase 2 models' physics upstreamed, every piece opt-in (phase2.FLAGS). With no flag used
# every result is v1.0's bit for bit, so the physics version stays '1.0' until a re-score adopts flags.
__version__ = '1.1.0'
PHYSICS_VERSION = '1.0'
__all__ = ['simulate', 'simulate_batch', 'simulate_many', 'simulate_network', 'noise', 'generate_basins', 'list_models', 'routing', 'reservoir',
           'pet', 'snow', 'metrics', 'signatures', 'weather', 'generator', 'forcing', 'generate_weather', 'fit_climate',
           'params_from_attributes', 'clear_cache', 'fill_spec', 'build_bands', 'param_table', 'resolve_params', 'HAVE_NUMBA',
           'phase2', 'reservoir_task', 'PHYSICS_VERSION']
