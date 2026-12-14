/* sp_wasm.c: the browser build of the SignalPilot env (shared/traffic/wasm/build.py compiles it with emscripten).
 *
 * It is sp_lib.c, the export layer the Python harness (puffer/spenv.py) loads, plus two helpers that keep 64-bit
 * integers and C struct layouts out of JavaScript. No logic lives here: trafficsim.h, sp_core.h and sp_site.h are
 * the same files the harness and the PufferLib build compile.
 *
 * Why the helpers: in wasm32 a C `long` is 4 bytes, so SPStats has a different layout from the 64-bit harness, and
 * a uint64 seed would need BigInt. spw_create takes the seed as two 32-bit halves and spw_stats writes the stats as
 * 14 doubles in SPStats field order (puffer/spenv.py SPStats._fields_). */
#include "../puffer/signalpilot/sp_lib.c"

/* An env with sp_default_config (shield v3: tram_checkin_m 220, tram_north_m 20) and these overrides, as
 * spenv.Env(seed, hour=hour, weekend=weekend) makes it. scale < 0 keeps January's 5-95 % range for the per-episode
 * demand scale (drawn from the seed); scale >= 0 fixes it (scale_lo = scale_hi = scale; one draw is still made). */
SP_API SPEnv *spw_create(int hour, int weekend, double scale, unsigned int seed_lo, unsigned int seed_hi) {
    SPConfig c;
    sp_default_config(&c);
    c.hour = hour;
    c.weekend = weekend;
    if (scale >= 0.0) { c.scale_lo = scale; c.scale_hi = scale; }
    return spx_create(&c, ((unsigned long long)seed_hi << 32) | (unsigned long long)seed_lo);
}

SP_API void spw_stats(const SPEnv *e, double *out) {
    const SPStats *s = &e->ep;
    out[0] = s->episode_return; out[1] = s->episode_length; out[2] = s->delay_sum; out[3] = (double)s->n_exit;
    out[4] = s->tram_delay_sum; out[5] = (double)s->n_tram_exit; out[6] = (double)s->stops;
    out[7] = (double)s->overrides; out[8] = (double)s->shield_forced; out[9] = (double)s->illegal;
    out[10] = (double)s->refused; out[11] = s->max_wait; out[12] = (double)s->conflicts;
    out[13] = (double)s->ig_violations;
}

/* For drawing only (the policy never reads these). */

/* Seconds each signal group has been in its current state (the policy sees them capped at 120 s). */
SP_API void spw_signal_times(const SPEnv *e, double *out) { int g; for (g = 0; g < SP_N_GROUPS; g++) out[g] = e->S->sig_t[g]; }

/* As spx_vehicles, with the movement and the vehicle's id: lane, s (m), v (m/s), length (m), kind, move, id. */
SP_API int spw_vehicles(const SPEnv *e, float *out, int max) {
    const TSSim *S = e->S;
    int l, i, n = 0;
    for (l = 0; l < S->c.n_lanes; l++)
        for (i = 0; i < S->lane_n[l] && n < max; i++) {
            const TSVeh *v = &S->veh[S->lane_veh[l][i]];
            float *o = out + 7 * n;
            o[0] = (float)l; o[1] = (float)v->s; o[2] = (float)v->v; o[3] = (float)v->len; o[4] = (float)v->kind;
            o[5] = (float)v->move; o[6] = (float)v->id;
            n++;
        }
    return n;
}

/* Arrivals due but held outside the network because their lane's entry is full, per lane (as of the last substep). */
SP_API void spw_outside(const SPEnv *e, int *out) { int l; for (l = 0; l < SP_N_LANES; l++) out[l] = e->S->n_waiting_lane[l]; }
