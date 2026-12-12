/* Exported wrapper around sp_core.h for Python (ctypes: puffer/spenv.py) and the browser (emscripten). No logic
 * lives here. */
#include "sp_core.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define SP_API EMSCRIPTEN_KEEPALIVE
#elif defined(_WIN32)
#define SP_API __declspec(dllexport)
#else
#define SP_API __attribute__((visibility("default")))
#endif

SP_API const char *spx_physics(void) { return SP_PHYSICS; }
SP_API int spx_obs_size(void) { return SP_OBS_SIZE; }
SP_API int spx_n_act(void) { return SP_N_ACT; }
SP_API int spx_n_groups(void) { return SP_N_GROUPS; }
SP_API int spx_n_det(void) { return SP_N_DET; }
SP_API int spx_sizeof_config(void) { return (int)sizeof(SPConfig); }
SP_API int spx_sizeof_stats(void) { return (int)sizeof(SPStats); }

SP_API void spx_default_config(SPConfig *c) { sp_default_config(c); }
SP_API SPEnv *spx_create(const SPConfig *c, unsigned long long seed) {
    SPEnv *e = sp_alloc();
    if (e) sp_init(e, c, (uint64_t)seed);
    return e;
}
SP_API void spx_destroy(SPEnv *e) { sp_free(e); }
SP_API void spx_reset(SPEnv *e) { sp_reset(e); }
SP_API void spx_step(SPEnv *e, int action) { sp_step(e, action); }
SP_API const float *spx_obs(const SPEnv *e) { return e->obs; }
SP_API const unsigned char *spx_mask(const SPEnv *e) { return e->mask; }
SP_API float spx_reward(const SPEnv *e) { return e->reward; }
SP_API int spx_done(const SPEnv *e) { return e->done; }
SP_API int spx_queued(const SPEnv *e) { return e->queued; }
SP_API void spx_stats(const SPEnv *e, SPStats *out) { *out = e->ep; }
SP_API int spx_stage(const SPEnv *e) { return e->Z.stage; }
SP_API int spx_target(const SPEnv *e) { return e->Z.target; }
SP_API double spx_time(const SPEnv *e) { return e->S->t; }
SP_API int spx_hour0(const SPEnv *e) { return e->hour0; }
SP_API int spx_weekend(const SPEnv *e) { return e->weekend; }
SP_API double spx_scale(const SPEnv *e) { return e->scale; }
SP_API double spx_pushed(const SPEnv *e) { return (double)e->S->n_pushed; }
SP_API void spx_signals(const SPEnv *e, int *sig) { int g; for (g = 0; g < SP_N_GROUPS; g++) sig[g] = e->S->sig[g]; }
SP_API void spx_loops(const SPEnv *e, unsigned char *occ) { int d; for (d = 0; d < SP_N_DET; d++) occ[d] = e->occ[d]; }
/* replay mode (devgate_january.py): arrivals come from the harness, which also drains the exit records */
SP_API void spx_set_external(SPEnv *e, int on) { e->ext_demand = on; }
SP_API int spx_push_arrivals(SPEnv *e, const TSArrival *a, int n) {
    int i, k = 0;
    for (i = 0; i < n; i++) if (ts_push_arrival(e->S, &a[i])) k++; else e->ep.refused++;
    return k;
}
SP_API int spx_waiting(const SPEnv *e) { return e->S->arr_n; }
SP_API int spx_drain_records(SPEnv *e, TSRecord *out, int max) {
    int n = e->S->rec_n < max ? e->S->rec_n : max;
    memcpy(out, e->S->rec, (size_t)n * sizeof(TSRecord));
    e->S->rec_n = 0; e->rec_seen = 0;
    return n;
}
SP_API void spx_waits(const SPEnv *e, double *w) { int g; for (g = 0; g < SP_N_GROUPS; g++) w[g] = e->called[g] ? e->wait[g] : -1.0; }
/* for drawing: lane, s (m), v (m/s), length (m), kind per vehicle; returns the count written */
SP_API int spx_vehicles(const SPEnv *e, float *out, int max) {
    const TSSim *S = e->S;
    int l, i, n = 0;
    for (l = 0; l < S->c.n_lanes; l++)
        for (i = 0; i < S->lane_n[l] && n < max; i++) {
            const TSVeh *v = &S->veh[S->lane_veh[l][i]];
            out[5 * n] = (float)l; out[5 * n + 1] = (float)v->s; out[5 * n + 2] = (float)v->v;
            out[5 * n + 3] = (float)v->len; out[5 * n + 4] = (float)v->kind;
            n++;
        }
    return n;
}
