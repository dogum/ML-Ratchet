/* Thin exported wrapper around trafficsim.h for the Python harness (ctypes). No logic lives here. */
#include "trafficsim.h"

#if defined(_WIN32)
#define TS_API __declspec(dllexport)
#else
#define TS_API __attribute__((visibility("default")))
#endif

TS_API int ts_sizeof_sim(void) { return (int)sizeof(TSSim); }
TS_API int ts_sizeof_config(void) { return (int)sizeof(TSConfig); }
TS_API int ts_sizeof_arrival(void) { return (int)sizeof(TSArrival); }
TS_API int ts_sizeof_record(void) { return (int)sizeof(TSRecord); }
TS_API int ts_sizeof_plan(void) { return (int)sizeof(TSPlan); }
TS_API int ts_sizeof_stagestate(void) { return (int)sizeof(TSStageState); }
TS_API const char *ts_version(void) { return TS_VERSION; }

TS_API void tsx_init(TSSim *S, const TSConfig *c) { ts_init(S, c); }
TS_API int tsx_push_arrivals(TSSim *S, const TSArrival *a, int n) {
    int i, k = 0;
    for (i = 0; i < n; i++) k += ts_push_arrival(S, &a[i]);
    return k;
}
TS_API void tsx_set_cmd(TSSim *S, const int *cmd) { ts_set_cmd(S, cmd); }
TS_API void tsx_force_signal(TSSim *S, int g, int state) { ts_force_signal(S, g, state); }
TS_API void tsx_step(TSSim *S) { ts_step(S); }

/* Run n decision steps with a per-step command matrix cmd[n][n_groups] (replay, fixed time).
 * Writes det_any[n][n_det], det_now[n][n_det] (uint8) and sig[n][n_groups] (int8) when the pointers are not null. */
/* Runs up to n steps. Returns the number run: it stops early once the record buffer could overflow in one more step
 * (at most TS_MAX_VEH vehicles can exit in a step), so the harness drains it and calls again. */
TS_API int tsx_run_cmds(TSSim *S, const int *cmd, int n, unsigned char *det_any, unsigned char *det_now,
                        signed char *sig) {
    int k, d, g, nd = S->c.n_det, ng = S->c.n_groups;
    for (k = 0; k < n; k++) {
        if (S->rec_n > TS_MAX_REC - TS_MAX_VEH) return k;
        ts_set_cmd(S, cmd + (long)k * ng);
        ts_step(S);
        for (d = 0; d < nd; d++) {
            if (det_any) det_any[(long)k * nd + d] = S->det_any[d];
            if (det_now) det_now[(long)k * nd + d] = S->det_now[d];
        }
        if (sig) for (g = 0; g < ng; g++) sig[(long)k * ng + g] = (signed char)S->sig[g];
    }
    return n;
}

TS_API int tsx_drain_records(TSSim *S, TSRecord *out, int max) {
    int n = S->rec_n < max ? S->rec_n : max, i;
    for (i = 0; i < n; i++) out[i] = S->rec[i];
    for (i = n; i < S->rec_n; i++) S->rec[i - n] = S->rec[i];
    S->rec_n -= n;
    return n;
}

/* counters: t, step, pushed, entered, exited, present, queued, refused, lost, rec_dropped, emergency, ledger_ok, min_gap, forced */
TS_API void tsx_counters(const TSSim *S, double *out) {
    out[0] = S->t; out[1] = (double)S->step; out[2] = (double)S->n_pushed; out[3] = (double)S->n_entered;
    out[4] = (double)S->n_exited; out[5] = (double)ts_present(S); out[6] = (double)S->arr_n;
    out[7] = (double)S->n_refused; out[8] = (double)S->n_lost; out[9] = (double)S->n_rec_dropped;
    out[10] = (double)S->n_emergency; out[11] = (double)S->ledger_ok; out[12] = S->min_gap;
    out[13] = (double)S->n_forced;
}

TS_API void tsx_cmds(const TSSim *S, int *cmd) {
    int g;
    for (g = 0; g < S->c.n_groups; g++) cmd[g] = S->cmd[g];
}

TS_API void tsx_signals(const TSSim *S, int *sig, double *sig_t) {
    int g;
    for (g = 0; g < S->c.n_groups; g++) { sig[g] = S->sig[g]; if (sig_t) sig_t[g] = S->sig_t[g]; }
}

/* vehicles present: up to max rows of (id, move, kind, lane, s, v, acc, len) */
TS_API int tsx_vehicles(const TSSim *S, double *out, int max) {
    int l, i, n = 0;
    for (l = 0; l < S->c.n_lanes; l++)
        for (i = 0; i < S->lane_n[l] && n < max; i++) {
            const TSVeh *v = &S->veh[S->lane_veh[l][i]];
            double *r = out + 8L * n++;
            r[0] = v->id; r[1] = v->move; r[2] = v->kind; r[3] = v->lane; r[4] = v->s; r[5] = v->v;
            r[6] = v->acc; r[7] = v->len;
        }
    return n;
}

TS_API double tsx_free_flow_time(const TSConfig *c, int move, double v0f, double a, double b, double len) {
    return ts_free_flow_time(c, move, v0f, a, b, len);
}

TS_API int tsx_stage_control(TSSim *S, const TSPlan *P, TSStageState *Z, int request, unsigned int calls) {
    return ts_stage_control(S, P, Z, request, calls);
}
TS_API void tsx_audit(const TSSim *S, const TSPlan *P, TSStageState *Z) { ts_audit(S, P, Z); }
