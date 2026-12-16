/* sp_oracle.c: the clairvoyant reference for the tripwire (docs/signalpilot-spec.md), and a C port of the tuned
 * actuated controller it searches from. Analysis only: it reads the future arrivals and the queues, which no real
 * controller has. Not part of the env, the PufferLib build or the browser build; puffer/oracle.py drives it.
 *
 * Why the future is exact: the env draws arrivals from its own random stream (sp_arrivals), in an order that never
 * depends on the signals. A copy of the env (its struct and its TSSim block, which hold no other pointers) therefore
 * sees exactly the arrivals the real episode will see.
 *
 * The search, every second the stage can change: for holding and for each allowed stage, copy the env, take that
 * action, then let the actuated controller run for the rest of the horizon. Keep the action whose copy had the
 * fewest vehicles stopped or crawling (minus the training reward, summed). The actuated controller's own choice is
 * tried first and kept on ties, so with a zero horizon this is exactly the actuated controller. */
#include "sp_core.h"

#if defined(_WIN32)
#define SPO_API __declspec(dllexport)
#else
#define SPO_API __attribute__((visibility("default")))
#endif

enum { SPO_NS = 0, SPO_EW = 1, SPO_TRAMS = 2 };
static const int SPO_LOOP[2] = {3, 4};      /* d4 calls sg2/sg3 (stage 0), d5 calls sg4/sg5 (stage 1) */
#define SPO_SG11 10
#define SPO_SG12 11

typedef struct {
    double min_green[2], max_green[2];      /* s, for stage 0 (north-south) and stage 1 (east-west) */
    double tram_max, gap;                   /* s */
} SPOParams;

typedef struct { int last_main; } SPOMem;

static int spo_request(const SPEnv *e, int k) { return e->mask[k + 1] ? k + 1 : 0; }

/* puffer/baselines.py Actuated, on the env's own fields: the stage, the time since it settled, the loops and the
 * tram requests. */
static int spo_actuated(const SPEnv *e, const SPOParams *p, SPOMem *m) {
    int k = e->Z.stage, tram11, tram12;
    double t = e->stage_t;
    if (e->Z.target != e->Z.stage) return 0;
    tram11 = (int)((e->calls >> SPO_SG11) & 1u);
    tram12 = (int)((e->calls >> SPO_SG12) & 1u);
    if (k == SPO_NS || k == SPO_EW) {
        int d = SPO_LOOP[k], waiting, recent;
        unsigned int served = e->P.stage_groups[k];
        m->last_main = k;
        if (t < p->min_green[k]) return 0;
        waiting = (tram12 && !((served >> SPO_SG12) & 1u)) || (tram11 && !((served >> SPO_SG11) & 1u));
        recent = e->occ[d] || e->since_off[d] + 1.0 < p->gap;   /* a vehicle on the loop within the last gap s */
        if (!waiting && t < p->max_green[k] && recent) return 0;
        return spo_request(e, tram12 ? SPO_TRAMS : (k == SPO_EW ? SPO_NS : SPO_EW));
    }
    if ((tram11 || tram12) && t < p->tram_max) return 0;
    return spo_request(e, m->last_main == SPO_EW ? SPO_NS : SPO_EW);
}

static void spo_copy(SPEnv *w, const SPEnv *e) {
    TSSim *ws = w->S;
    memcpy(w, e, sizeof(*w));
    memcpy(ws, e->S, sizeof(*ws));
    w->S = ws;
}

static double spo_rollout(SPEnv *w, const SPEnv *e, int first, int horizon, const SPOParams *p, const SPOMem *m0,
                          long *steps) {
    SPOMem m = *m0;
    double cost = 0.0;
    int i;
    spo_copy(w, e);
    sp_step(w, first);
    cost -= w->reward;
    for (i = 1; i < horizon && !w->done; i++) {
        sp_step(w, spo_actuated(w, p, &m));
        cost -= w->reward;
    }
    *steps += i;
    return cost;
}

/* One episode from seed under the oracle (horizon > 0) or the actuated controller alone (horizon 0). par: min green
 * NS, EW; max green NS, EW; tram max; gap. info[0]: decisions searched, info[1]: simulated steps, info[2]: decisions
 * where the search overruled the actuated controller. */
SPO_API int spo_run(const SPConfig *cfg, unsigned long long seed, int horizon, const double *par, SPStats *out,
                    long *info) {
    SPEnv *e = sp_alloc(), *w = sp_alloc();
    SPOParams p;
    SPOMem m;
    if (!e || !w) { sp_free(e); sp_free(w); return 0; }
    p.min_green[0] = par[0]; p.min_green[1] = par[1]; p.max_green[0] = par[2]; p.max_green[1] = par[3];
    p.tram_max = par[4]; p.gap = par[5];
    m.last_main = SPO_EW;
    info[0] = info[1] = info[2] = 0;
    sp_init(e, cfg, (uint64_t)seed);
    sp_reset(e);
    while (!e->done) {
        int a = spo_actuated(e, &p, &m), c;
        if (horizon > 0 && e->Z.target == e->Z.stage) {
            int best = a;
            double best_cost = spo_rollout(w, e, a, horizon, &p, &m, &info[1]);
            for (c = 0; c < SP_N_ACT; c++) {
                double cost;
                if (c == a || !e->mask[c]) continue;
                cost = spo_rollout(w, e, c, horizon, &p, &m, &info[1]);
                if (cost < best_cost) { best_cost = cost; best = c; }
            }
            info[0]++;
            if (best != a) info[2]++;
            a = best;
        }
        sp_step(e, a);
    }
    *out = e->ep;
    sp_free(e);
    sp_free(w);
    return 1;
}

/* One decision for a live env (puffer/exam.py, the exam's ceiling on real demand): the same search as spo_run from
 * e's current state, or the actuated controller alone with horizon 0. The caller has pushed the true arrivals of the
 * next horizon + 1 s into e's buffer, so a copy sees them (in replay mode the env draws no arrivals of its own).
 * *last_main carries SPOMem between calls: start it at 1 (east-west), as spo_run does. info as in spo_run, summed. */
SPO_API int spo_decide(SPEnv *e, int horizon, const double *par, int *last_main, long *info) {
    static SPEnv *w = NULL;
    SPOParams p;
    SPOMem m;
    int a, c;
    if (!w && !(w = sp_alloc())) return -1;
    p.min_green[0] = par[0]; p.min_green[1] = par[1]; p.max_green[0] = par[2]; p.max_green[1] = par[3];
    p.tram_max = par[4]; p.gap = par[5];
    m.last_main = *last_main;
    a = spo_actuated(e, &p, &m);
    if (horizon > 0 && e->Z.target == e->Z.stage) {
        int best = a;
        double best_cost = spo_rollout(w, e, a, horizon, &p, &m, &info[1]);
        for (c = 0; c < SP_N_ACT; c++) {
            double cost;
            if (c == a || !e->mask[c]) continue;
            cost = spo_rollout(w, e, c, horizon, &p, &m, &info[1]);
            if (cost < best_cost) { best_cost = cost; best = c; }
        }
        info[0]++;
        if (best != a) info[2]++;
        a = best;
    }
    *last_main = m.last_main;
    return a;
}

SPO_API int spo_sizeof_config(void) { return (int)sizeof(SPConfig); }
SPO_API int spo_sizeof_stats(void) { return (int)sizeof(SPStats); }
