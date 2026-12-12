/* sp_core.h: the SignalPilot environment on TrafficSim, one Zurich intersection, no PufferLib.
 *
 * signalpilot.h wraps it for PufferLib; sp_lib.c exposes it to Python (checks, banks) and to emscripten (the
 * browser). Plain C99, header-only, no allocation inside sp_step. Every number about the site comes from
 * sp_site.h, which export_site.py writes from the frozen physics and from January 2019 aggregates.
 *
 * One step is one second:
 *   1. the action: 0 holds the stage, k (1..SP_N_STAGES) requests stage k-1 (the mask allows a request only once
 *      the last transition has settled, and never for the stage already running);
 *   2. the shield: a group that has been called and not green for longer than its maximum wait gets a stage that
 *      serves it, whatever was asked, and a requested change that would strand a called group past its maximum
 *      wait is held; TrafficSim's stage control then runs minimum greens and intergreens;
 *   3. arrivals for the coming second (generator g1: Poisson per movement at January's mean rate for that clock
 *      hour and day type, times one demand scale per episode);
 *   4. one TrafficSim decision step (10 substeps of 0.1 s) and the safety audit;
 *   5. what the controller reads: loop rows (read as the logged rows are: occupied at the end of the second, or
 *      in the second a vehicle arrived), signal states, the stage, tram requests and the clock.
 *
 * What the policy reads (sp_obs) is only what the real controller has: loops, signals, stage, tram request flags,
 * hour and weekday. Never vehicle positions, queue lengths or future arrivals. The reward (training only) counts
 * vehicles stopped or crawling on the approaches, which the policy never sees.
 */
#ifndef SP_CORE_H
#define SP_CORE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../../trafficsim/trafficsim.h"   /* shared/traffic/trafficsim, also through ocean/signalpilot's link */
#include "sp_site.h"

#define SP_N_ACT (1 + SP_N_STAGES)
#define SP_OBS_PER_DET 6
#define SP_OBS_PER_GROUP 5
#define SP_N_ONCALL 2
#define SP_OBS_SIZE (SP_OBS_PER_DET * SP_N_DET + SP_OBS_PER_GROUP * SP_N_GROUPS + 2 * SP_N_STAGES + 2 + SP_N_ONCALL + 3)
#define SP_HIST 60          /* s of loop onsets kept for the 5, 15 and 60 s counts */
#define SP_MAX_NEW 64       /* arrivals generated in one second, at most */
#define SP_CAP_S 120.0      /* time features saturate here */
#define SP_PI 3.14159265358979323846

typedef struct {
    int episode_s;          /* decision steps (s) per episode */
    int hour;               /* clock hour the episode starts at; -1 = drawn uniformly */
    int weekend;            /* 0 weekday, 1 weekend day, -1 = drawn (2 in 7) */
    double scale_lo, scale_hi;   /* demand scale drawn per episode; sp_default_config sets January's 5-95 % */
    double crawl_v;         /* m/s: slower than this counts as stopped or crawling */
    double w_queue;         /* reward per vehicle stopped or crawling, per second */
    double w_cap;           /* reward per called group past soft_cap_s, per second */
    double soft_cap_s;
    double max_wait_s;      /* shield: longest a called car, bike or pedestrian group waits */
    double max_wait_tram_s; /* shield: longest a calling tram waits */
    double tram_checkin_m;  /* shield: southbound tram priority from this far before the line (d1: 220 m); 0 = off
                             * (r1 trained and was scored with it off) */
    double tram_north_m;    /* shield v3: northbound tram priority once released from its platform and within this far
                             * of the line (the platform is 5 m before it); 0 = off (r1-r3 trained with it off) */
} SPConfig;

typedef struct {
    double episode_return, episode_length;
    double delay_sum; long n_exit;              /* cars and bicycles: control delay, s */
    double tram_delay_sum; long n_tram_exit;    /* trams: includes their platform dwell */
    long stops, overrides, shield_forced, illegal, refused;
    double max_wait;                            /* longest a called group waited, s */
    long conflicts, ig_violations;              /* safety audit, must stay 0 */
} SPStats;

typedef struct {
    SPConfig cfg;
    TSConfig tc;
    TSPlan P;
    TSStageState Z;
    TSSim *S;               /* about 350 KB; sp_alloc/sp_free own it */
    uint64_t rng;
    int hour0, weekend;
    double scale;
    long t;                 /* steps done this episode */
    double stage_t;         /* s since the stage last settled or a transition began */
    int prev_stage, prev_target;
    double ff[SP_N_MOVES];  /* free-flow time of each movement's vehicle class, s */
    /* loops */
    unsigned char occ[SP_N_DET];
    double since_on[SP_N_DET], since_off[SP_N_DET];
    unsigned char onset[SP_HIST][SP_N_DET];
    int hist_pos;
    /* calls and waits */
    int called[SP_N_GROUPS];
    double wait[SP_N_GROUPS];      /* s called and not green */
    unsigned int calls;            /* on-call groups with a request (trams) */
    unsigned int checkin;          /* tram groups with a tram checked in for priority (sp_tram_priority) */
    /* step outputs */
    float obs[SP_OBS_SIZE];
    unsigned char mask[SP_N_ACT];
    float reward;
    int done;
    int queued;                    /* vehicles stopped or crawling on the approaches or held outside, last step */
    SPStats ep;                    /* this episode so far */
    TSArrival nbuf[SP_MAX_NEW];
    /* replay (Python only, puffer/devgate_january.py): the harness pushes the arrivals (generator g1 is off) and
     * drains the exit records itself; sp_step counts each record once. 0 in training and in the browser */
    int ext_demand;
    int rec_seen;
} SPEnv;

/* ------------------------------------------------------------------ random numbers (splitmix64, portable) */

static uint64_t sp_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double sp_unif(uint64_t *s) { return (double)(sp_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static int sp_poisson(uint64_t *s, double lam) {   /* Knuth; lam stays below 1 per second here */
    double L = exp(-lam), p = 1.0;
    int k = 0;
    do { k++; p *= sp_unif(s); } while (p > L && k < SP_MAX_NEW);
    return k - 1;
}

/* ------------------------------------------------------------------ setup */

static void sp_default_config(SPConfig *c) {
    c->episode_s = 3600; c->hour = -1; c->weekend = -1;
    c->scale_lo = SP_SCALE_LO; c->scale_hi = SP_SCALE_HI;
    c->crawl_v = 2.0; c->w_queue = 0.01; c->w_cap = 0.1; c->soft_cap_s = 90.0;
    c->max_wait_s = 120.0; c->max_wait_tram_s = 90.0;
    c->tram_checkin_m = 220.0;
    c->tram_north_m = 20.0;
}

static SPEnv *sp_alloc(void) {
    SPEnv *e = (SPEnv *)calloc(1, sizeof(SPEnv));
    if (!e) return NULL;
    e->S = (TSSim *)malloc(sizeof(TSSim));
    if (!e->S) { free(e); return NULL; }
    return e;
}
static void sp_free(SPEnv *e) { if (e) { free(e->S); free(e); } }

static void sp_init(SPEnv *e, const SPConfig *cfg, uint64_t seed) {
    int m;
    e->cfg = *cfg;
    sp_site_config(&e->tc);
    sp_site_plan(&e->P);
    e->rng = seed;
    for (m = 0; m < SP_N_MOVES; m++)
        e->ff[m] = ts_free_flow_time(&e->tc, m, SP_MOVE_V0F[m], SP_MOVE_A[m], SP_MOVE_B[m], SP_MOVE_LEN[m]);
}

static int sp_is_tram_group(const SPEnv *e, int g) { return (int)((e->P.on_call >> g) & 1u); }

static int sp_held(const TSSim *S, const TSVeh *v) {
    /* a tram with its platform still ahead that has not been released from it (trafficsim.h ts_stop_point) */
    if (v->stop_x <= 0.0 || v->s >= v->stop_x + v->s0) return 0;
    if (S->c.lane_kind[v->lane] != (v->stop_exit ? TS_EXIT : TS_APPROACH)) return 0;
    if (S->t >= v->stop_until && (v->stop_dwell <= 0.0 || (v->stop_t0 >= 0.0 && S->t - v->stop_t0 >= v->stop_dwell)))
        return 0;
    return 1;
}

static int sp_dwelling(const TSSim *S, const TSVeh *v, const TSVeh *ahead) {
    /* a tram held by its own platform, standing there or pulling in: the reward does not count it as queued. If the
     * vehicle ahead on its lane (front first; NULL if none) still reaches back past the platform's stop point, that
     * vehicle holds it instead, so a tram queued behind another counts (Codex review of PR 41) */
    if (!sp_held(S, v)) return 0;
    return !ahead || ahead->s - ahead->len >= v->stop_x + v->s0;
}

static void sp_write_obs(SPEnv *e);
static void sp_write_mask(SPEnv *e);

static void sp_reset(SPEnv *e) {
    int d, g;
    ts_init(e->S, &e->tc);
    memset(&e->Z, 0, sizeof(e->Z));
    e->hour0 = e->cfg.hour >= 0 ? e->cfg.hour % 24 : (int)(sp_unif(&e->rng) * 24.0) % 24;
    e->weekend = e->cfg.weekend >= 0 ? (e->cfg.weekend != 0) : (sp_unif(&e->rng) < 2.0 / 7.0);
    e->scale = e->cfg.scale_lo + (e->cfg.scale_hi - e->cfg.scale_lo) * sp_unif(&e->rng);
    e->t = 0; e->stage_t = 0.0; e->prev_stage = 0; e->prev_target = 0;
    for (d = 0; d < SP_N_DET; d++) { e->occ[d] = 0; e->since_on[d] = SP_CAP_S; e->since_off[d] = SP_CAP_S; }
    memset(e->onset, 0, sizeof(e->onset));
    e->hist_pos = 0;
    for (g = 0; g < SP_N_GROUPS; g++) { e->called[g] = SP_RECALL[g]; e->wait[g] = 0.0; }
    e->calls = 0; e->checkin = 0;
    memset(&e->ep, 0, sizeof(e->ep));
    e->reward = 0.0f; e->done = 0; e->queued = 0;
    e->rec_seen = 0;
    sp_write_obs(e);
    sp_write_mask(e);
}

/* ------------------------------------------------------------------ demand (generator g1) */

static void sp_arrivals(SPEnv *e) {
    TSSim *S = e->S;
    double hour = fmod((double)e->hour0 + S->t / 3600.0, 24.0);
    int h = (int)hour, m, n = 0, i, j;
    for (m = 0; m < SP_N_MOVES; m++) {
        double lam = SP_RATE[e->weekend][h][m] / 3600.0 * e->scale;
        int k = lam > 0.0 ? sp_poisson(&e->rng, lam) : 0;
        while (k-- > 0 && n < SP_MAX_NEW) {
            TSArrival *a = &e->nbuf[n++];
            memset(a, 0, sizeof(*a));
            a->t = S->t + sp_unif(&e->rng);
            a->move = m; a->kind = SP_MOVE_KIND[m]; a->len = SP_MOVE_LEN[m]; a->v0f = SP_MOVE_V0F[m];
            a->T = SP_MOVE_T[m]; a->s0 = SP_MOVE_S0[m]; a->a = SP_MOVE_A[m]; a->b = SP_MOVE_B[m];
            a->det_len = SP_MOVE_DET_LEN[m];
            if (m == SP_MOVE_TRAM_S) { a->stop_exit = 1; a->stop_x = SP_TRAM_S_STOP_X; a->stop_dwell = SP_TRAM_S_DWELL; }
            if (m == SP_MOVE_TRAM_N) {
                a->stop_x = SP_TRAM_N_STOP_X;
                a->stop_until = a->t + SP_TRAM_N_HOLD_LO + (SP_TRAM_N_HOLD_HI - SP_TRAM_N_HOLD_LO) * sp_unif(&e->rng);
            }
        }
    }
    for (i = 1; i < n; i++) {            /* the C core expects arrivals in time order */
        TSArrival x = e->nbuf[i];
        for (j = i - 1; j >= 0 && e->nbuf[j].t > x.t; j--) e->nbuf[j + 1] = e->nbuf[j];
        e->nbuf[j + 1] = x;
    }
    for (i = 0; i < n; i++) if (!ts_push_arrival(S, &e->nbuf[i])) e->ep.refused++;
}

/* ------------------------------------------------------------------ the shield's maximum wait */

static double sp_settle_bound(const SPEnv *e, unsigned int want) {
    /* At most how long a transition begun now to the groups in want takes to settle (ts_stage_control), s: the
     * greens it ends run out their minimum green, then each group it starts waits out its intergreens. Rounded
     * up: never shorter than the real transition. */
    const TSSim *S = e->S;
    const TSPlan *P = &e->P;
    double end[SP_N_GROUPS], t = 0.0;
    int g, h;
    for (h = 0; h < SP_N_GROUPS; h++) {   /* when each group not in want leaves green, s from now (<= 0: already) */
        end[h] = -S->since_green_end[h];
        if ((want >> h) & 1u) continue;
        if (S->sig[h] == TS_GREEN) end[h] = fmax(0.0, P->min_green[h] - S->sig_t[h] - 1.0);
        else if (S->sig[h] == TS_RED_AMBER)   /* committed: it turns green and runs its minimum green */
            end[h] = S->c.red_amber_s - S->sig_t[h] + P->min_green[h];
        else continue;
        t = fmax(t, end[h] + 1.0);
    }
    for (g = 0; g < SP_N_GROUPS; g++) {
        if (!((want >> g) & 1u) || S->sig[g] == TS_GREEN || S->cmd[g]) continue;
        for (h = 0; h < SP_N_GROUPS; h++)
            if (h != g && P->ig[h][g] >= 0 && !((want >> h) & 1u)) t = fmax(t, end[h] + P->ig[h][g]);
    }
    return t + 1.0;
}

static int sp_popcount(unsigned int x) { int n = 0; while (x) { n += (int)(x & 1u); x >>= 1; } return n; }

static int sp_tram_priority(SPEnv *e, int request) {
    /* The real controller's tram priority (the spec: "the shield enforces tram priority as the real controller does").
     * v2, southbound: in January a southbound tram reaching d2 (50 m before the line) found sg12 already green 87 % of
     * the time, and 95 % waited at most 5 s: the controller sees it at d1, 220 m up. It checks in within
     * cfg.tram_checkin_m of the line.
     * v3, northbound: these stand at a platform 5 m before the line, over their loop, so their call says nothing about
     * when they leave. When one left the platform in January (the end of its d7 pulse), sg11 was already green 59 % of
     * the time and 95 % waited at most 19 s. It checks in once released and within cfg.tram_north_m of the line.
     * While a tram is checked in, the shield keeps a stage that serves as many checked-in trams as any stage does, or
     * asks for the one that does (most other called groups first), until the trams have crossed. With one southbound
     * tram this is exactly v2. */
    unsigned int want = e->checkin;
    int k, h, best = -1, best_s = -1, best_n = -1, cur_s;
    if (!want) return request;
    for (k = 0; k < e->P.n_stages; k++) {
        int sv = sp_popcount(e->P.stage_groups[k] & want), cnt = 0;
        if (!sv) continue;
        for (h = 0; h < SP_N_GROUPS; h++) if (((e->P.stage_groups[k] >> h) & 1u) && e->called[h]) cnt++;
        if (sv > best_s || (sv == best_s && cnt > best_n)) { best_s = sv; best_n = cnt; best = k; }
    }
    cur_s = sp_popcount(e->P.stage_groups[e->Z.stage] & want);
    if (cur_s == best_s) {                                          /* served as well as it can be now: keep it */
        if (request >= 0 && sp_popcount(e->P.stage_groups[request] & want) < cur_s) { e->ep.shield_forced++; return -1; }
        return request;
    }
    if (request >= 0 && sp_popcount(e->P.stage_groups[request] & want) == best_s) return request;
    if (best >= 0) { e->ep.shield_forced++; return best; }
    return request;
}

static int sp_shield_request(SPEnv *e, int request) {
    /* 1. the most overdue called group, if any is past its maximum wait and the request does not serve it;
     * 2. a requested transition that does not serve a called group and would still be running when that group
     *    reaches its maximum wait is refused (held): the shield could not act until it settled, and serving the
     *    group would then take a second transition (Codex review of PR 41: 159 s against a 153 s bound);
     * 3. otherwise tram priority (sp_tram_priority), its own requests passing the same check as 2 */
    int g, k, worst = -1, best = -1, best_n = -1;
    double over = 0.0;
    if (e->Z.target != e->Z.stage) return request;          /* a transition is running: nothing to change yet */
    for (g = 0; g < SP_N_GROUPS; g++) {
        double cap = sp_is_tram_group(e, g) ? e->cfg.max_wait_tram_s : e->cfg.max_wait_s;
        if (e->called[g] && e->wait[g] > cap && e->wait[g] - cap > over) { over = e->wait[g] - cap; worst = g; }
    }
    if (worst < 0) {
        unsigned int want;
        double settle;
        request = sp_tram_priority(e, request);
        if (request < 0 || request == e->Z.stage) return request;
        want = e->P.stage_groups[request] & (~e->P.on_call | e->calls);
        settle = -1.0;
        for (g = 0; g < SP_N_GROUPS; g++) {
            double cap = sp_is_tram_group(e, g) ? e->cfg.max_wait_tram_s : e->cfg.max_wait_s;
            if (!e->called[g] || ((want >> g) & 1u) || e->S->sig[g] == TS_GREEN) continue;
            if (settle < 0.0) settle = sp_settle_bound(e, want);
            if (e->wait[g] + settle > cap) { e->ep.shield_forced++; return -1; }
        }
        return request;
    }
    k = request >= 0 ? request : e->Z.stage;
    if ((e->P.stage_groups[k] >> worst) & 1u) return request;
    for (k = 0; k < e->P.n_stages; k++) {                   /* the stage serving it and most other overdue groups */
        int cnt = 0;
        if (!((e->P.stage_groups[k] >> worst) & 1u)) continue;
        for (g = 0; g < SP_N_GROUPS; g++) {
            double cap = sp_is_tram_group(e, g) ? e->cfg.max_wait_tram_s : e->cfg.max_wait_s;
            if (((e->P.stage_groups[k] >> g) & 1u) && e->called[g] && e->wait[g] > cap) cnt++;
        }
        if (cnt > best_n) { best_n = cnt; best = k; }
    }
    if (best >= 0 && best != request) { e->ep.shield_forced++; return best; }
    return request;
}

/* ------------------------------------------------------------------ what the controller reads */

static void sp_read_loops(SPEnv *e) {
    TSSim *S = e->S;
    int d;
    e->hist_pos = (e->hist_pos + 1) % SP_HIST;
    for (d = 0; d < SP_N_DET; d++) {
        unsigned char now = (unsigned char)(S->det_now[d] | (S->det_any[d] & (unsigned char)!S->det_prev[d]));
        unsigned char on = (unsigned char)(now && !e->occ[d]);
        e->onset[e->hist_pos][d] = on;
        if (now && !e->occ[d]) e->since_on[d] = 0.0;
        else if (e->since_on[d] < SP_CAP_S) e->since_on[d] += 1.0;
        if (!now && e->occ[d]) e->since_off[d] = 0.0;
        else if (e->since_off[d] < SP_CAP_S) e->since_off[d] += 1.0;
        e->occ[d] = now;
    }
}

static void sp_update_calls(SPEnv *e) {
    TSSim *S = e->S;
    int g, m, i;
    unsigned int calls = 0, checkin = 0;
    for (m = 0; m < SP_N_MOVES; m++) {   /* tram request: a tram on its approach that has not crossed the line */
        int lane = S->c.move_from[m], grp = S->c.move_group[m];
        if (SP_MOVE_KIND[m] != 2 || grp < 0) continue;
        for (i = 0; i < S->lane_n[lane]; i++) {
            const TSVeh *v = &S->veh[S->lane_veh[lane][i]];
            if (v->move != m) continue;
            calls |= 1u << grp;
            if (m == SP_MOVE_TRAM_S && e->cfg.tram_checkin_m > 0.0 && S->c.lane_len[lane] - v->s <= e->cfg.tram_checkin_m)
                checkin |= 1u << grp;
            if (m == SP_MOVE_TRAM_N && e->cfg.tram_north_m > 0.0 && S->c.lane_len[lane] - v->s <= e->cfg.tram_north_m
                    && !sp_held(S, v))
                checkin |= 1u << grp;
        }
    }
    e->calls = calls;
    e->checkin = checkin;
    for (g = 0; g < SP_N_GROUPS; g++) {
        int green = S->sig[g] == TS_GREEN;
        if (sp_is_tram_group(e, g)) e->called[g] = (int)((calls >> g) & 1u);
        else if (!SP_RECALL[g]) {
            int d;
            if (green) e->called[g] = 0;
            for (d = 0; d < SP_N_DET; d++) if (((SP_CALL_LOOPS[g] >> d) & 1u) && e->occ[d] && !green) e->called[g] = 1;
        }
        if (e->called[g] && !green) e->wait[g] += 1.0;
        else e->wait[g] = 0.0;
        if (e->wait[g] > e->ep.max_wait) e->ep.max_wait = e->wait[g];
    }
}

static void sp_write_obs(SPEnv *e) {
    TSSim *S = e->S;
    float *o = e->obs;
    int d, g, k, w, i = 0;
    double hour = fmod((double)e->hour0 + S->t / 3600.0, 24.0);
    for (d = 0; d < SP_N_DET; d++) {
        int n5 = 0, n15 = 0, n60 = 0;
        for (w = 0; w < SP_HIST; w++) {
            int age = (e->hist_pos - w + SP_HIST) % SP_HIST;   /* w seconds ago */
            if (!e->onset[age][d]) continue;
            n60++;
            if (w < 15) n15++;
            if (w < 5) n5++;
        }
        o[i++] = (float)e->occ[d];
        o[i++] = (float)(e->since_on[d] / SP_CAP_S);
        o[i++] = (float)(e->since_off[d] / SP_CAP_S);
        o[i++] = (float)fmin(1.0, n5 * 2.0 / 5.0);
        o[i++] = (float)fmin(1.0, n15 * 2.0 / 15.0);
        o[i++] = (float)fmin(1.0, n60 * 2.0 / 60.0);
    }
    for (g = 0; g < SP_N_GROUPS; g++) {
        for (k = 0; k < 4; k++) o[i++] = (float)(S->sig[g] == k);
        o[i++] = (float)(fmin(S->sig_t[g], SP_CAP_S) / SP_CAP_S);
    }
    for (k = 0; k < SP_N_STAGES; k++) o[i++] = (float)(e->Z.stage == k);
    for (k = 0; k < SP_N_STAGES; k++) o[i++] = (float)(e->Z.target == k);
    o[i++] = (float)(fmin(e->stage_t, SP_CAP_S) / SP_CAP_S);
    o[i++] = (float)(e->Z.target != e->Z.stage);
    for (g = 0, k = 0; g < SP_N_GROUPS && k < SP_N_ONCALL; g++)
        if (sp_is_tram_group(e, g)) { o[i++] = (float)((e->calls >> g) & 1u); k++; }
    while (k++ < SP_N_ONCALL) o[i++] = 0.0f;
    o[i++] = (float)sin(2.0 * SP_PI * hour / 24.0);
    o[i++] = (float)cos(2.0 * SP_PI * hour / 24.0);
    o[i++] = (float)e->weekend;
}

static void sp_write_mask(SPEnv *e) {
    int k, settled = e->Z.target == e->Z.stage;
    e->mask[0] = 1;
    for (k = 0; k < SP_N_STAGES; k++) e->mask[k + 1] = (unsigned char)(settled && k != e->Z.stage);
}

/* ------------------------------------------------------------------ one step */

static void sp_step(SPEnv *e, int action) {
    TSSim *S = e->S;
    int request, l, i, g, n_cap = 0;
    long ov0 = e->Z.overrides;
    if (action < 0 || action >= SP_N_ACT || !e->mask[action]) { e->ep.illegal++; action = 0; }
    request = action - 1;
    request = sp_shield_request(e, request);
    ts_stage_control(S, &e->P, &e->Z, request, e->calls);
    e->ep.overrides += e->Z.overrides - ov0;
    if (!e->ext_demand) sp_arrivals(e);
    ts_step(S);
    {
        long c0 = e->Z.conflicts, v0 = e->Z.ig_violations;
        ts_audit(S, &e->P, &e->Z);
        e->ep.conflicts += e->Z.conflicts - c0;
        e->ep.ig_violations += e->Z.ig_violations - v0;
    }
    for (i = e->rec_seen; i < S->rec_n; i++) {             /* vehicles that left the network this second */
        const TSRecord *r = &S->rec[i];
        double dly = r->t_exit - r->t_arr - e->ff[r->move];
        if (r->kind == 2) { e->ep.tram_delay_sum += dly; e->ep.n_tram_exit++; }
        else { e->ep.delay_sum += dly; e->ep.n_exit++; e->ep.stops += r->stops; }
    }
    if (e->ext_demand) e->rec_seen = S->rec_n;              /* the harness drains them (spx_drain_records) */
    else S->rec_n = 0;
    sp_read_loops(e);
    sp_update_calls(e);
    if (e->Z.stage != e->prev_stage || e->Z.target != e->prev_target) e->stage_t = 0.0;
    else e->stage_t += 1.0;
    e->prev_stage = e->Z.stage; e->prev_target = e->Z.target;
    e->queued = 0;                                          /* the reward: queues the policy never sees */
    for (l = 0; l < S->c.n_lanes; l++) {
        if (S->c.lane_kind[l] == TS_EXIT) continue;
        for (i = 0; i < S->lane_n[l]; i++) {
            const TSVeh *v = &S->veh[S->lane_veh[l][i]];
            const TSVeh *ahead = i > 0 ? &S->veh[S->lane_veh[l][i - 1]] : NULL;
            if (v->v < e->cfg.crawl_v && !sp_dwelling(S, v, ahead)) e->queued++;
        }
    }
    for (i = 0; i < S->arr_n; i++)                          /* and those due but held outside a full lane */
        if (S->arr[(S->arr_head + i) % TS_MAX_ARR].t <= S->t) e->queued++;
    for (g = 0; g < SP_N_GROUPS; g++) if (e->called[g] && e->wait[g] > e->cfg.soft_cap_s) n_cap++;
    e->reward = (float)(-e->cfg.w_queue * e->queued - e->cfg.w_cap * n_cap);
    e->ep.episode_return += e->reward;
    e->t++;
    e->ep.episode_length = (double)e->t;
    e->done = e->t >= e->cfg.episode_s;
    sp_write_obs(e);
    sp_write_mask(e);
}

#endif /* SP_CORE_H */
