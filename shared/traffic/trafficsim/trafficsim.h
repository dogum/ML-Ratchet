/* TrafficSim: a microscopic signalised-intersection simulator. The only stepping code on the traffic platform.
 *
 * Plain C99, header only, no allocation: every array has a fixed capacity, so one TSSim is a flat block of memory
 * that Python (ctypes), a PufferLib env and an emscripten build can all hold.
 *
 * Physics (trafficsim-physics-p0.2). p0.1: a vehicle crossing the stop line keeps covering an approach loop until its
 * rear clears it. p0.2: the vehicle behind it follows that rear, whatever the signal or its own movement; the
 * overlap audit measures gaps across the stop line; and the amber test counts the jam distance s0:
 *  - Car-following: Intelligent Driver Model (Treiber, Hennecke & Helbing 2000), interaction term as published.
 *    Above the desired speed the free-road term is IIDM's (Treiber & Kesting 2013, ch. 11), which brakes at most b,
 *    so a vehicle entering a slower street slows smoothly instead of at -6 m/s^2.
 *  - Ballistic update (Treiber & Kanagaraj 2015) on a 0.1 s physics step, 10 per 1 s decision step. Accelerations
 *    are computed for every vehicle from the state at the start of the substep, then applied in vehicle-slot order.
 *  - Lanes are one-dimensional. Approach lanes end at a stop line; each movement crosses a box of fixed length onto
 *    an exit lane. There are no lane changes (turning lanes are fixed; the upstream sorting zone is outside the
 *    model). A vehicle crosses the stop line only if, once inserted on the exit lane, the vehicle behind it would
 *    not need to brake harder than b_safe (a MOBIL-style safety criterion).
 *  - Signals: red -> red-amber -> green -> amber -> red, in whole seconds. At amber, each vehicle that has not yet
 *    decided stops if it can within b_comf (v^2 / 2 b_comf <= distance to the stop line - s0, since the IDM stops
 *    s0 short of the line), otherwise goes.
 *  - Loop detectors: zones on a lane. A loop is occupied while the part of a vehicle it can see (det_len from the
 *    front; p1: 18 m of a tram, fitted on d2) overlaps it, including a vehicle whose front has
 *    already crossed the stop line. Each decision step reports
 *    `any` (occupied at the end of any substep in that second) and `now` (occupied at the end of the second).
 *  - Ledger: arrived = waiting + present + exited, exactly, every substep.
 *
 * Determinism: only +, -, *, / and sqrt (all correctly rounded in IEEE 754), no pow/exp, no FMA contraction
 * (build with -ffp-contract=off; MSVC /fp:precise without /arch:AVX2), and a fixed update order.
 */
#ifndef TRAFFICSIM_H
#define TRAFFICSIM_H

#include <math.h>
#include <string.h>

#define TS_VERSION "trafficsim-physics-p1"
#define TS_MAX_LANES 24
#define TS_MAX_MOVES 32
#define TS_MAX_GROUPS 16
#define TS_MAX_DET 16
#define TS_MAX_VEH 768
#define TS_MAX_PER_LANE 256
#define TS_MAX_ARR 1024
#define TS_MAX_REC 1024
#define TS_MAX_STAGES 8
#define TS_SUBSTEPS 10

enum { TS_RED = 0, TS_RED_AMBER = 1, TS_GREEN = 2, TS_AMBER = 3 };
enum { TS_APPROACH = 0, TS_EXIT = 1, TS_FEED = 2 };
enum { TS_UNDECIDED = 0, TS_GO = 1, TS_STOP = 2 };

typedef struct {
    int n_lanes, n_moves, n_groups, n_det;
    int lane_kind[TS_MAX_LANES];        /* TS_APPROACH, TS_EXIT or TS_FEED */
    double lane_len[TS_MAX_LANES];      /* m */
    double lane_vmax[TS_MAX_LANES];     /* speed limit, m/s; a vehicle's desired speed is its factor times this */
    int lane_up[TS_MAX_LANES];          /* p1: the feeder lane upstream of this approach lane, -1 none. A feeder is one
                                         * lane that splits into the approach lanes naming it (a flare): each vehicle
                                         * goes on into the approach lane of its movement, single file until then */
    int move_from[TS_MAX_MOVES];        /* approach lane */
    int move_to[TS_MAX_MOVES];          /* exit lane */
    int move_group[TS_MAX_MOVES];       /* signal group; -1 = unsignalised */
    double move_box[TS_MAX_MOVES];      /* m, stop line to the start of the exit lane */
    double move_vturn[TS_MAX_MOVES];    /* m/s, speed cap through the box (0 = none) */
    int det_lane[TS_MAX_DET];
    double det_x0[TS_MAX_DET];          /* m, upstream edge of the loop in lane coordinates */
    double det_len[TS_MAX_DET];         /* m */
    double amber_s, red_amber_s;        /* s, whole seconds */
    double b_comf;                      /* m/s^2, dilemma-zone stopping deceleration */
    double b_safe;                      /* m/s^2, merge safety criterion */
    double b_max;                       /* m/s^2, physical braking limit */
} TSConfig;

typedef struct {
    double t;                           /* scheduled arrival at the upstream end, s */
    int move, kind;                     /* kind: 0 car, 1 bike, 2 tram, 3 heavy (free for the harness) */
    double len, v0f, T, s0, a, b;       /* v0f: desired speed as a factor of the lane speed limit */
    /* p1, a platform stop (trams): halt with the front at stop_x (m in the lane's coordinates; on the exit lane if
     * stop_exit) and leave once t >= stop_until (s) and it has stood stop_dwell s there. stop_x <= 0: no stop */
    double stop_x, stop_until, stop_dwell;
    double det_len;                     /* p1: the length loops see, from the front (m); <= 0: the whole vehicle */
    int stop_exit;
} TSArrival;

typedef struct {
    int live, id, move, kind, lane, decided, stopped, stops;
    double s, v, acc, len, v0f, T, s0, a, b;
    double t_arr, t_enter, t_stopline;
    double stop_x, stop_until, stop_dwell, stop_t0, det_len;   /* stop_t0: when it came to rest there, -1 before */
    int stop_exit;
} TSVeh;

typedef struct {   /* one exited vehicle */
    int id, move, kind, stops;
    double t_arr, t_enter, t_stopline, t_exit, v0f;
} TSRecord;

typedef struct {
    TSConfig c;
    double t;                           /* s, = nsub / TS_SUBSTEPS (no accumulated rounding) */
    long step;                          /* decision steps done */
    long nsub;                          /* physics substeps done */
    int sig[TS_MAX_GROUPS];             /* TS_RED ... */
    double sig_t[TS_MAX_GROUPS];        /* s in the current state */
    int cmd[TS_MAX_GROUPS];             /* 1 = want green, 0 = want red */
    TSVeh veh[TS_MAX_VEH];
    int lane_veh[TS_MAX_LANES][TS_MAX_PER_LANE];   /* slots, front (largest s) first */
    int lane_n[TS_MAX_LANES];
    TSArrival arr[TS_MAX_ARR];          /* ring buffer, sorted by t by the harness */
    int arr_head, arr_n;
    TSRecord rec[TS_MAX_REC];           /* exited vehicles; the harness drains them */
    int rec_n;
    long n_pushed, n_entered, n_exited; /* arrivals ledger: pushed = entered + queued + refused */
    long n_refused, n_lost, n_rec_dropped;  /* refused: arrival buffer full; lost: lane list full (never expected) */
    double acc[TS_MAX_VEH];             /* scratch: accelerations of one substep */
    double since_green_end[TS_MAX_GROUPS];  /* s since the group last left green (1e9 if never green) */
    int exit_claim[TS_MAX_LANES];       /* slot + 1 of the committed vehicle that owns this exit lane's entry; 0 none */
    long n_forced;                      /* crossings refused at the stop line after the vehicle could not stop (held) */
    int next_id;
    unsigned char det_any[TS_MAX_DET], det_now[TS_MAX_DET], det_prev[TS_MAX_DET];
    double min_gap;                     /* smallest bumper gap seen, m */
    long n_emergency;                   /* substeps where a vehicle braked at b_max */
    int ledger_ok;
    int n_waiting_lane[TS_MAX_LANES];   /* arrivals due but not yet admitted, per approach lane */
} TSSim;

/* ------------------------------------------------------------------ physics */

static double ts_idm(const TSVeh *v, double v0, double gap, double dv) {
    /* IDM acceleration with IIDM's free term above v0. gap: bumper-to-bumper m; dv = v - v_leader. */
    double a = v->a, vv = v->v, acc_free;
    if (v0 <= 0.0) v0 = 0.1;
    if (vv <= v0) {
        double r = vv / v0, r2 = r * r;
        acc_free = a * (1.0 - r2 * r2);
    } else {
        /* IIDM: -b (1 - (v0/v)^(a*delta/b)); with delta = 4 the exponent is 4a/b. We use the exponent rounded to the
         * nearest integer >= 1 (so only multiplications are needed); for a = 1, b = 1.5 that is 3 instead of 2.67. */
        int k = (int)(4.0 * a / v->b + 0.5), i;
        double q = v0 / vv, p = 1.0;
        if (k < 1) k = 1;
        for (i = 0; i < k; i++) p *= q;
        acc_free = -v->b * (1.0 - p);
    }
    if (gap >= 1e9) return acc_free;
    {
        double sstar = vv * v->T + vv * dv / (2.0 * sqrt(a * v->b));
        double z;
        if (sstar < 0.0) sstar = 0.0;
        sstar += v->s0;
        if (gap <= 0.01) return -1e9;          /* caller clamps to -b_max */
        z = sstar / gap;
        return acc_free - a * z * z;
    }
}

static double ts_desired_speed(const TSConfig *c, const TSVeh *v) {
    double vlim = c->lane_vmax[v->lane];
    int m = v->move;
    double vt = c->move_vturn[m];
    if (c->lane_kind[v->lane] == TS_APPROACH || c->lane_kind[v->lane] == TS_FEED) {
        /* anticipate the exit street's limit and the turn cap near the stop line (from a feeder: past its end) */
        double dist = c->lane_len[v->lane] - v->s;
        if (c->lane_kind[v->lane] == TS_FEED) dist += c->lane_len[c->move_from[m]];
        double vexit = c->lane_vmax[c->move_to[m]];
        double vnext = vexit < vlim ? vexit : vlim;
        if (vt > 0.0 && vt < vnext) vnext = vt;
        if (vnext < vlim) {
            double need = (v->v0f * vlim * v->v0f * vlim - v->v0f * vnext * v->v0f * vnext) / (2.0 * v->b) + 5.0;
            if (dist < need) vlim = vnext;
        }
    } else if (v->s < 0.0 && vt > 0.0 && vt < vlim) {
        vlim = vt;                                     /* in the box */
    }
    return v->v0f * vlim;
}

/* ------------------------------------------------------------------ lanes */

static void ts_lane_remove(TSSim *S, int lane, int slot) {
    int n = S->lane_n[lane], i, j = -1;
    for (i = 0; i < n; i++) if (S->lane_veh[lane][i] == slot) { j = i; break; }
    if (j < 0) return;
    for (i = j; i < n - 1; i++) S->lane_veh[lane][i] = S->lane_veh[lane][i + 1];
    S->lane_n[lane] = n - 1;
}

static int ts_lane_insert(TSSim *S, int lane, int slot) {
    /* keep the list ordered by position, front first; ties keep the existing vehicle ahead */
    int n = S->lane_n[lane], i, k = n;
    double s = S->veh[slot].s;
    if (n >= TS_MAX_PER_LANE) return 0;
    for (i = 0; i < n; i++) if (S->veh[S->lane_veh[lane][i]].s < s) { k = i; break; }
    for (i = n; i > k; i--) S->lane_veh[lane][i] = S->lane_veh[lane][i - 1];
    S->lane_veh[lane][k] = slot;
    S->lane_n[lane] = n + 1;
    return 1;
}

/* vehicles on exit lane `lane` just ahead of and just behind exit-lane position x (front of the inserted vehicle) */
static void ts_neighbours(const TSSim *S, int lane, double x, int *ahead, int *behind) {
    int n = S->lane_n[lane], i;
    *ahead = -1; *behind = -1;
    for (i = 0; i < n; i++) {
        int k = S->lane_veh[lane][i];
        if (S->veh[k].s >= x) *ahead = k;
        else { *behind = k; break; }
    }
}

/* ------------------------------------------------------------------ setup */

static void ts_init(TSSim *S, const TSConfig *c) {
    int g;
    memset(S, 0, sizeof(*S));
    S->c = *c;
    for (g = 0; g < TS_MAX_GROUPS; g++) { S->sig[g] = TS_RED; S->cmd[g] = 0; S->since_green_end[g] = 1e9; }
    S->min_gap = 1e9;
    S->ledger_ok = 1;
}

static int ts_push_arrival(TSSim *S, const TSArrival *a) {
    int k;
    S->n_pushed++;
    if (S->arr_n >= TS_MAX_ARR) { S->n_refused++; return 0; }
    k = (S->arr_head + S->arr_n) % TS_MAX_ARR;
    S->arr[k] = *a;
    S->arr_n++;
    return 1;
}

static void ts_set_cmd(TSSim *S, const int *cmd) {
    int g;
    for (g = 0; g < S->c.n_groups; g++) S->cmd[g] = cmd[g] ? 1 : 0;
}

/* force a signal state (replay start, tests) */
static void ts_force_signal(TSSim *S, int g, int state) { S->sig[g] = state; S->sig_t[g] = 0.0; }

/* ------------------------------------------------------------------ one substep */

static int ts_crossing_rear(const TSSim *S, int lane, double *rear, double *vrear);
static int ts_feed_rear(const TSSim *S, int feed, double *rear, double *vrear);

static void ts_admit(TSSim *S) {
    /* Move due arrivals onto their approach lanes, in time order. Blocked ones stay queued (outside the network,
     * keeping their scheduled time, so the wait counts as delay); one blocked lane does not block others. */
    int i, n = S->arr_n, w = 0, l;
    for (l = 0; l < TS_MAX_LANES; l++) S->n_waiting_lane[l] = 0;
    for (i = 0; i < n; i++) {
        int k = (S->arr_head + i) % TS_MAX_ARR;
        TSArrival a = S->arr[k];
        int lane = S->c.move_from[a.move], slot = TS_MAX_VEH, ok = 1, fed = 0, have = 0;
        double gap = 0.0, vlead = 0.0;
        if (S->c.lane_up[lane] >= 0) { lane = S->c.lane_up[lane]; fed = 1; }   /* p1: a flare's single lane first */
        double vin = a.v0f * S->c.lane_vmax[lane];
        if (a.t > S->t || S->n_waiting_lane[lane] > 0) ok = 0;   /* not due, or an earlier one on this lane waits */
        /* what the new vehicle (front at s = 0) would follow: the lane's last vehicle; on an empty lane, the rear of a
         * vehicle longer than the lane that has moved on but still reaches back over the entry point (Codex review of
         * PR 41: on a 20 m approach a 36 m tram's rear still covered the entry after its front crossed the stop line,
         * and a car was admitted inside it). Its rear is in this lane's coordinates and may be negative. */
        if (ok && S->lane_n[lane] > 0) {
            TSVeh *tail = &S->veh[S->lane_veh[lane][S->lane_n[lane] - 1]];
            gap = tail->s - tail->len; vlead = tail->v; have = 1;
        } else if (ok) {
            have = fed ? ts_feed_rear(S, lane, &gap, &vlead) : ts_crossing_rear(S, lane, &gap, &vlead);
        }
        if (have) {
            if (gap < a.s0 + vin * a.T * 0.5) ok = 0;
            /* the lane's own tail caps the entry speed wherever it is (p0); a rear does not, so lanes longer than
             * their vehicles keep p1's traffic exactly (the cap moved actuated's validation delay by 0.01 s) */
            if (S->lane_n[lane] > 0 && vin > vlead + 2.0) vin = vlead + 2.0;
            if (ok) {   /* p1: and no faster than lets it follow that within its comfortable braking */
                TSVeh nv;
                memset(&nv, 0, sizeof(nv));
                nv.a = a.a; nv.b = a.b; nv.T = a.T; nv.s0 = a.s0; nv.v = vin;
                while (nv.v > vlead && ts_idm(&nv, a.v0f * S->c.lane_vmax[lane], gap, nv.v - vlead) < -a.b)
                    nv.v = nv.v - 0.5 > vlead ? nv.v - 0.5 : vlead;
                vin = nv.v;
            }
        }
        if (ok) {
            for (slot = 0; slot < TS_MAX_VEH; slot++) if (!S->veh[slot].live) break;
            if (slot == TS_MAX_VEH || S->lane_n[lane] >= TS_MAX_PER_LANE) ok = 0;
        }
        if (!ok) {
            if (a.t <= S->t) S->n_waiting_lane[lane]++;
            S->arr[(S->arr_head + w) % TS_MAX_ARR] = a;          /* compact in place, order kept */
            w++;
            continue;
        }
        {
            TSVeh *v = &S->veh[slot];
            memset(v, 0, sizeof(*v));
            v->live = 1; v->id = S->next_id++; v->move = a.move; v->kind = a.kind; v->lane = lane;
            v->len = a.len; v->v0f = a.v0f; v->T = a.T; v->s0 = a.s0; v->a = a.a; v->b = a.b;
            v->stop_x = a.stop_x; v->stop_until = a.stop_until; v->stop_dwell = a.stop_dwell; v->stop_t0 = -1.0;
            v->stop_exit = a.stop_exit;
            v->det_len = (a.det_len > 0.0 && a.det_len < a.len) ? a.det_len : a.len;
            v->s = 0.0; v->v = vin; v->t_arr = a.t; v->t_enter = S->t; v->t_stopline = -1.0;
            ts_lane_insert(S, lane, slot);
            S->n_entered++;
        }
    }
    S->arr_n = w;
}

static int ts_is_front(const TSSim *S, int k) {
    /* the vehicle next to reach its stop line: the front of an approach lane, or the front of a feeder whose
     * vehicle's approach lane is empty (p1) */
    const TSVeh *v = &S->veh[k];
    int kind = S->c.lane_kind[v->lane];
    if (kind == TS_APPROACH && S->lane_n[v->lane] == 0 && S->c.lane_up[v->lane] >= 0) {
        int f = S->c.lane_up[v->lane];   /* a feeder's front, passed in at its place in this lane (ts_leader) */
        return S->lane_n[f] > 0 && S->lane_veh[f][0] == k;
    }
    if (S->lane_n[v->lane] == 0 || S->lane_veh[v->lane][0] != k) return 0;
    if (kind == TS_APPROACH) return 1;
    if (kind == TS_FEED) return S->lane_n[S->c.move_from[v->move]] == 0;
    return 0;
}

static int ts_claim_valid(TSSim *S, int to) {
    int k = S->exit_claim[to] - 1;
    const TSVeh *v;
    if (k < 0) return 0;
    v = &S->veh[k];
    if (!v->live || S->c.move_to[v->move] != to || !ts_is_front(S, k)) { S->exit_claim[to] = 0; return 0; }
    return 1;
}

static int ts_may_cross(TSSim *S, int slot) {
    /* signal + merge check for a vehicle that is the front of its approach lane */
    TSVeh *v = &S->veh[slot];
    const TSConfig *c = &S->c;
    int g = c->move_group[v->move];
    double dist = c->lane_len[v->lane] - v->s;
    if (g >= 0) {
        int st = S->sig[g];
        /* the IDM stops a vehicle s0 short of the line, so that is the distance it has to stop in (p0.2) */
        if (st == TS_AMBER && v->decided == TS_UNDECIDED)
            v->decided = (v->v * v->v / (2.0 * c->b_comf) <= dist - v->s0) ? TS_STOP : TS_GO;
        if (st == TS_GREEN) v->decided = TS_UNDECIDED;
        else if (v->decided != TS_GO) return 0;      /* red, red-amber, or amber and able to stop */
        /* a vehicle that committed at amber keeps going through the all-red */
    }
    {   /* merge: would the exit-lane vehicle behind the insertion point have to brake harder than b_safe? */
        int to = c->move_to[v->move], ah, bh;
        double x = -c->move_box[v->move];
        if (ts_claim_valid(S, to) && S->exit_claim[to] != slot + 1) return 0;   /* yield to a committed vehicle */
        {   /* p1: and to a vehicle from another approach that is already in the box on its way to the same exit lane
             * and whose rear has not yet passed this entry point (a right turner and a left turner joining one lane) */
            int i;
            for (i = 0; i < S->lane_n[to]; i++) {
                const TSVeh *w = &S->veh[S->lane_veh[to][i]];
                if (w->s - w->len < x && c->move_from[w->move] != v->lane) return 0;
            }
        }
        ts_neighbours(S, to, x, &ah, &bh);
        /* the vehicle ahead on the exit lane is followed as the leader (ts_leader); the transfer guard holds a
         * crossing that would overlap it */
        if (bh >= 0) {
            TSVeh *w = &S->veh[bh];
            double gap = (x - v->len) - w->s, acc;
            if (gap <= 0.0) return 0;
            acc = ts_idm(w, ts_desired_speed(c, w), gap, w->v - v->v);
            if (acc < -c->b_safe) return 0;
        }
    }
    return 1;
}

static int ts_crossing_rear(const TSSim *S, int lane, double *rear, double *vrear) {
    /* A vehicle that has crossed the stop line from `lane` but whose rear is still on it: its rear position in the
     * approach lane's coordinates (the nearest one if several) and its speed. Returns 0 if there is none (p0.2). */
    const TSConfig *c = &S->c;
    int e, i, found = 0;
    for (e = 0; e < c->n_lanes; e++) {
        if (c->lane_kind[e] != TS_EXIT) continue;
        for (i = S->lane_n[e] - 1; i >= 0; i--) {          /* from the back: crossing vehicles are last */
            const TSVeh *w = &S->veh[S->lane_veh[e][i]];
            double r;
            if (w->s - w->len >= 0.0) break;                /* rear already on the exit lane */
            if (c->move_from[w->move] != lane) continue;
            r = c->lane_len[lane] + c->move_box[w->move] + w->s - w->len;
            if (r < c->lane_len[lane] && (!found || r < *rear)) { *rear = r; *vrear = w->v; found = 1; }
        }
    }
    return found;
}

static void ts_stop_point(const TSSim *S, TSVeh *v, double *gap, double *vlead) {
    /* p1: a vehicle with a platform stop (a tram) treats a standing obstacle s0 past the stop point as a leader, so it
     * halts with its front at stop_x, until it is released; the harder of that and its other leader wins. Called
     * once per vehicle per substep (from ts_leader), which also notes when it came to rest at the stop. */
    double g, v0;
    if (v->stop_x <= 0.0 || S->c.lane_kind[v->lane] != (v->stop_exit ? TS_EXIT : TS_APPROACH)) return;
    if (v->s >= v->stop_x + v->s0) return;                             /* already past it */
    if (v->stop_t0 < 0.0 && v->v < 0.01 && v->stop_x - v->s < 1.0) v->stop_t0 = S->t;
    if (S->t >= v->stop_until && (v->stop_dwell <= 0.0 || (v->stop_t0 >= 0.0 && S->t - v->stop_t0 >= v->stop_dwell)))
        return;                                                         /* released */
    g = v->stop_x + v->s0 - v->s; v0 = ts_desired_speed(&S->c, v);
    if (ts_idm(v, v0, g, v->v) < ts_idm(v, v0, *gap, v->v - *vlead)) { *gap = g; *vlead = 0.0; }
}

static int ts_feed_rear(const TSSim *S, int feed, double *rear, double *vrear) {
    /* p1: a vehicle that has left the feeder but whose rear still overhangs the feeder's end: that rear in the
     * feeder's coordinates (the nearest one) and its speed. 0 if none. The vehicle is on one of the feeder's approach
     * lanes, or, if it is longer than that lane, already across the stop line on an exit lane (Codex review of PR 41:
     * a 36 m tram on a 5 m flare dropped out of this scan once its front crossed, and a car taking the other branch
     * ran into its rear). Every follower on the feeder sees it, whichever branch it takes. */
    const TSConfig *c = &S->c;
    int a, e, i, found = 0;
    for (a = 0; a < c->n_lanes; a++) {
        const TSVeh *w;
        double r;
        if (c->lane_up[a] != feed || S->lane_n[a] == 0) continue;
        w = &S->veh[S->lane_veh[a][S->lane_n[a] - 1]];          /* only a lane's last vehicle can overhang */
        r = c->lane_len[feed] + w->s - w->len;
        if (r < c->lane_len[feed] && (!found || r < *rear)) { *rear = r; *vrear = w->v; found = 1; }
    }
    for (e = 0; e < c->n_lanes; e++) {
        if (c->lane_kind[e] != TS_EXIT) continue;
        for (i = S->lane_n[e] - 1; i >= 0; i--) {                /* from the back: crossing vehicles are last */
            const TSVeh *w = &S->veh[S->lane_veh[e][i]];
            double r;
            if (w->s - w->len >= 0.0) break;                     /* rear already on the exit lane */
            a = c->move_from[w->move];
            if (c->lane_up[a] != feed) continue;
            r = c->lane_len[feed] + c->lane_len[a] + c->move_box[w->move] + w->s - w->len;
            if (r < c->lane_len[feed] && (!found || r < *rear)) { *rear = r; *vrear = w->v; found = 1; }
        }
    }
    return found;
}

static void ts_front_leader(TSSim *S, int slot, int lane, double *gap, double *vlead);

static void ts_leader(TSSim *S, int lane, int idx, double *gap, double *vlead) {
    /* gap and leader speed for the vehicle at position idx of lane's list */
    const TSConfig *c = &S->c;
    int slot = S->lane_veh[lane][idx];
    TSVeh *v = &S->veh[slot];
    *gap = 1e9; *vlead = 0.0;
    if (idx > 0) {
        TSVeh *l = &S->veh[S->lane_veh[lane][idx - 1]];
        *gap = l->s - l->len - v->s; *vlead = l->v;
        ts_stop_point(S, v, gap, vlead);
        return;
    }
    if (c->lane_kind[lane] == TS_EXIT) { ts_stop_point(S, v, gap, vlead); return; }
    if (c->lane_kind[lane] == TS_FEED) {
        /* p1: the front of a feeder follows the last vehicle of its own approach lane; if that lane is empty it is
         * the next vehicle to reach the stop line and is handled as the front of that lane, at its position there
         * (negative, upstream of the lane's start). Either way it never runs into a rear overhanging the split. */
        int to = c->move_from[v->move];
        double Lf = c->lane_len[lane], rear = 0.0, vrear = 0.0;
        if (S->lane_n[to] > 0) {
            TSVeh *l = &S->veh[S->lane_veh[to][S->lane_n[to] - 1]];
            *gap = (Lf - v->s) + (l->s - l->len); *vlead = l->v;
        } else {
            double s_keep = v->s;
            v->s = s_keep - Lf; v->lane = to;
            ts_front_leader(S, slot, to, gap, vlead);
            v->s = s_keep; v->lane = lane;
        }
        if (ts_feed_rear(S, lane, &rear, &vrear)) {
            double v0 = ts_desired_speed(c, v);
            if (ts_idm(v, v0, rear - v->s, v->v - vrear) < ts_idm(v, v0, *gap, v->v - *vlead)) {
                *gap = rear - v->s; *vlead = vrear;
            }
        }
        return;
    }
    if (c->lane_kind[lane] == TS_APPROACH) ts_front_leader(S, slot, lane, gap, vlead);
}

static void ts_front_leader(TSSim *S, int slot, int lane, double *gap, double *vlead) {
    /* the front vehicle of an approach lane: the stop line, the exit lane, rears still crossing (v->s and v->lane are
     * this lane's; a feeder's front vehicle is passed in at its position in its approach lane) */
    const TSConfig *c = &S->c;
    TSVeh *v = &S->veh[slot];
    {
        double dist = c->lane_len[lane] - v->s, rear = 0.0, vrear = 0.0;
        int blocked = !ts_may_cross(S, slot);
        if (!blocked) {   /* a vehicle that can no longer stop comfortably claims the exit lane's entry until it crosses */
            int to = c->move_to[v->move];
            double reach = v->v / TS_SUBSTEPS + 0.5 * v->a / (TS_SUBSTEPS * TS_SUBSTEPS) + 0.01;
            if (dist <= v->v * v->v / (2.0 * c->b_safe) + reach) {
                if (ts_claim_valid(S, to) && S->exit_claim[to] != slot + 1) blocked = 1;
                else S->exit_claim[to] = slot + 1;
            }
        }
        if (blocked) { *gap = dist; *vlead = 0.0; }
        else {   /* green and room: follow the exit-lane vehicle ahead of the entry point */
            int to = c->move_to[v->move], ah, bh;
            double x = -c->move_box[v->move];
            ts_neighbours(S, to, x, &ah, &bh);
            if (ah >= 0) {
                TSVeh *l = &S->veh[ah];
                *gap = (l->s - l->len) - (v->s - c->lane_len[lane] + x); *vlead = l->v;
            }
        }
        /* and never into the rear of a vehicle that has crossed but still overhangs the stop line (p0.2). Of the two
         * obstacles (that rear, and the stop line or exit-lane leader), follow the one that asks for the harder
         * braking, so a red line just past a moving rear is braked for in time. */
        if (ts_crossing_rear(S, lane, &rear, &vrear)) {
            double v0 = ts_desired_speed(c, v);
            if (ts_idm(v, v0, rear - v->s, v->v - vrear) < ts_idm(v, v0, *gap, v->v - *vlead)) {
                *gap = rear - v->s; *vlead = vrear;
            }
        }
        ts_stop_point(S, v, gap, vlead);
    }
}

static void ts_substep(TSSim *S, double dt) {
    const TSConfig *c = &S->c;
    int lane, i;
    double *acc = S->acc;
    ts_admit(S);
    /* 1. accelerations from the current state */
    for (lane = 0; lane < c->n_lanes; lane++) {
        for (i = 0; i < S->lane_n[lane]; i++) {
            int slot = S->lane_veh[lane][i];
            TSVeh *v = &S->veh[slot];
            double gap, vl, a;
            ts_leader(S, lane, i, &gap, &vl);
            if (i == 0 && (c->lane_kind[lane] == TS_APPROACH || c->lane_kind[lane] == TS_FEED) &&
                v->s >= c->lane_len[lane] && v->v == 0.0 && gap <= 0.0) {
                acc[slot] = 0.0;             /* held past the line (or a feeder's end) by the guard: wait without braking */
                continue;
            }
            a = ts_idm(v, ts_desired_speed(c, v), gap, v->v - vl);
            if (a < -c->b_max) { a = -c->b_max; if (v->v > 0.0) S->n_emergency++; }   /* p1: moving ones only */
            acc[slot] = a;
            if (gap < 1e8 && i > 0 && gap < S->min_gap) S->min_gap = gap;
        }
    }
    /* 2. ballistic update, in slot order */
    for (i = 0; i < TS_MAX_VEH; i++) {
        TSVeh *v = &S->veh[i];
        double a, vn;
        if (!v->live) continue;
        a = acc[i];
        vn = v->v + a * dt;
        if (vn < 0.0) {                      /* stops within the step */
            v->s += -0.5 * v->v * v->v / a;
            vn = 0.0;
        } else {
            v->s += v->v * dt + 0.5 * a * dt * dt;
        }
        v->v = vn; v->acc = a;
        if (!v->stopped && v->v < 0.5) { v->stopped = 1; v->stops++; }
        else if (v->stopped && v->v > 2.0) v->stopped = 0;
    }
    S->nsub++;
    S->t = (double)S->nsub / TS_SUBSTEPS;
    /* 3. transfers: approach -> exit across the stop line; exit lanes -> out */
    for (lane = 0; lane < c->n_lanes; lane++) {
        if (c->lane_kind[lane] == TS_APPROACH) {
            while (S->lane_n[lane] > 0) {
                int slot = S->lane_veh[lane][0];
                TSVeh *v = &S->veh[slot];
                double over = v->s - c->lane_len[lane];
                int to = c->move_to[v->move], ah, bh, clear = 1;
                if (over < 0.0) break;
                {   /* last guard: never insert a vehicle into another one; hold it at the stop line instead */
                    double x = -c->move_box[v->move] + over;
                    ts_neighbours(S, to, x, &ah, &bh);
                    if (ah >= 0 && S->veh[ah].s - S->veh[ah].len < x) clear = 0;
                    if (bh >= 0) {   /* and the follower must be able to stay behind it within b_max */
                        TSVeh *w = &S->veh[bh];
                        double g = x - v->len - w->s;
                        if (g <= 0.0 || ts_idm(w, ts_desired_speed(c, w), g, w->v - v->v) < -c->b_max) clear = 0;
                    }
                }
                if (!clear) {
                    v->v = 0.0; S->n_forced++;   /* held where it is, just past the line, until the entry clears */
                    break;
                }
                if (S->exit_claim[to] == slot + 1) S->exit_claim[to] = 0;
                ts_lane_remove(S, lane, slot);
                v->lane = c->move_to[v->move];
                v->s = -c->move_box[v->move] + over;
                v->t_stopline = S->t;
                if (!ts_lane_insert(S, v->lane, slot)) { v->live = 0; S->n_lost++; }
            }
        } else if (c->lane_kind[lane] == TS_FEED) {
            /* p1: the end of a feeder: on into the vehicle's approach lane, behind that lane's last vehicle */
            while (S->lane_n[lane] > 0) {
                int slot = S->lane_veh[lane][0];
                TSVeh *v = &S->veh[slot];
                double over = v->s - c->lane_len[lane];
                int to = c->move_from[v->move];
                if (over < 0.0) break;
                if (S->lane_n[to] > 0) {   /* guard: never into that vehicle; hold at the split instead */
                    TSVeh *l = &S->veh[S->lane_veh[to][S->lane_n[to] - 1]];
                    if (l->s - l->len <= over) { v->s = c->lane_len[lane]; v->v = 0.0; S->n_forced++; break; }
                }
                ts_lane_remove(S, lane, slot);
                v->lane = to;
                v->s = over;
                if (!ts_lane_insert(S, to, slot)) { v->live = 0; S->n_lost++; }
            }
        } else {
            while (S->lane_n[lane] > 0) {
                int slot = S->lane_veh[lane][0];
                TSVeh *v = &S->veh[slot];
                if (v->s - v->len < c->lane_len[lane]) break;
                ts_lane_remove(S, lane, slot);
                if (S->rec_n < TS_MAX_REC) {
                    TSRecord *r = &S->rec[S->rec_n++];
                    r->id = v->id; r->move = v->move; r->kind = v->kind; r->stops = v->stops;
                    r->t_arr = v->t_arr; r->t_enter = v->t_enter; r->t_stopline = v->t_stopline;
                    r->t_exit = S->t; r->v0f = v->v0f;
                } else S->n_rec_dropped++;
                v->live = 0;
                S->n_exited++;
            }
        }
    }
    /* 4. bumper gaps after the move (the overlap check), and the ledger */
    {
        long present = 0;
        for (lane = 0; lane < c->n_lanes; lane++) {
            present += S->lane_n[lane];
            for (i = 1; i < S->lane_n[lane]; i++) {
                TSVeh *l = &S->veh[S->lane_veh[lane][i - 1]], *f = &S->veh[S->lane_veh[lane][i]];
                double g = l->s - l->len - f->s;
                if (g < S->min_gap) S->min_gap = g;
            }
            if (c->lane_kind[lane] == TS_FEED && S->lane_n[lane] > 0) {       /* and across a feeder's end (p1) */
                TSVeh *f = &S->veh[S->lane_veh[lane][0]];
                int to = c->move_from[f->move];
                double rear, vr;
                if (S->lane_n[to] > 0) {
                    TSVeh *l = &S->veh[S->lane_veh[to][S->lane_n[to] - 1]];
                    double g = c->lane_len[lane] + l->s - l->len - f->s;
                    if (g < S->min_gap) S->min_gap = g;
                }
                if (ts_feed_rear(S, lane, &rear, &vr) && rear - f->s < S->min_gap) S->min_gap = rear - f->s;
            }
            if (c->lane_kind[lane] == TS_APPROACH && S->lane_n[lane] > 0) {   /* across the stop line too */
                double rear, vr;
                if (ts_crossing_rear(S, lane, &rear, &vr)) {
                    double g = rear - S->veh[S->lane_veh[lane][0]].s;
                    if (g < S->min_gap) S->min_gap = g;
                }
            }
        }
        if (S->n_entered != S->n_exited + present + S->n_lost) S->ledger_ok = 0;
        if (S->n_pushed != S->n_entered + S->arr_n + S->n_refused) S->ledger_ok = 0;
    }
    /* 5. loops */
    {
        int d;
        for (d = 0; d < c->n_det; d++) {
            int ln = c->det_lane[d], occ = 0;
            double x0 = c->det_x0[d], x1 = x0 + c->det_len[d];
            for (i = 0; i < S->lane_n[ln]; i++) {
                TSVeh *v = &S->veh[S->lane_veh[ln][i]];
                if (v->s > x0 && v->s - v->det_len < x1) { occ = 1; break; }
                if (v->s < x0) break;
            }
            /* a vehicle whose front has crossed the stop line still covers an approach loop until its rear clears it
             * (p0.1; in p0 a 36 m tram left a loop by the stop line 2.5 s early) */
            if (!occ && c->lane_kind[ln] == TS_APPROACH) {
                int e;
                for (e = 0; e < c->n_lanes && !occ; e++) {
                    if (c->lane_kind[e] != TS_EXIT) continue;
                    for (i = S->lane_n[e] - 1; i >= 0; i--) {   /* from the back: crossing vehicles are last */
                        TSVeh *v = &S->veh[S->lane_veh[e][i]];
                        if (v->s - v->len >= 0.0) break;        /* rear already on the exit lane */
                        if (c->move_from[v->move] == ln &&
                            c->lane_len[ln] + c->move_box[v->move] + v->s - v->det_len < x1) { occ = 1; break; }
                    }
                }
            }
            if (!occ && c->lane_kind[ln] == TS_FEED) {   /* p1: past the split, the detected part still over the loop */
                int a, e;
                for (a = 0; a < c->n_lanes && !occ; a++) {
                    if (c->lane_up[a] != ln) continue;
                    for (i = S->lane_n[a] - 1; i >= 0; i--) {
                        TSVeh *v = &S->veh[S->lane_veh[a][i]];
                        if (v->s - v->len >= 0.0) break;        /* rear already past the split */
                        if (c->lane_len[ln] + v->s > x0 && c->lane_len[ln] + v->s - v->det_len < x1) { occ = 1; break; }
                    }
                }
                for (e = 0; e < c->n_lanes && !occ; e++) {     /* or past the stop line too (as ts_feed_rear) */
                    if (c->lane_kind[e] != TS_EXIT) continue;
                    for (i = S->lane_n[e] - 1; i >= 0; i--) {
                        TSVeh *v = &S->veh[S->lane_veh[e][i]];
                        int a2 = c->move_from[v->move];
                        double xf;
                        if (v->s - v->len >= 0.0) break;        /* rear already on the exit lane */
                        if (c->lane_up[a2] != ln) continue;
                        xf = c->lane_len[ln] + c->lane_len[a2] + c->move_box[v->move] + v->s;
                        if (xf > x0 && xf - v->det_len < x1) { occ = 1; break; }
                    }
                }
            }
            S->det_now[d] = (unsigned char)occ;
            if (occ) S->det_any[d] = 1;
        }
    }
}

/* ------------------------------------------------------------------ signals and the decision step */

static void ts_signals(TSSim *S) {
    int g;
    const TSConfig *c = &S->c;
    for (g = 0; g < c->n_groups; g++) {
        int st = S->sig[g];
        S->sig_t[g] += 1.0;
        if (st != TS_GREEN) S->since_green_end[g] += 1.0;
        switch (st) {
        case TS_RED:
            if (S->cmd[g]) { S->sig[g] = c->red_amber_s > 0.0 ? TS_RED_AMBER : TS_GREEN; S->sig_t[g] = 0.0; }
            break;
        case TS_RED_AMBER:
            if (S->sig_t[g] >= c->red_amber_s) { S->sig[g] = TS_GREEN; S->sig_t[g] = 0.0; }
            break;
        case TS_GREEN:
            if (!S->cmd[g]) {
                S->sig[g] = c->amber_s > 0.0 ? TS_AMBER : TS_RED; S->sig_t[g] = 0.0; S->since_green_end[g] = 0.0;
            }
            break;
        case TS_AMBER:
            if (S->sig_t[g] >= c->amber_s) { S->sig[g] = TS_RED; S->sig_t[g] = 0.0; }
            break;
        }
    }
}

/* One decision step (1 s): update signals from cmd, then 10 physics substeps. */
static void ts_step(TSSim *S) {
    int k, d;
    double dt = 1.0 / TS_SUBSTEPS;
    ts_signals(S);
    for (d = 0; d < S->c.n_det; d++) { S->det_prev[d] = S->det_now[d]; S->det_any[d] = 0; }
    for (k = 0; k < TS_SUBSTEPS; k++) ts_substep(S, dt);
    S->step++;
}

/* ------------------------------------------------------------------ queries */

static long ts_present(const TSSim *S) {
    long n = 0; int l;
    for (l = 0; l < S->c.n_lanes; l++) n += S->lane_n[l];
    return n;
}

/* Free-flow travel time of a lone vehicle on a movement (signals ignored), s. It starts where ts_admit puts an
 * arrival: on the feeder when the approach lane has one (p1), else on the approach lane. */
static double ts_free_flow_time(const TSConfig *c, int move, double v0f, double a, double b, double len) {
    TSVeh v;
    double t = 0.0, dt = 1.0 / TS_SUBSTEPS;
    int lane = c->move_from[move], to = c->move_to[move], it;
    memset(&v, 0, sizeof(v));
    v.move = move; v.lane = c->lane_up[lane] >= 0 ? c->lane_up[lane] : lane;
    v.v0f = v0f; v.a = a; v.b = b; v.len = len; v.T = 1.0; v.s0 = 2.0;
    v.v = v0f * c->lane_vmax[v.lane];
    for (it = 0; it < 2000000; it++) {
        double acc = ts_idm(&v, ts_desired_speed(c, &v), 1e9, 0.0), vn;
        vn = v.v + acc * dt;
        if (vn < 0.0) vn = 0.0;
        v.s += v.v * dt + 0.5 * acc * dt * dt; v.v = vn; t += dt;
        if (c->lane_kind[v.lane] == TS_FEED && v.s >= c->lane_len[v.lane]) {   /* the feeder's end, as ts_substep */
            v.s -= c->lane_len[v.lane];
            v.lane = lane;
        } else if (v.lane == lane && v.s >= c->lane_len[lane]) {
            v.s = -c->move_box[move] + (v.s - c->lane_len[lane]);
            v.lane = to;
        } else if (v.lane == to && v.s - v.len >= c->lane_len[to]) {
            return t;
        }
    }
    return -1.0;
}

/* ------------------------------------------------------------------ stage control with the shield */

typedef struct {
    int n_stages;
    unsigned int stage_groups[TS_MAX_STAGES];   /* bit g set: group g is green in this stage */
    int ig[TS_MAX_GROUPS][TS_MAX_GROUPS];       /* intergreen i -> j, s (end of green i to start of green j); -1 = compatible */
    int min_green[TS_MAX_GROUPS];               /* s */
    unsigned int on_call;                       /* groups served only when called (trams) */
} TSPlan;

typedef struct {
    int stage;          /* current (or last completed) stage */
    int target;         /* stage being moved to; == stage when settled */
    long overrides;     /* decision steps in which the shield changed the request */
    long conflicts;     /* conflicting green pairs seen (must stay 0) */
    long ig_violations; /* group turned green before an intergreen had elapsed (must stay 0) */
} TSStageState;

/* Turn a stage request (or -1 = hold) into per-group commands, enforcing minimum greens and intergreens.
 * calls: bit g set when an on-call group has a call. Returns 1 if the shield changed the request. */
static int ts_stage_control(TSSim *S, const TSPlan *P, TSStageState *Z, int request, unsigned int calls) {
    int g, h, ng = S->c.n_groups, changed = 0;
    unsigned int want;
    if (request >= 0 && request < P->n_stages && request != Z->target) {
        if (Z->target != Z->stage) changed = 1;   /* mid-transition: finish the current one first */
        else Z->target = request;
    }
    want = P->stage_groups[Z->target] & (~P->on_call | calls);
    /* end greens that are not wanted, once their minimum green has run */
    for (g = 0; g < ng; g++) {
        if (!(want >> g & 1u) && S->sig[g] == TS_GREEN && S->cmd[g]) {
            if (S->sig_t[g] + 1.0 >= P->min_green[g]) S->cmd[g] = 0;
            else changed = 1;
        }
        if (!(want >> g & 1u) && S->sig[g] == TS_RED) S->cmd[g] = 0;
        /* a group in red-amber is committed: it turns green and runs its minimum green */
    }
    /* start wanted greens once every conflicting group has been out of green for its intergreen */
    for (g = 0; g < ng; g++) {
        int ok = 1;
        if (!(want >> g & 1u) || S->cmd[g]) continue;
        for (h = 0; h < ng; h++) {
            int ig = P->ig[h][g];
            if (h == g || ig < 0) continue;
            if (S->sig[h] == TS_GREEN || S->sig[h] == TS_RED_AMBER || S->cmd[h]) { ok = 0; break; }
            /* the group turns green red_amber_s after cmd; it needs since_green_end(h) >= ig at that moment */
            if (S->since_green_end[h] + 1.0 + S->c.red_amber_s < (double)ig) { ok = 0; break; }
        }
        if (ok) S->cmd[g] = 1;
    }
    /* settled when every wanted group is green or commanded, and nothing unwanted is still green */
    {
        int settled = 1;
        for (g = 0; g < ng; g++) {
            if ((want >> g & 1u) && !S->cmd[g]) settled = 0;
            if (!(want >> g & 1u) && S->sig[g] == TS_GREEN) settled = 0;
        }
        if (settled) Z->stage = Z->target;
    }
    if (changed) Z->overrides++;
    return changed;
}

/* Safety audit after ts_step: no conflicting greens, no intergreen shorter than the plan's. */
static void ts_audit(const TSSim *S, const TSPlan *P, TSStageState *Z) {
    int g, h, ng = S->c.n_groups;
    for (g = 0; g < ng; g++) {
        if (S->sig[g] != TS_GREEN) continue;
        for (h = 0; h < ng; h++) {
            if (h == g || P->ig[h][g] < 0) continue;
            if (S->sig[h] == TS_GREEN && h < g) Z->conflicts++;
            if (S->sig_t[g] == 0.0 && S->since_green_end[h] < (double)P->ig[h][g]) Z->ig_violations++;
        }
    }
}

#endif /* TRAFFICSIM_H */
