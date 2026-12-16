/* signalpilot.h: the SignalPilot env for PufferLib 5.0 (pinned in shared/traffic/puffer/PUFFERLIB_COMMIT).
 *
 * link.sh puts this folder at ocean/signalpilot and signalpilot.ini at config/signalpilot.ini in a PufferLib
 * checkout; PufferLib 5.0 compiles the env in (./build.sh signalpilot), so there is no binding.c. All the logic is
 * in sp_core.h, shared with the Python harness and the browser build; this file only maps it onto PufferLib's
 * Env, Agent and Log.
 */
#include <stdlib.h>
#include "raylib.h"
typedef float obs_t;
#include "pufferenv.h"
#include "sp_core.h"

#define OBS_SIZE SP_OBS_SIZE
#define NUM_ATNS 1
#define ACT_SIZES {SP_N_ACT}

struct Log {   /* every field is summed over finished episodes and divided by n */
    float perf;            /* 1 / (1 + mean car and bicycle control delay / 30 s) */
    float score;           /* minus the mean control delay, s */
    float episode_return;
    float episode_length;
    float delay_s;
    float tram_delay_s;    /* includes platform dwell */
    float stops_per_veh;
    float throughput;      /* cars and bicycles out per hour */
    float override_share;  /* steps in which stage control held a request (minimum greens, transitions) */
    float shield_share;    /* steps in which the maximum-wait shield replaced the request */
    float max_wait_s;
    float illegal;         /* masked actions taken (should stay 0) */
    float conflicts;       /* safety audit (must stay 0) */
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;
    unsigned int rng;
    SPEnv *sp;
};
typedef Env SignalPilot;

static void sp_puf_write(SignalPilot *env) {
    SPEnv *e = env->sp;
    memcpy(env->agents[0].observations, e->obs, sizeof(float) * SP_OBS_SIZE);
    if (env->agents[0].action_mask) memcpy(env->agents[0].action_mask, e->mask, SP_N_ACT);
}

void puf_init(Env *env, Dict *kwargs) {
    SPConfig c;
    sp_default_config(&c);
    c.episode_s = (int)dict_get(kwargs, "episode_s");
    c.crawl_v = dict_get(kwargs, "crawl_v");
    c.w_queue = dict_get(kwargs, "w_queue");
    c.w_cap = dict_get(kwargs, "w_cap");
    c.soft_cap_s = dict_get(kwargs, "soft_cap_s");
    c.max_wait_s = dict_get(kwargs, "max_wait_s");
    c.max_wait_tram_s = dict_get(kwargs, "max_wait_tram_s");
    c.tram_checkin_m = dict_get(kwargs, "tram_checkin_m");
    c.tram_north_m = dict_get(kwargs, "tram_north_m");
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
    env->sp = sp_alloc();
    if (!env->sp) { fprintf(stderr, "signalpilot: out of memory\n"); exit(1); }
    /* train1 seeds start at 1000 (docs/signalpilot-spec.md); PufferLib numbers its envs 0, 1, ... in env->rng */
    sp_init(env->sp, &c, (uint64_t)dict_get(kwargs, "seed") * 1000003ULL + (uint64_t)env->rng);
}

void puf_reset(Env *env) {
    sp_reset(env->sp);
    sp_puf_write(env);
}

void puf_step(Env *env) {
    SPEnv *e = env->sp;
    sp_step(e, (int)env->agents[0].actions[0]);
    env->agents[0].rewards[0] = e->reward;
    env->agents[0].terminals[0] = (float)e->done;
    if (e->done) {
        const SPStats *s = &e->ep;
        double d = s->n_exit ? s->delay_sum / s->n_exit : 0.0;
        env->log.perf += (float)(1.0 / (1.0 + d / 30.0));
        env->log.score += (float)(-d);
        env->log.episode_return += (float)s->episode_return;
        env->log.episode_length += (float)s->episode_length;
        env->log.delay_s += (float)d;
        env->log.tram_delay_s += (float)(s->n_tram_exit ? s->tram_delay_sum / s->n_tram_exit : 0.0);
        env->log.stops_per_veh += (float)(s->n_exit ? (double)s->stops / s->n_exit : 0.0);
        env->log.throughput += (float)(s->n_exit * 3600.0 / s->episode_length);
        env->log.override_share += (float)((double)s->overrides / s->episode_length);
        env->log.shield_share += (float)((double)s->shield_forced / s->episode_length);
        env->log.max_wait_s += (float)s->max_wait;
        env->log.illegal += (float)s->illegal;
        env->log.conflicts += (float)(s->conflicts + s->ig_violations);
        env->log.n += 1.0f;
        sp_reset(e);
    }
    sp_puf_write(env);
}

void puf_render(Env *env) {   /* a text panel: stage, signals, loops, queue */
    SPEnv *e = env->sp;
    char line[256];
    int g, d, y = 20;
    static const Color STATE[4] = {{200, 40, 40, 255}, {230, 160, 30, 255}, {40, 190, 80, 255}, {240, 200, 40, 255}};
    if (!IsWindowReady()) { InitWindow(720, 420, "SignalPilot"); SetTargetFPS(10); }
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    BeginDrawing();
    ClearBackground((Color){12, 18, 24, 255});
    snprintf(line, sizeof(line), "t %.0f s  hour %d  stage %s -> %s  queued %d  reward %.3f", e->S->t, e->hour0,
             SP_STAGE_NAMES[e->Z.stage], SP_STAGE_NAMES[e->Z.target], e->queued, e->reward);
    DrawText(line, 20, y, 18, RAYWHITE);
    y += 40;
    for (g = 0; g < SP_N_GROUPS; g++) {
        DrawRectangle(20 + 55 * g, y, 40, 40, STATE[e->S->sig[g] & 3]);
        DrawText(SP_GROUP_NAMES[g], 22 + 55 * g, y + 46, 14, RAYWHITE);
    }
    y += 90;
    for (d = 0; d < SP_N_DET; d++) {
        DrawRectangle(20 + 55 * d, y, 40, 20, e->occ[d] ? RAYWHITE : DARKGRAY);
        DrawText(SP_DET_NAMES[d], 26 + 55 * d, y + 26, 14, RAYWHITE);
    }
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env *env) {
    if (IsWindowReady()) CloseWindow();
    sp_free(env->sp);
    env->sp = NULL;
}

void puf_log(Log *log, Dict *out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "delay_s", log->delay_s);
    dict_set(out, "tram_delay_s", log->tram_delay_s);
    dict_set(out, "stops_per_veh", log->stops_per_veh);
    dict_set(out, "throughput", log->throughput);
    dict_set(out, "override_share", log->override_share);
    dict_set(out, "shield_share", log->shield_share);
    dict_set(out, "max_wait_s", log->max_wait_s);
    dict_set(out, "illegal", log->illegal);
    dict_set(out, "conflicts", log->conflicts);
    dict_set(out, "n", log->n);
}
