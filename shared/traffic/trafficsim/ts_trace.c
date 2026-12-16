/* Determinism driver: run TrafficSim on a binary input file and write every observable to a binary output file.
 *   ts_trace in.bin out.bin
 * in.bin: "TSIN" | int32 version=3 (p1: TSConfig has lane_up; TSArrival has stop_x, stop_until, stop_dwell, det_len,
 *         stop_exit) | TSConfig | int32 n_arr | n_arr x TSArrival | int32 n_steps | int32 n_groups
 *         | n_steps x n_groups int32 commands
 * out.bin: per step: det_any[n_det], det_now[n_det] (uint8), sig[n_groups] (int8); then every exit record
 *          (id int32, t_exit float64, stops int32) as it is drained each step; then the counters.
 * Feeding: all arrivals due by the end of the step are pushed before the step (as the Python harness does). */
#include <stdio.h>
#include <stdlib.h>
#include "trafficsim.h"

static TSSim S;

int main(int argc, char **argv) {
    FILE *f, *o;
    char magic[4];
    int ver, n_arr, n_steps, ng, k, i, d, next = 0;
    TSConfig c;
    TSArrival *arr;
    int *cmd;
    if (argc != 3) { fprintf(stderr, "usage: ts_trace in.bin out.bin\n"); return 2; }
    f = fopen(argv[1], "rb");
    if (!f) return 3;
    if (fread(magic, 1, 4, f) != 4 || fread(&ver, 4, 1, f) != 1 || fread(&c, sizeof(c), 1, f) != 1) return 4;
    if (ver != 3) { fprintf(stderr, "input version %d, need 3\n", ver); return 5; }
    if (fread(&n_arr, 4, 1, f) != 1) return 4;
    arr = (TSArrival *)malloc(sizeof(TSArrival) * (size_t)(n_arr > 0 ? n_arr : 1));
    if ((int)fread(arr, sizeof(TSArrival), (size_t)n_arr, f) != n_arr) return 4;
    if (fread(&n_steps, 4, 1, f) != 1 || fread(&ng, 4, 1, f) != 1) return 4;
    cmd = (int *)malloc(sizeof(int) * (size_t)n_steps * (size_t)ng);
    if ((int)fread(cmd, sizeof(int), (size_t)n_steps * (size_t)ng, f) != n_steps * ng) return 4;
    fclose(f);
    o = fopen(argv[2], "wb");
    if (!o) return 5;
    ts_init(&S, &c);
    for (k = 0; k < n_steps; k++) {
        while (next < n_arr && arr[next].t <= S.t + 1.0 && S.arr_n < TS_MAX_ARR) ts_push_arrival(&S, &arr[next++]);
        ts_set_cmd(&S, cmd + (long)k * ng);
        ts_step(&S);
        fwrite(S.det_any, 1, (size_t)c.n_det, o);
        fwrite(S.det_now, 1, (size_t)c.n_det, o);
        for (i = 0; i < ng; i++) { signed char s = (signed char)S.sig[i]; fwrite(&s, 1, 1, o); }
        for (d = 0; d < S.rec_n; d++) {
            int id = S.rec[d].id, st = S.rec[d].stops;
            double te = S.rec[d].t_exit;
            fwrite(&id, 4, 1, o); fwrite(&te, 8, 1, o); fwrite(&st, 4, 1, o);
        }
        S.rec_n = 0;
    }
    {
        double cnt[6];
        cnt[0] = S.t; cnt[1] = (double)S.n_entered; cnt[2] = (double)S.n_exited; cnt[3] = S.min_gap;
        cnt[4] = (double)S.n_emergency; cnt[5] = (double)S.n_forced;
        fwrite(cnt, 8, 6, o);
    }
    fclose(o);
    free(arr); free(cmd);
    return 0;
}
