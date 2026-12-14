/* check_libm.c: the env's only calls that are not correctly rounded IEEE operations, evaluated on every input the env
 * can give them (sin, cos) or on a dense sample (exp), so the native and the browser builds can be compared.
 *   check_libm out.bin
 * trafficsim.h uses only +, -, *, / and sqrt, which IEEE 754 rounds exactly. sp_core.h adds fmod, fmin and fmax (also
 * exact) and three libm functions that are not: exp (sp_poisson, the arrivals), sin and cos (sp_write_obs, the clock
 * features). glibc and the browser's libm (emscripten's musl) implement these differently, so their last bit can
 * differ. This writes, as float64, exactly what the env computes:
 *   1. sin and cos of the clock for every start hour 0-23 and every second t = 0 ... 86,400 of an episode (24 h,
 *      24 times longer than one); both the double and the float the observation keeps;
 *   2. exp(-lam) for each of the 624 (day type, hour, movement) mean rates, at 4,096 demand scales drawn as sp_reset
 *      draws them (splitmix64 seed 1) plus every scale the browser sandbox can fix (k / 100 for k = 70 ... 140).
 * check_wasm.py builds this natively and with emscripten and compares the two outputs bit for bit. */
#include <stdio.h>
#include "../puffer/signalpilot/sp_core.h"

int main(int argc, char **argv) {
    FILE *o;
    int h0, t, w, h, m, i;
    uint64_t rng = 1;
    if (argc != 2) { fprintf(stderr, "usage: check_libm out.bin\n"); return 2; }
    o = fopen(argv[1], "wb");
    if (!o) return 3;
    for (h0 = 0; h0 < 24; h0++)
        for (t = 0; t <= 86400; t++) {
            double hour = fmod((double)h0 + (double)t / 3600.0, 24.0);   /* as sp_write_obs, with S->t = t */
            double v[4];
            v[0] = sin(2.0 * SP_PI * hour / 24.0);
            v[1] = cos(2.0 * SP_PI * hour / 24.0);
            v[2] = (double)(float)v[0];
            v[3] = (double)(float)v[1];
            fwrite(v, 8, 4, o);
        }
    for (w = 0; w < 2; w++)
        for (h = 0; h < 24; h++)
            for (m = 0; m < SP_N_MOVES; m++) {
                if (!(SP_RATE[w][h][m] > 0.0)) continue;
                for (i = 0; i < 4096 + 71; i++) {
                    double scale = i < 4096 ? SP_SCALE_LO + (SP_SCALE_HI - SP_SCALE_LO) * sp_unif(&rng)
                                            : (double)(70 + i - 4096) / 100.0;
                    double lam = SP_RATE[w][h][m] / 3600.0 * scale;            /* as sp_arrivals */
                    double L = exp(-lam);                                       /* as sp_poisson */
                    fwrite(&L, 8, 1, o);
                }
            }
    fclose(o);
    return 0;
}
