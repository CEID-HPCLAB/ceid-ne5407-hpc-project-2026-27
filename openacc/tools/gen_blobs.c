/* Synthetic data: n points in d dimensions drawn from k Gaussian blobs, in
 * random order, written in the .kmf format of src/common.h. COMPLETE.
 *
 *   ./bin/gen_blobs -n 1000000 -d 28 -k 64 -s 1 -o data/blobs_1M.kmf
 *
 * Blob centers are uniform in [-10, 10]^d; every blob has standard
 * deviation sigma (default 1). The true centers are written to
 * <output>.centers. The same seed gives the same file on any machine.
 * Memory use is O(k * d), independent of n.
 */
#define _POSIX_C_SOURCE 200809L
#include <getopt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state;

static uint64_t next_u64(void)          /* splitmix64 */
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(void) { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }

static double normal(void)              /* Box-Muller */
{
    double u1 = uniform01(), u2 = uniform01();
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

int main(int argc, char **argv)
{
    int64_t n = 1000000, d = 28;
    int k = 64;
    uint64_t seed = 1;
    double sigma = 1.0;
    const char *out = NULL;
    int ch;
    while ((ch = getopt(argc, argv, "n:d:k:s:g:o:")) != -1) {
        switch (ch) {
        case 'n': n = atoll(optarg); break;
        case 'd': d = atoll(optarg); break;
        case 'k': k = atoi(optarg); break;
        case 's': seed = strtoull(optarg, NULL, 10); break;
        case 'g': sigma = atof(optarg); break;
        case 'o': out = optarg; break;
        default: goto usage;
        }
    }
    if (!out || n <= 0 || d <= 0 || k <= 0) {
usage:
        fprintf(stderr, "usage: %s -o out.kmf [-n points] [-d dims] [-k blobs] "
                        "[-s seed] [-g sigma]\n", argv[0]);
        return EXIT_FAILURE;
    }

    rng_state = seed;
    float *centers = malloc((size_t)k * (size_t)d * sizeof(float));
    float *row = malloc((size_t)d * sizeof(float));
    for (int64_t i = 0; i < (int64_t)k * d; i++)
        centers[i] = (float)(20.0 * uniform01() - 10.0);

    FILE *f = fopen(out, "wb");
    if (!f) { perror(out); return EXIT_FAILURE; }
    int64_t hdr[2] = {n, d};
    fwrite(hdr, sizeof(int64_t), 2, f);
    /* Points are generated in random blob order, so the file is already
     * shuffled and its first k points are a random sample. */
    for (int64_t i = 0; i < n; i++) {
        const int b = (int)(next_u64() % (uint64_t)k);
        for (int64_t j = 0; j < d; j++)
            row[j] = centers[(int64_t)b * d + j] + (float)(sigma * normal());
        if (fwrite(row, sizeof(float), (size_t)d, f) != (size_t)d) {
            perror(out); return EXIT_FAILURE;
        }
    }
    fclose(f);

    char path[4096];
    snprintf(path, sizeof path, "%s.centers", out);
    f = fopen(path, "wb");
    if (!f) { perror(path); return EXIT_FAILURE; }
    fwrite(centers, sizeof(float), (size_t)k * (size_t)d, f);
    fclose(f);

    fprintf(stderr, "wrote %s: %lld points, %lld dims, %d blobs, %.2f GB\n", out,
            (long long)n, (long long)d, k, (double)n * d * 4 / 1e9);
    free(centers); free(row);
    return EXIT_SUCCESS;
}
