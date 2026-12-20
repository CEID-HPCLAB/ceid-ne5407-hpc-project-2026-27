/* Sequential k-means (Lloyd's algorithm). COMPLETE: this is the reference
 * for correctness and the baseline for speedups. Do not optimize it; write
 * your OpenACC version in kmeans_acc.c (README, Section 15.3).
 *
 *   ./bin/kmeans_seq -i data/blobs_1M.kmf -k 64 -n 20 -o results/seq
 */
#include "common.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Assign every point to its nearest centroid (squared Euclidean distance).
 * Ties go to the centroid with the lower index. */
static void assign(int64_t n, int64_t d, int k,
                   const float *restrict x, const float *restrict c,
                   int *restrict label)
{
    for (int64_t i = 0; i < n; i++) {
        float best = FLT_MAX;
        int   best_c = 0;
        for (int cc = 0; cc < k; cc++) {
            float dist = 0.0f;
            for (int64_t j = 0; j < d; j++) {
                const float diff = x[i * d + j] - c[(int64_t)cc * d + j];
                dist += diff * diff;
            }
            if (dist < best) {
                best = dist;
                best_c = cc;
            }
        }
        label[i] = best_c;
    }
}

/* Move every centroid to the mean of its points. A centroid with no points
 * keeps its position. Sums are accumulated in double precision. */
static void update(int64_t n, int64_t d, int k,
                   const float *restrict x, const int *restrict label,
                   float *restrict c, double *restrict sum, int64_t *restrict count)
{
    memset(sum, 0, (size_t)k * (size_t)d * sizeof(double));
    memset(count, 0, (size_t)k * sizeof(int64_t));

    for (int64_t i = 0; i < n; i++) {
        const int l = label[i];
        count[l]++;
        for (int64_t j = 0; j < d; j++)
            sum[(int64_t)l * d + j] += x[i * d + j];
    }
    for (int cc = 0; cc < k; cc++) {
        if (count[cc] == 0) continue;
        for (int64_t j = 0; j < d; j++)
            c[(int64_t)cc * d + j] = (float)(sum[(int64_t)cc * d + j] / (double)count[cc]);
    }
}

int main(int argc, char **argv)
{
    options_t opt;
    parse_options(argc, argv, &opt);

    timings_t t = {0};
    double t0 = wtime();
    dataset_t ds;
    read_dataset(opt.input, opt.n_max, &ds);
    t.t_read = wtime() - t0;

    const int64_t n = ds.n, d = ds.d;
    const int k = opt.k;
    float   *c     = malloc((size_t)k * (size_t)d * sizeof(float));
    double  *sum   = malloc((size_t)k * (size_t)d * sizeof(double));
    int64_t *count = malloc((size_t)k * sizeof(int64_t));
    int     *label = malloc((size_t)n * sizeof(int));
    if (!c || !sum || !count || !label) {
        fprintf(stderr, "error: out of memory\n");
        return EXIT_FAILURE;
    }
    init_centroids(&ds, k, c);

    const double t_loop = wtime();
    for (int it = 0; it < opt.iters; it++) {
        double ta = wtime();
        assign(n, d, k, ds.x, c, label);
        double tb = wtime();
        update(n, d, k, ds.x, label, c, sum, count);
        double tc = wtime();
        t.t_assign += tb - ta;
        t.t_update += tc - tb;
        if (opt.verbose)
            fprintf(stderr, "iter %3d  inertia %.10e\n", it, inertia(&ds, k, c, label));
    }
    t.t_total = wtime() - t_loop;

    /* Labels of the final centroids, for checking (not timed). */
    assign(n, d, k, ds.x, c, label);
    const double J = inertia(&ds, k, c, label);
    report("seq", &opt, &ds, &t, J);
    if (opt.output) write_results(opt.output, &ds, k, c, label);

    free(c); free(sum); free(count); free(label);
    free_dataset(&ds);
    return EXIT_SUCCESS;
}
