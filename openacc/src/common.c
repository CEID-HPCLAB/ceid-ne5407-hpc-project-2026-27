/* Common code for all k-means versions. COMPLETE. See common.h. */
#define _POSIX_C_SOURCE 200809L
#include "common.h"

#include <float.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *msg, const char *arg)
{
    fprintf(stderr, "error: %s%s%s\n", msg, arg ? ": " : "", arg ? arg : "");
    exit(EXIT_FAILURE);
}

double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s -i data.kmf -k K [-n iters] [-N max_points] [-o prefix] [-v]\n"
        "  -i  input file (.kmf)            -k  number of clusters\n"
        "  -n  iterations (default 20)      -N  use the first N points only\n"
        "  -o  write <prefix>.centroids and <prefix>.labels\n"
        "  -v  print the inertia after every iteration (slow: host side)\n", prog);
    exit(EXIT_FAILURE);
}

void parse_options(int argc, char **argv, options_t *opt)
{
    memset(opt, 0, sizeof *opt);
    opt->iters = 20;
    int ch;
    while ((ch = getopt(argc, argv, "i:o:N:k:n:vh")) != -1) {
        switch (ch) {
        case 'i': opt->input = optarg; break;
        case 'o': opt->output = optarg; break;
        case 'N': opt->n_max = atoll(optarg); break;
        case 'k': opt->k = atoi(optarg); break;
        case 'n': opt->iters = atoi(optarg); break;
        case 'v': opt->verbose = 1; break;
        default:  usage(argv[0]);
        }
    }
    if (!opt->input || opt->k <= 0 || opt->iters <= 0) usage(argv[0]);
}

void read_dataset(const char *path, int64_t n_max, dataset_t *ds)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    int64_t hdr[2];
    if (fread(hdr, sizeof(int64_t), 2, f) != 2) die("cannot read header of", path);
    if (hdr[0] <= 0 || hdr[1] <= 0 || hdr[1] > 4096) die("bad header in", path);
    ds->d = hdr[1];
    ds->n = (n_max > 0 && n_max < hdr[0]) ? n_max : hdr[0];
    size_t count = (size_t)ds->n * (size_t)ds->d;
    ds->x = malloc(count * sizeof(float));
    if (!ds->x) die("out of memory reading", path);
    if (fread(ds->x, sizeof(float), count, f) != count) die("file too short", path);
    fclose(f);
}

void free_dataset(dataset_t *ds)
{
    free(ds->x);
    ds->x = NULL;
}

void init_centroids(const dataset_t *ds, int k, float *c)
{
    if (k > ds->n) die("k is larger than the number of points", NULL);
    memcpy(c, ds->x, (size_t)k * (size_t)ds->d * sizeof(float));
}

double inertia(const dataset_t *ds, int k, const float *c, const int *label)
{
    const int64_t n = ds->n, d = ds->d;
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const int l = label[i];
        if (l < 0 || l >= k) die("label out of range", NULL);
        double s = 0.0;
        for (int64_t j = 0; j < d; j++) {
            const double diff = (double)ds->x[i * d + j] - (double)c[(int64_t)l * d + j];
            s += diff * diff;
        }
        sum += s;
    }
    return sum;
}

void write_results(const char *prefix, const dataset_t *ds, int k,
                   const float *c, const int *label)
{
    char path[4096];
    snprintf(path, sizeof path, "%s.centroids", prefix);
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fwrite(c, sizeof(float), (size_t)k * (size_t)ds->d, f);
    fclose(f);

    snprintf(path, sizeof path, "%s.labels", prefix);
    f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fwrite(label, sizeof(int), (size_t)ds->n, f);
    fclose(f);
}

void report(const char *impl, const options_t *opt, const dataset_t *ds,
            const timings_t *t, double final_inertia)
{
    printf("{\"impl\": \"%s\", \"input\": \"%s\", \"n\": %lld, \"d\": %lld, "
           "\"k\": %d, \"iters\": %d, \"t_read\": %.6f, \"t_total\": %.6f, "
           "\"t_assign\": %.6f, \"t_update\": %.6f, \"t_transfer\": %.6f, "
           "\"t_per_iter\": %.6f, \"inertia\": %.10e}\n",
           impl, opt->input, (long long)ds->n, (long long)ds->d, opt->k,
           opt->iters, t->t_read, t->t_total, t->t_assign, t->t_update,
           t->t_transfer, t->t_total / opt->iters, final_inertia);
    fflush(stdout);
}
