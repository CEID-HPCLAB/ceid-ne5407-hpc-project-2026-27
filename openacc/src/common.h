/* Common code for all k-means versions. COMPLETE: do not change the
 * interface; you may add functions.
 *
 * Data file format (".kmf", little-endian):
 *     int64  n          number of points
 *     int64  d          dimensions
 *     float  x[n * d]   points, row-major: x[i * d + j]
 * The generator tools/gen_blobs writes this format.
 */
#ifndef KMEANS_COMMON_H
#define KMEANS_COMMON_H

#include <stdint.h>

typedef struct {
    int64_t n;          /* points used (may be fewer than in the file) */
    int64_t d;          /* dimensions */
    float  *x;          /* n * d floats, row-major */
} dataset_t;

typedef struct {
    const char *input;  /* -i  data file                          */
    const char *output; /* -o  prefix for centroids and labels    */
    int64_t     n_max;  /* -N  use at most this many points (0: all) */
    int         k;      /* -k  number of clusters                 */
    int         iters;  /* -n  number of iterations (fixed)       */
    int         verbose;/* -v  print inertia after every iteration */
} options_t;

typedef struct {        /* seconds, summed over all iterations */
    double t_read;      /* reading the input file                      */
    double t_total;     /* the iteration loop, including transfers     */
    double t_assign;    /* assignment step                             */
    double t_update;    /* update step                                 */
    double t_transfer;  /* explicit host<->device transfers you time   */
} timings_t;

double  wtime(void);
void    parse_options(int argc, char **argv, options_t *opt);
void    read_dataset(const char *path, int64_t n_max, dataset_t *ds);
void    free_dataset(dataset_t *ds);

/* Initial centroids: the first k points of the data set. The generator
 * shuffles points, so these are a random sample. */
void    init_centroids(const dataset_t *ds, int k, float *c);

/* Sum of squared distances of every point to its assigned centroid,
 * accumulated in double precision on the host. Used for checking only;
 * it is not part of the timed loop. */
double  inertia(const dataset_t *ds, int k, const float *c, const int *label);

/* Writes <prefix>.centroids (k*d floats) and <prefix>.labels (n int32). */
void    write_results(const char *prefix, const dataset_t *ds, int k,
                      const float *c, const int *label);

/* One JSON line on stdout with the run's parameters and timings. */
void    report(const char *impl, const options_t *opt, const dataset_t *ds,
               const timings_t *t, double final_inertia);

#endif
