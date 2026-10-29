#include "common.h"
#include <omp.h>

static double error(const double *current, const Parameters *p, int step) {
    const double amplitude = cos(p->omega * (p->dt * step));
    double result = 0;
#pragma omp parallel for collapse(2) reduction(max:result) schedule(static)
    for (int i = 1; i < p->n - 1; ++i)
        for (int j = 1; j < p->n - 1; ++j)
            for (int k = 1; k < p->n - 1; ++k) {
                const double value = current[((size_t)i * p->n + j) * p->n + k];
                const double diff = isfinite(value) ?
                    fabs(value - shape(p, i, j, k) * amplitude) : INFINITY;
                if (diff > result) result = diff;
            }
    if (!isfinite(result)) fail("nonfinite numerical field/error");
    return result;
}

static void solve(const Parameters *p) {
    const int n = p->n;
    const size_t sy = (size_t)n, sx = sy * n, cells = sx * n;
    double *previous = calloc(cells, sizeof(double));
    double *current = calloc(cells, sizeof(double));
    double *next = calloc(cells, sizeof(double));
    if (!previous || !current || !next) {
        free(previous); free(current); free(next);
        fail("cannot allocate three grid arrays");
    }
    int threads = 1;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < n - 1; ++i)
        for (int j = 1; j < n - 1; ++j)
            for (int k = 1; k < n - 1; ++k)
                current[(size_t)i * sx + j * sy + k] = shape(p, i, j, k);

    double final_error = error(current, p, 0), max_error = final_error, elapsed = 0;
    for (int step = 1; step <= p->steps; ++step) {
        const double begin = seconds();
        const int first = step == 1;
#pragma omp parallel
        {
#pragma omp single
            {
                const int team = omp_get_num_threads();
                if (team > threads) threads = team;
            }
#pragma omp for collapse(2) schedule(static)
            for (int i = 1; i < n - 1; ++i)
                for (int j = 1; j < n - 1; ++j)
                    for (int k = 1; k < n - 1; ++k) {
                        const size_t q = (size_t)i * sx + j * sy + k;
                        const double center = current[q];
                        const double change =
                            p->weights[0] * (current[q - sx] - 2 * center + current[q + sx]) +
                            p->weights[1] * (current[q - sy] - 2 * center + current[q + sy]) +
                            p->weights[2] * (current[q - 1] - 2 * center + current[q + 1]);
                        next[q] = first ? center + 0.5 * change : 2 * center - previous[q] + change;
                    }
        }
        double *temporary = previous;
        previous = current;
        current = next;
        next = temporary;
        elapsed += seconds() - begin;
        final_error = error(current, p, step);
        if (final_error > max_error) max_error = final_error;
    }
    write_dump(p, current);
    write_result(p, "omp", threads, elapsed, final_error, max_error);
    free(previous); free(current); free(next);
}

int main(int argc, char **argv) {
    const Parameters p = parse(argc, argv);
    if (p.help) usage(argv[0]);
    else solve(&p);
    return EXIT_SUCCESS;
}
