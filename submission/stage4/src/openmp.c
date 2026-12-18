#include "common.h"
#include <omp.h>

static double error(const double* current, const Parameters* p, int step)
{
    const double amplitude = cos(p->omega * (p->dt * step));
    double result = 0;
#pragma omp parallel for collapse(2) reduction(max : result) schedule(static)
    for (int i = 1; i < p->n - 1; ++i)
        for (int j = 1; j < p->n - 1; ++j)
            for (int k = 1; k < p->n - 1; ++k) {
                const double value = current[((size_t)i * p->n + j) * p->n + k];
                const double diff = fabs(value - shape(i * p->h[0], j * p->h[1], k * p->h[2], p->lengths[0], p->lengths[1], p->lengths[2]) * amplitude);
                if (diff > result)
                    result = diff;
            }
    return result;
}

static void solve(const Parameters* p)
{
#ifdef WAVE_STAGE4_TIMINGS
    const double init_begin = seconds();
#endif
    const int n = p->n;
    const size_t sy = (size_t)n, sx = sy * n, cells = sx * n;
    double* previous = calloc(cells, sizeof(double));
    double* current = calloc(cells, sizeof(double));
    double* next = calloc(cells, sizeof(double));
    if (!previous || !current || !next) {
        free(previous);
        free(current);
        free(next);
        fail("cannot allocate three grid arrays");
    }
    int threads = 1;
#pragma omp parallel
    {
#pragma omp single nowait
        threads = omp_get_num_threads();
#pragma omp for collapse(2) schedule(static)
        for (int i = 1; i < n - 1; ++i)
            for (int j = 1; j < n - 1; ++j)
                for (int k = 1; k < n - 1; ++k)
                    current[(size_t)i * sx + j * sy + k] = shape(i * p->h[0], j * p->h[1], k * p->h[2],
                        p->lengths[0], p->lengths[1], p->lengths[2]);
    }

#ifdef WAVE_STAGE4_TIMINGS
    const double initialization = seconds() - init_begin;
    double error_begin = seconds();
#endif
    double final_error = error(current, p, 0), max_error = final_error, elapsed = 0;
#ifdef WAVE_STAGE4_TIMINGS
    double analytical_error = seconds() - error_begin;
#endif
    write_error(0, 0, final_error);
    for (int step = 1; step <= p->steps; ++step) {
        const double begin = seconds();
        const int first = step == 1;
#pragma omp parallel
        {
#pragma omp for collapse(2) schedule(static) nowait
            for (int i = 1; i < n - 1; ++i)
                for (int j = 1; j < n - 1; ++j)
                    for (int k = 1; k < n - 1; ++k) {
                        const size_t q = (size_t)i * sx + j * sy + k;
                        const double center = current[q];
                        const double change = p->weights[0] * (current[q - sx] - 2 * center + current[q + sx]) + p->weights[1] * (current[q - sy] - 2 * center + current[q + sy]) + p->weights[2] * (current[q - 1] - 2 * center + current[q + 1]);
                        next[q] = first ? center + 0.5 * change : 2 * center - previous[q] + change;
                    }
        }
        double* temporary = previous;
        previous = current;
        current = next;
        next = temporary;
        elapsed += seconds() - begin;
#ifdef WAVE_STAGE4_TIMINGS
        error_begin = seconds();
#endif
        final_error = error(current, p, step);
#ifdef WAVE_STAGE4_TIMINGS
        analytical_error += seconds() - error_begin;
#endif
        if (final_error > max_error)
            max_error = final_error;
        write_error(step, p->dt * step, final_error);
    }
    write_dump(p, current);
    write_result(p, "omp", threads, elapsed, final_error, max_error);
#ifdef WAVE_STAGE4_TIMINGS
    const double cleanup_begin = seconds();
#endif
    free(previous);
    free(current);
    free(next);
#ifdef WAVE_STAGE4_TIMINGS
    const double finalization = seconds() - cleanup_begin;
    write_cpu_timings("omp", 1, "local", elapsed, initialization, finalization,
                      analytical_error, 0, 0);
#endif
}

int main(int argc, char** argv)
{
    const Parameters p = parse(argc, argv);
    if (p.help)
        usage(argv[0]);
    else
        solve(&p);
    return EXIT_SUCCESS;
}
