#ifndef WAVE_COMMON_H
#define WAVE_COMMON_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int n, steps, help;
    double lengths[3], h[3], weights[3];
    double dt, final_time, omega;
    const char *dump;
} Parameters;

static void (*failure_handler)(const char *) = NULL;

static void fail(const char *message) {
    if (failure_handler) failure_handler(message);
    fprintf(stderr, "error: %s\n", message);
    exit(EXIT_FAILURE);
}

static Parameters parse(int argc, char **argv) {
    Parameters p = {32, 20, 0, {1, 1, 1}, {0}, {0}, 0, 0, 0, NULL};
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--help")) { p.help = 1; continue; }
        if (i + 1 >= argc) fail("missing option value");
        const char *value = argv[++i];
        if (!strcmp(key, "--n")) p.n = atoi(value);
        else if (!strcmp(key, "--steps")) p.steps = atoi(value);
        else if (!strcmp(key, "--dt")) p.dt = atof(value);
        else if (!strcmp(key, "--lx")) p.lengths[0] = atof(value);
        else if (!strcmp(key, "--ly")) p.lengths[1] = atof(value);
        else if (!strcmp(key, "--lz")) p.lengths[2] = atof(value);
        else if (!strcmp(key, "--dump")) p.dump = value;
        else fail("unknown option");
    }
    if (p.help) return p;
    if (p.n < 3 || p.steps < 0) fail("requires N >= 3 and K >= 0");
    long double inverse_sum = 0, frequency_sum = 0;
    for (int a = 0; a < 3; ++a) {
        if (!isfinite(p.lengths[a]) || p.lengths[a] <= 0)
            fail("lengths must be finite and positive");
        p.h[a] = p.lengths[a] / (p.n - 1);
        const double inverse = 1 / p.h[a];
        inverse_sum += (long double)inverse * inverse;
        const long double inverse_length = 1.0L / p.lengths[a];
        frequency_sum += inverse_length * inverse_length;
    }
    if (p.dt == 0) p.dt = (double)(0.8L / sqrtl(inverse_sum));
    long double cfl = 0;
    for (int a = 0; a < 3; ++a) {
        const long double ratio = (long double)p.dt / p.h[a];
        cfl += ratio * ratio;
        p.weights[a] = (double)(ratio * ratio);
    }
    if (!isfinite(p.dt) || p.dt <= 0 || !isfinite(cfl) || cfl >= 1)
        fail("CFL requires dt^2 * sum(1/h^2) < 1");
    p.final_time = p.dt * p.steps;
    p.omega = (double)(acosl(-1.0L) * sqrtl(frequency_sum));
    return p;
}

static double shape(double x, double y, double z, double lx, double ly, double lz) {
    const double pi = acos(-1.0);
    return sin(pi * x / lx) * sin(pi * y / ly) * sin(pi * z / lz);
}

static double seconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) fail("clock_gettime failed");
    return (double)now.tv_sec + 1e-9 * now.tv_nsec;
}

#ifdef WAVE_STAGE4_TIMINGS
static inline void write_cpu_timings(const char *mode, int ranks, const char *aggregation,
                                     double compute, double init, double cleanup, double error,
                                     double halo, double error_mpi) {
    fprintf(stderr, "{\"mode\":\"%s\",\"ranks\":%d,\"timing_aggregation\":\"%s\","
                    "\"timings\":{\"compute_s\":%.17g,\"initialization_s\":%.17g,"
                    "\"finalization_s\":%.17g,\"analytical_error_s\":%.17g,"
                    "\"mpi_halo_s\":%.17g,\"mpi_error_s\":%.17g}}\n",
            mode, ranks, aggregation, compute, init, cleanup, error, halo, error_mpi);
}
#endif

static void write_dump(const Parameters *p, const double *field) {
    if (!p->dump) return;
    FILE *out = fopen(p->dump, "w");
    if (!out) fail("cannot open dump");
    const size_t cells = (size_t)p->n * p->n * p->n;
    fprintf(out, "{\"n\":%d,\"values\":[", p->n);
    for (size_t i = 0; i < cells; ++i)
        fprintf(out, "%s%.17g", i ? "," : "", field[i]);
    fprintf(out, "]}\n");
    fclose(out);
}

static void write_error(int step, double t, double error) {
    printf("step=%d t=%.17g error=%.17g\n", step, t, error);
}

static void write_layout_result(const Parameters *p, const char *mode, int threads,
                                int ranks, const int dims[3], double elapsed,
                                double final_error, double max_error) {
    printf("{\"variant\":1,\"mode\":\"%s\",\"n\":%d,"
               "\"intervals\":%d,\"interior\":%d,"
               "\"lengths\":[%.17g,%.17g,%.17g],\"h\":[%.17g,%.17g,%.17g],"
               "\"dt\":%.17g,\"steps\":%d,\"t_final\":%.17g,"
               "\"ranks\":%d,\"dims\":[%d,%d,%d],\"threads\":%d,\"time_s\":%.17g,"
               "\"error_final\":%.17g,\"error_max_time\":%.17g,"
               "\"timing_scope\":\"compute; first step included; initialization, analytical errors, dump and I/O excluded\"}\n",
               mode, p->n, p->n - 1, p->n - 2,
               p->lengths[0], p->lengths[1], p->lengths[2], p->h[0], p->h[1], p->h[2],
               p->dt, p->steps, p->final_time, ranks, dims[0], dims[1], dims[2],
               threads, elapsed, final_error, max_error);
}

static inline void write_result(const Parameters *p, const char *mode, int threads,
                                double elapsed, double final_error, double max_error) {
    const int dims[3] = {1, 1, 1};
    write_layout_result(p, mode, threads, 1, dims, elapsed, final_error, max_error);
}

static void usage(const char *executable) {
    printf("Usage: %s [--n N] [--steps K] [--lx L] [--ly L] [--lz L]"
           " [--dt DT] [--dump PATH] [--help]\n", executable);
}

#endif
