#include "common.h"
#include <limits.h>
#include <mpi.h>
#include <omp.h>

static void mpi_fail(const char* message)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
        fprintf(stderr, "error: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}

static void partition(int interior, int parts, int coordinate, int* count, int* start)
{
    const int base = interior / parts, extra = interior % parts;
    *count = base + (coordinate < extra);
    *start = 1 + coordinate * base + (coordinate < extra ? coordinate : extra);
}

static void exchange(double* current, const int local[3], const size_t stride[3],
    const int lower[3], const int upper[3],
    const MPI_Datatype faces[3], MPI_Comm cart)
{
    const size_t origin = stride[0] + stride[1] + 1;
    for (int a = 0; a < 3; ++a) {
        MPI_Sendrecv(current + origin, 1, faces[a], lower[a], 2 * a,
            current + origin + local[a] * stride[a], 1, faces[a],
            upper[a], 2 * a, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(current + origin + (local[a] - 1) * stride[a],
            1, faces[a], upper[a], 2 * a + 1,
            current + origin - stride[a], 1, faces[a],
            lower[a], 2 * a + 1, cart, MPI_STATUS_IGNORE);
    }
}

static double error(const double* current, const Parameters* p, int step,
    const int local[3], const int start[3],
    const size_t stride[3], MPI_Comm cart)
{
    const double amplitude = cos(p->omega * (p->dt * step));
    double result = 0, global;
#pragma omp parallel for collapse(2) reduction(max : result) schedule(static)
    for (int i = 1; i <= local[0]; ++i)
        for (int j = 1; j <= local[1]; ++j)
            for (int k = 1; k <= local[2]; ++k) {
                const size_t q = (size_t)i * stride[0] + j * stride[1] + k;
                const double diff = fabs(current[q] - shape((start[0] + i - 1) * p->h[0], (start[1] + j - 1) * p->h[1], (start[2] + k - 1) * p->h[2], p->lengths[0], p->lengths[1], p->lengths[2]) * amplitude);
                if (diff > result)
                    result = diff;
            }
    MPI_Allreduce(&result, &global, 1, MPI_DOUBLE, MPI_MAX, cart);
    return global;
}

static void dump(const Parameters* p, const double* current, const int local[3],
    const size_t stride[3], const int dims[3], int rank, int ranks,
    MPI_Comm cart)
{
    if (!p->dump)
        return;
    const size_t count = (size_t)local[0] * local[1] * local[2];
    if (count > INT_MAX)
        mpi_fail("local dump exceeds MPI count limit");
    double* packed = malloc(count * sizeof(double));
    if (!packed)
        mpi_fail("cannot allocate dump buffer");
    size_t offset = 0;
    for (int i = 1; i <= local[0]; ++i)
        for (int j = 1; j <= local[1]; ++j)
            for (int k = 1; k <= local[2]; ++k)
                packed[offset++] = current[(size_t)i * stride[0] + j * stride[1] + k];
    if (rank != 0) {
        MPI_Send(packed, (int)count, MPI_DOUBLE, 0, 6, cart);
    } else {
        const size_t n = (size_t)p->n;
        double* global = calloc(n * n * n, sizeof(double));
        if (!global)
            mpi_fail("cannot allocate global dump");
        for (int source = 0; source < ranks; ++source) {
            int coordinates[3], block[3], begin[3];
            MPI_Cart_coords(cart, source, 3, coordinates);
            for (int a = 0; a < 3; ++a)
                partition(p->n - 2, dims[a], coordinates[a], &block[a], &begin[a]);
            const size_t block_count = (size_t)block[0] * block[1] * block[2];
            if (source != 0)
                MPI_Recv(packed, (int)block_count, MPI_DOUBLE, source, 6,
                    cart, MPI_STATUS_IGNORE);
            offset = 0;
            for (int i = 0; i < block[0]; ++i)
                for (int j = 0; j < block[1]; ++j)
                    for (int k = 0; k < block[2]; ++k)
                        global[((size_t)(begin[0] + i) * n + begin[1] + j) * n + begin[2] + k] = packed[offset++];
        }
        write_dump(p, global);
        free(global);
    }
    free(packed);
}

static void solve(const Parameters* p, int ranks)
{
    int dims[3] = { 0, 0, 0 }, periods[3] = { 0, 0, 0 };
    MPI_Dims_create(ranks, 3, dims);
    for (int a = 0; a < 3; ++a)
        if (dims[a] > p->n - 2)
            mpi_fail("Cartesian decomposition requires at least one interior node per rank and axis");
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    int rank, coordinates[3], local[3], start[3], lower[3], upper[3];
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 3, coordinates);
    for (int a = 0; a < 3; ++a) {
        partition(p->n - 2, dims[a], coordinates[a], &local[a], &start[a]);
        MPI_Cart_shift(cart, a, 1, &lower[a], &upper[a]);
    }
    const size_t sy = (size_t)local[2] + 2, sx = sy * (local[1] + 2);
    const size_t stride[3] = { sx, sy, 1 }, cells = sx * (local[0] + 2);
    if (sx > INT_MAX)
        mpi_fail("local grid exceeds MPI datatype stride limit");
    double* previous = calloc(cells, sizeof(double));
    double* current = calloc(cells, sizeof(double));
    double* next = calloc(cells, sizeof(double));
    if (!previous || !current || !next)
        mpi_fail("cannot allocate three local grid arrays");
    MPI_Datatype faces[3], column;
    MPI_Type_vector(local[1], local[2], (int)sy, MPI_DOUBLE, &faces[0]);
    MPI_Type_vector(local[0], local[2], (int)sx, MPI_DOUBLE, &faces[1]);
    MPI_Type_vector(local[1], 1, (int)sy, MPI_DOUBLE, &column);
    MPI_Type_create_hvector(local[0], 1, (MPI_Aint)(sx * sizeof(double)), column, &faces[2]);
    for (int a = 0; a < 3; ++a)
        MPI_Type_commit(&faces[a]);
    MPI_Type_free(&column);
    int threads = 1;
    const char* mode = "hybrid";
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single nowait
        threads = omp_get_num_threads();
#pragma omp for collapse(2) schedule(static) nowait
        for (int i = 1; i <= local[0]; ++i)
            for (int j = 1; j <= local[1]; ++j)
                for (int k = 1; k <= local[2]; ++k)
                    current[(size_t)i * sx + j * sy + k] = shape((start[0] + i - 1) * p->h[0],
                        (start[1] + j - 1) * p->h[1],
                        (start[2] + k - 1) * p->h[2],
                        p->lengths[0], p->lengths[1], p->lengths[2]);
    }
    double final_error = error(current, p, 0, local, start, stride, cart);
    double max_error = final_error, elapsed = 0, maximum_elapsed;
    if (rank == 0)
        write_error(0, 0, final_error);
    for (int step = 1; step <= p->steps; ++step) {
        MPI_Barrier(cart);
        const double begin = seconds();
        exchange(current, local, stride, lower, upper, faces, cart);
        const int first = step == 1;
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
        for (int i = 1; i <= local[0]; ++i)
            for (int j = 1; j <= local[1]; ++j)
                for (int k = 1; k <= local[2]; ++k) {
                    const size_t q = (size_t)i * sx + j * sy + k;
                    const double center = current[q];
                    const double change = p->weights[0] * (current[q - sx] - 2 * center + current[q + sx]) + p->weights[1] * (current[q - sy] - 2 * center + current[q + sy]) + p->weights[2] * (current[q - 1] - 2 * center + current[q + 1]);
                    next[q] = first ? center + 0.5 * change : 2 * center - previous[q] + change;
                }
        double* temporary = previous;
        previous = current;
        current = next;
        next = temporary;
        elapsed += seconds() - begin;
        final_error = error(current, p, step, local, start, stride, cart);
        if (final_error > max_error)
            max_error = final_error;
        if (rank == 0)
            write_error(step, p->dt * step, final_error);
    }
    MPI_Reduce(&elapsed, &maximum_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    dump(p, current, local, stride, dims, rank, ranks, cart);
    if (rank == 0)
        write_layout_result(p, mode, threads, ranks, dims, maximum_elapsed, final_error, max_error);
    free(previous);
    free(current);
    free(next);
    for (int a = 0; a < 3; ++a)
        MPI_Type_free(&faces[a]);
    MPI_Comm_free(&cart);
}

int main(int argc, char** argv)
{
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        fprintf(stderr, "error: MPI_Init_thread failed\n");
        return EXIT_FAILURE;
    }
    if (provided < MPI_THREAD_FUNNELED)
        mpi_fail("MPI_THREAD_FUNNELED is not available");
    failure_handler = mpi_fail;
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const Parameters p = parse(argc, argv);
    if (p.help) {
        if (rank == 0)
            usage(argv[0]);
    } else
        solve(&p, ranks);
    if (MPI_Finalize() != MPI_SUCCESS) {
        if (rank == 0)
            fprintf(stderr, "error: MPI_Finalize failed\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
