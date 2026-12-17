#include "common.h"
#include <cuda_runtime.h>
#include <limits.h>
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

enum { error_threads = 128, max_error_blocks = 128, max_ranks = 2 };
enum Phase {
    compute, initialization, finalization, analytical_error, h2d, d2h, mpi_halo, mpi_error,
    mpi_dump, init_kernel, stencil_kernel, error_kernel, phase_count
};
static const char* const phase_names[phase_count] = {
    "compute_s", "initialization_s", "finalization_s", "analytical_error_s",
    "h2d_s", "d2h_s", "mpi_halo_s", "mpi_error_s", "mpi_dump_s",
    "init_kernel_s", "stencil_kernel_s", "error_kernel_s"
};
static int world_rank = -1;

struct Device {
    char name[256], pci_bus_id[32];
    int ordinal, local_rank, major, minor;
    size_t free_bytes, total_bytes, allocated_bytes;
};

static void mpi_fail(const char* message)
{
    fprintf(stderr, "error: rank %d: %s\n", world_rank, message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}

static void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
        mpi_fail(cudaGetErrorString(status));
}

static __device__ double grid_shape(const double* axes, size_t n, int i, int j, int k)
{
    return axes[i] * axes[n + j] * axes[2 * n + k];
}

static __global__ void initialize(double* current, const double* axes, int n, size_t sx,
                                  int local, int start)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i > local + 1 || j >= n || k >= n)
        return;
    const size_t q = i * sx + (size_t)j * n + k;
    current[q] = (i == 0 || i == local + 1 || j == 0 || k == 0 || j == n - 1 || k == n - 1)
        ? 0 : grid_shape(axes, n, start + i - 1, j, k);
}

static __global__ void advance(const double* previous, const double* current, double* next,
                               int n, size_t sx, int local, double wx, double wy, double wz, int first)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i == 0 || i > local || j == 0 || k == 0 || j >= n - 1 || k >= n - 1)
        return;
    const size_t q = i * sx + (size_t)j * n + k;
    const double center = current[q];
    const double change = wx * (current[q - sx] - 2 * center + current[q + sx])
                        + wy * (current[q - n] - 2 * center + current[q + n])
                        + wz * (current[q - 1] - 2 * center + current[q + 1]);
    next[q] = first ? center + 0.5 * change : 2 * center - previous[q] + change;
}

static __global__ void error_partials(const double* current, const double* axes, int n,
                                      size_t sx, size_t owned_cells, int start,
                                      double amplitude, double* maxima)
{
    const size_t thread = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    double result = 0;
    for (size_t q = thread; q < owned_cells; q += stride) {
        const int i = q / sx;
        const int j = (q % sx) / n;
        const int k = q % n;
        if (j != 0 && k != 0 && j < n - 1 && k < n - 1)
            result = fmax(result, fabs(current[sx + q] - grid_shape(axes, n, start + i, j, k) * amplitude));
    }
    maxima[thread] = result;
}

static void copy(void* to, const void* from, size_t bytes, cudaMemcpyKind direction, double* timings)
{
    const double begin = seconds();
    check_cuda(cudaMemcpy(to, from, bytes, direction));
    if (direction == cudaMemcpyHostToDevice)
        check_cuda(cudaDeviceSynchronize());
    timings[direction == cudaMemcpyHostToDevice ? h2d : d2h] += seconds() - begin;
}

static double error(const double* current, const double* axes, const Parameters* p, int step,
                    size_t sx, size_t owned_cells, int start, double* device_maxima,
                    int blocks, double* timings)
{
    const double begin = seconds();
    double maxima[max_error_blocks * error_threads];
    const double amplitude = cos(p->omega * (p->dt * step));
    const double kernel_begin = seconds();
    error_partials<<<blocks, error_threads>>>(current, axes, p->n, sx, owned_cells, start,
                                               amplitude, device_maxima);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    timings[error_kernel] += seconds() - kernel_begin;
    const int count = blocks * error_threads;
    copy(maxima, device_maxima, count * sizeof(double), cudaMemcpyDeviceToHost, timings);
    double result = 0;
    for (int b = 0; b < count; ++b)
        if (maxima[b] > result)
            result = maxima[b];
    double global = 0;
    const double mpi_begin = seconds();
    MPI_Reduce(&result, &global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    timings[mpi_error] += seconds() - mpi_begin;
    timings[analytical_error] += seconds() - begin;
    return global;
}

static double* allocate_device(size_t bytes)
{
    void* memory = NULL;
    check_cuda(cudaMalloc(&memory, bytes));
    return (double*)memory;
}

static Device select_device(int ranks)
{
    Device own = {};
    // Stage 4 launches all ranks on one node (LSF span[hosts=1]).
    own.local_rank = world_rank;
    int visible;
    check_cuda(cudaGetDeviceCount(&visible));
    own.ordinal = visible == 1 ? 0 : own.local_rank;
    if (own.ordinal >= visible)
        mpi_fail("not enough visible CUDA devices");
    check_cuda(cudaDeviceGetPCIBusId(own.pci_bus_id, sizeof(own.pci_bus_id), own.ordinal));
    cudaDeviceProp properties;
    check_cuda(cudaGetDeviceProperties(&properties, own.ordinal));
    memcpy(own.name, properties.name, sizeof(own.name));
    own.name[sizeof(own.name) - 1] = '\0';
    own.major = properties.major;
    own.minor = properties.minor;
    if (ranks == 2) {
        char ids[max_ranks][sizeof(own.pci_bus_id)];
        MPI_Allgather(own.pci_bus_id, sizeof(own.pci_bus_id), MPI_CHAR,
                      ids, sizeof(ids[0]), MPI_CHAR, MPI_COMM_WORLD);
        if (!strcmp(ids[0], ids[1]))
            mpi_fail("two ranks selected the same physical GPU");
    }
    check_cuda(cudaSetDevice(own.ordinal));
    check_cuda(cudaFree(0));
    check_cuda(cudaMemGetInfo(&own.free_bytes, &own.total_bytes));
    return own;
}

static void partition(int interior, int ranks, int rank, int* count, int* start)
{
    const int base = interior / ranks, extra = interior % ranks;
    *count = base + (rank < extra);
    *start = 1 + rank * base + (rank < extra ? rank : extra);
}

static void exchange(double* current, size_t sx, int local, double* send, double* receive,
                     double* timings)
{
    const size_t outgoing = world_rank == 0 ? (size_t)local * sx : sx;
    const size_t incoming = world_rank == 0 ? (size_t)(local + 1) * sx : 0;
    const size_t bytes = sx * sizeof(double);
    copy(send, current + outgoing, bytes, cudaMemcpyDeviceToHost, timings);
    const int peer = 1 - world_rank;
    const double begin = seconds();
    MPI_Sendrecv(send, (int)sx, MPI_DOUBLE, peer, 0,
                 receive, (int)sx, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    timings[mpi_halo] += seconds() - begin;
    copy(current + incoming, receive, bytes, cudaMemcpyHostToDevice, timings);
}

static void dump(const Parameters* p, const double* current, size_t sx, size_t owned_cells,
                 int ranks, double* timings)
{
    const size_t cells = sx * p->n;
    if (cells > INT_MAX)
        mpi_fail("global dump exceeds MPI count limit");
    if (world_rank == 0) {
        double* field = (double*)calloc(cells, sizeof(double));
        if (!field)
            fail("cannot allocate global dump array");
        copy(field + sx, current + sx, owned_cells * sizeof(double), cudaMemcpyDeviceToHost, timings);
        if (ranks == 2) {
            const size_t remaining = cells - 2 * sx - owned_cells;
            const double begin = seconds();
            MPI_Recv(field + sx + owned_cells, (int)remaining, MPI_DOUBLE,
                     1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            timings[mpi_dump] += seconds() - begin;
        }
        write_dump(p, field);
        free(field);
    } else {
        double* field = (double*)malloc(owned_cells * sizeof(double));
        if (!field)
            fail("cannot allocate local dump array");
        copy(field, current + sx, owned_cells * sizeof(double), cudaMemcpyDeviceToHost, timings);
        const double begin = seconds();
        MPI_Send(field, (int)owned_cells, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
        timings[mpi_dump] += seconds() - begin;
        free(field);
    }
}

static void write_json_string(const char* text)
{
    fputc('"', stderr);
    for (const unsigned char* c = (const unsigned char*)text; *c; ++c) {
        if (*c == '"' || *c == '\\')
            fputc('\\', stderr);
        if (*c < 32)
            fprintf(stderr, "\\u%04x", (unsigned int)*c);
        else
            fputc(*c, stderr);
    }
    fputc('"', stderr);
}

static void write_diagnostics(int ranks, const Device* devices, const double* timings)
{
    fprintf(stderr, "{\"mode\":\"cuda\",\"ranks\":%d,\"timing_aggregation\":\"rank_max\",\"timings\":{", ranks);
    for (int i = 0; i < phase_count; ++i)
        fprintf(stderr, "%s\"%s\":%.17g", i ? "," : "", phase_names[i], timings[i]);
    fprintf(stderr, "},\"devices\":[");
    for (int r = 0; r < ranks; ++r) {
        const Device* d = devices + r;
        fprintf(stderr, "%s{\"rank\":%d,\"local_rank\":%d,\"ordinal\":%d,\"name\":",
                r ? "," : "", r, d->local_rank, d->ordinal);
        write_json_string(d->name);
        fprintf(stderr, ",\"pci_bus_id\":");
        write_json_string(d->pci_bus_id);
        fprintf(stderr, ",\"compute_capability\":\"%d.%d\",\"free_before_alloc_bytes\":%zu,"
                        "\"total_bytes\":%zu,\"allocated_bytes\":%zu}",
                d->major, d->minor, d->free_bytes, d->total_bytes, d->allocated_bytes);
    }
    fprintf(stderr, "]}\n");
}

static void solve(const Parameters* p, int ranks)
{
    const double init_begin = seconds();
    double timings[phase_count] = {};
    const int n = p->n;
    if (ranks > max_ranks || n - 2 < ranks)
        fail("CUDA stage requires one or two ranks and at least one interior plane per rank");
    const size_t sx = (size_t)n * n;
    if (sx > INT_MAX)
        fail("halo plane exceeds MPI count limit");
    int local, start;
    partition(n - 2, ranks, world_rank, &local, &start);
    const size_t owned_cells = sx * local, bytes = sx * (local + 2) * sizeof(double);
    const size_t axes_bytes = (size_t)3 * n * sizeof(double);
    const size_t needed_blocks = (owned_cells + error_threads - 1) / error_threads;
    const int blocks = needed_blocks < max_error_blocks ? (int)needed_blocks : max_error_blocks;
    const size_t maxima_bytes = blocks * error_threads * sizeof(double);
    const dim3 block(32, 4, 2);
    const dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y,
                    (local + 2 + block.z - 1) / block.z);
    Device own = select_device(ranks);
    own.allocated_bytes = 3 * bytes + axes_bytes + maxima_bytes;
    double* previous = allocate_device(bytes);
    double* current = allocate_device(bytes);
    double* next = allocate_device(bytes);
    double* axes = allocate_device(axes_bytes);
    double* device_maxima = allocate_device(maxima_bytes);

    double* host_axes = (double*)malloc(axes_bytes);
    if (!host_axes)
        fail("cannot allocate axis values");
    const double pi = acos(-1.0);
    for (int a = 0; a < 3; ++a) {
        host_axes[(size_t)a * n] = 0;
        for (int q = 1; q < n - 1; ++q)
            host_axes[(size_t)a * n + q] = sin(pi * (q * p->h[a]) / p->lengths[a]);
        host_axes[(size_t)a * n + n - 1] = 0;
    }
    copy(axes, host_axes, axes_bytes, cudaMemcpyHostToDevice, timings);
    free(host_axes);
    double* send = NULL;
    double* receive = NULL;
    if (ranks == 2 && p->steps > 0) {
        send = (double*)malloc(sx * sizeof(double));
        receive = (double*)malloc(sx * sizeof(double));
        if (!send || !receive)
            fail("cannot allocate halo staging buffers");
    }
    check_cuda(cudaMemset(previous, 0, bytes));
    check_cuda(cudaMemset(next, 0, bytes));
    check_cuda(cudaDeviceSynchronize());
    const double init_kernel_begin = seconds();
    initialize<<<grid, block>>>(current, axes, n, sx, local, start);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    timings[init_kernel] = seconds() - init_kernel_begin;
    timings[initialization] = seconds() - init_begin;

    double final_error = error(current, axes, p, 0, sx, owned_cells, start, device_maxima,
                               blocks, timings);
    double max_error = final_error;
    if (world_rank == 0)
        write_error(0, 0, final_error);
    for (int step = 1; step <= p->steps; ++step) {
        MPI_Barrier(MPI_COMM_WORLD);
        const double begin = seconds();
        if (ranks == 2)
            exchange(current, sx, local, send, receive, timings);
        const double kernel_begin = seconds();
        advance<<<grid, block>>>(previous, current, next, n, sx, local,
                                  p->weights[0], p->weights[1], p->weights[2], step == 1);
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        timings[stencil_kernel] += seconds() - kernel_begin;
        double* temporary = previous;
        previous = current;
        current = next;
        next = temporary;
        timings[compute] += seconds() - begin;

        final_error = error(current, axes, p, step, sx, owned_cells, start, device_maxima,
                            blocks, timings);
        if (world_rank == 0) {
            if (final_error > max_error)
                max_error = final_error;
            write_error(step, p->dt * step, final_error);
        }
    }
    const double finalize_begin = seconds();
    if (p->dump)
        dump(p, current, sx, owned_cells, ranks, timings);
    check_cuda(cudaFree(previous));
    check_cuda(cudaFree(current));
    check_cuda(cudaFree(next));
    check_cuda(cudaFree(axes));
    check_cuda(cudaFree(device_maxima));
    check_cuda(cudaDeviceReset());
    free(send);
    free(receive);
    timings[finalization] = seconds() - finalize_begin;

    double maxima[phase_count];
    Device report[max_ranks];
    MPI_Reduce(timings, maxima, phase_count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Gather(&own, sizeof(Device), MPI_BYTE, report, sizeof(Device), MPI_BYTE, 0, MPI_COMM_WORLD);
    if (world_rank == 0) {
        const int dims[3] = {ranks, 1, 1};
        write_layout_result(p, "cuda", 1, ranks, dims, maxima[compute], final_error, max_error);
        write_diagnostics(ranks, report, maxima);
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    failure_handler = mpi_fail;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const Parameters p = parse(argc, argv);
    if (p.help) {
        if (world_rank == 0)
            usage(argv[0]);
    } else {
        solve(&p, ranks);
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
