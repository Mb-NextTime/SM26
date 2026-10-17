#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef WAVE_MPI
#include <mpi.h>
#endif
#ifdef WAVE_OMP
#ifndef _OPENMP
#error WAVE_OMP requires OpenMP compiler and linker flags
#endif
#include <omp.h>
#endif

namespace wave {

std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::runtime_error("size overflow");
    return a * b;
}

int integer(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("expected nonnegative integer: " + text);
    errno = 0;
    char* end = 0;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno || *end || value > INT_MAX - 2)
        throw std::runtime_error("integer out of range: " + text);
    return static_cast<int>(value);
}

double real(const std::string& text) {
    if (text.empty() || text.find_first_of(" \t\r\n") != std::string::npos)
        throw std::runtime_error("expected finite positive number: " + text);
    errno = 0;
    char* end = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (errno || end == text.c_str() || *end || !std::isfinite(value) || value <= 0)
        throw std::runtime_error("expected finite positive number: " + text);
    return value;
}

struct Parameters {
    int n, steps;
    double lengths[3], h[3], weights[3], dt, final_time, omega;
    int dims[3];
    bool explicit_dims, help;
    std::string dump;

    Parameters() : n(32), steps(20), dt(0), final_time(0), omega(0),
                   explicit_dims(false), help(false) {
        for (int a = 0; a < 3; ++a) {
            lengths[a] = 1;
            dims[a] = 0;
        }
    }
};

Parameters parse(int argc, char** argv) {
    Parameters p;
    std::vector<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string key(argv[i]);
        if (std::find(seen.begin(), seen.end(), key) != seen.end())
            throw std::runtime_error("duplicate option: " + key);
        seen.push_back(key);
        if (key == "--help") { p.help = true; continue; }
        if (key == "--dims") {
#ifndef WAVE_MPI
            throw std::runtime_error("--dims requires MPI mode");
#else
            if (i + 3 >= argc) throw std::runtime_error("--dims requires three integers");
            p.explicit_dims = true;
            for (int a = 0; a < 3; ++a) {
                p.dims[a] = integer(argv[++i]);
                if (p.dims[a] == 0) throw std::runtime_error("dimensions must be positive");
            }
            continue;
#endif
        }
        if (key != "--n" && key != "--steps" && key != "--lx" && key != "--ly" &&
            key != "--lz" && key != "--dt" && key != "--dump")
            throw std::runtime_error("unknown option: " + key);
        if (i + 1 >= argc) throw std::runtime_error("missing value: " + key);
        const std::string value(argv[++i]);
        if (key == "--n") p.n = integer(value);
        else if (key == "--steps") p.steps = integer(value);
        else if (key == "--dt") p.dt = real(value);
        else if (key == "--dump") {
            if (value.empty() || value.compare(0, 2, "--") == 0)
                throw std::runtime_error("invalid dump path");
            p.dump = value;
        } else p.lengths[key == "--lx" ? 0 : key == "--ly" ? 1 : 2] = real(value);
    }
    if (p.help) return p;
    if (p.n < 3) throw std::runtime_error("--n must be at least 3");
    if (!p.dump.empty() && p.n > 65) throw std::runtime_error("--dump requires n <= 65");
    const std::size_t cells = multiply(multiply(p.n, p.n), p.n);
    multiply(multiply(cells, sizeof(double)), 3);
    long double inverse_sum = 0, frequency_sum = 0;
    for (int a = 0; a < 3; ++a) {
        p.h[a] = p.lengths[a] / (p.n - 1);
        const double inverse = 1 / p.h[a];
        if (!std::isfinite(p.h[a]) || p.h[a] <= 0 || !std::isfinite(inverse) ||
            inverse <= 0 || !std::isfinite(inverse * inverse) || inverse * inverse == 0)
            throw std::runtime_error("grid spacing is outside supported finite range");
        inverse_sum += static_cast<long double>(inverse) * inverse;
        const long double inverse_length = 1.0L / p.lengths[a];
        frequency_sum += inverse_length * inverse_length;
    }
    if (p.dt == 0) p.dt = static_cast<double>(0.8L / std::sqrt(inverse_sum));
    long double cfl = 0;
    for (int a = 0; a < 3; ++a) {
        const long double ratio = static_cast<long double>(p.dt) / p.h[a];
        cfl += ratio * ratio;
        p.weights[a] = static_cast<double>(ratio * ratio);
    }
    if (!std::isfinite(p.dt) || p.dt <= 0 || !std::isfinite(cfl) || cfl >= 1)
        throw std::runtime_error("CFL requires dt^2 * sum(1/h^2) < 1");
    p.final_time = p.dt * p.steps;
    p.omega = static_cast<double>(std::acos(-1.0L) * std::sqrt(frequency_sum));
    if (!std::isfinite(p.final_time) || !std::isfinite(p.omega) ||
        !std::isfinite(p.omega * p.final_time))
        throw std::runtime_error("final time or analytical phase overflow");
    return p;
}

#ifdef WAVE_MPI
void checked(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        char text[MPI_MAX_ERROR_STRING];
        int length = 0;
        MPI_Error_string(code, text, &length);
        throw std::runtime_error(std::string(operation) + ": " + std::string(text, length));
    }
}
#endif

struct Domain {
    int rank, ranks, dims[3], coords[3], count[3], start[3], threads;
#ifdef WAVE_MPI
    MPI_Comm cart;
    int low[3], high[3];
#endif
    explicit Domain(const Parameters& p) : rank(0), ranks(1), threads(1)
#ifdef WAVE_MPI
        , cart(MPI_COMM_NULL)
#endif
    {
        for (int a = 0; a < 3; ++a) { dims[a] = 1; coords[a] = 0; }
#ifdef WAVE_MPI
        checked(MPI_Comm_size(MPI_COMM_WORLD, &ranks), "MPI_Comm_size");
        for (int a = 0; a < 3; ++a) dims[a] = p.dims[a];
        if (!p.explicit_dims) checked(MPI_Dims_create(ranks, 3, dims), "MPI_Dims_create");
        std::size_t product = 1;
        for (int a = 0; a < 3; ++a) {
            if (dims[a] < 1 || dims[a] > p.n - 2)
                throw std::runtime_error("Cartesian dimensions would create empty interior blocks");
            product = multiply(product, dims[a]);
        }
        if (product != static_cast<std::size_t>(ranks))
            throw std::runtime_error("Cartesian dimensions product must equal MPI ranks");
        int periods[3] = {0, 0, 0};
        checked(MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 1, &cart), "MPI_Cart_create");
        checked(MPI_Comm_set_errhandler(cart, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
        checked(MPI_Comm_rank(cart, &rank), "MPI_Comm_rank");
        checked(MPI_Cart_coords(cart, rank, 3, coords), "MPI_Cart_coords");
        for (int a = 0; a < 3; ++a)
            checked(MPI_Cart_shift(cart, a, 1, &low[a], &high[a]), "MPI_Cart_shift");
#endif
        for (int a = 0; a < 3; ++a) {
            const int q = (p.n - 2) / dims[a], r = (p.n - 2) % dims[a];
            count[a] = q + (coords[a] < r ? 1 : 0);
            start[a] = coords[a] * q + std::min(coords[a], r);
        }
#ifdef WAVE_OMP
#pragma omp parallel
        {
#pragma omp single
            {
                threads = omp_get_num_threads();
            }
        }
#endif
    }

    double maximum(double value) const {
#ifdef WAVE_MPI
        double result = 0;
        checked(MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_MAX, cart), "MPI_Allreduce");
        return result;
#else
        return value;
#endif
    }
};

struct Grid {
    int nx, ny, nz;
    std::size_t sy, sx, size;
    std::vector<double> previous, current, next;
#ifdef WAVE_MPI
    std::vector<double> send_low[3], send_high[3], recv_low[3], recv_high[3];
#endif
    explicit Grid(const Domain& d) : nx(d.count[0]), ny(d.count[1]), nz(d.count[2]),
        sy(static_cast<std::size_t>(nz) + 2), sx(multiply(ny + 2, sy)),
        size(multiply(nx + 2, sx)) {
        multiply(multiply(size, sizeof(double)), 3);
        if (size > previous.max_size()) throw std::runtime_error("grid exceeds vector capacity");
        previous.assign(size, 0); current.assign(size, 0); next.assign(size, 0);
#ifdef WAVE_MPI
        for (int a = 0; a < 3; ++a) {
            const std::size_t face = multiply(d.count[(a + 1) % 3], d.count[(a + 2) % 3]);
            if (face > INT_MAX) throw std::runtime_error("MPI face exceeds count limit");
            multiply(multiply(face, sizeof(double)), 4);
            send_low[a].resize(face); send_high[a].resize(face);
            recv_low[a].resize(face); recv_high[a].resize(face);
        }
#endif
    }
    std::size_t index(int i, int j, int k) const {
        return static_cast<std::size_t>(i) * sx + static_cast<std::size_t>(j) * sy + k;
    }

    void exchange(const Domain& d) {
#ifdef WAVE_MPI
        for (int a = 0; a < 3; ++a) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            std::size_t pos = 0;
            int v[3] = {0, 0, 0};
            for (v[b] = 1; v[b] <= d.count[b]; ++v[b])
                for (v[c] = 1; v[c] <= d.count[c]; ++v[c], ++pos) {
                    v[a] = 1;
                    send_low[a][pos] = current[index(v[0], v[1], v[2])];
                    v[a] = d.count[a];
                    send_high[a][pos] = current[index(v[0], v[1], v[2])];
                }
            const int length = static_cast<int>(send_low[a].size());
            checked(MPI_Sendrecv(send_low[a].data(), length, MPI_DOUBLE, d.low[a], 2 * a,
                                 recv_high[a].data(), length, MPI_DOUBLE, d.high[a], 2 * a,
                                 d.cart, MPI_STATUS_IGNORE), "MPI_Sendrecv low face");
            checked(MPI_Sendrecv(send_high[a].data(), length, MPI_DOUBLE, d.high[a], 2 * a + 1,
                                 recv_low[a].data(), length, MPI_DOUBLE, d.low[a], 2 * a + 1,
                                 d.cart, MPI_STATUS_IGNORE), "MPI_Sendrecv high face");
            pos = 0;
            for (v[b] = 1; v[b] <= d.count[b]; ++v[b])
                for (v[c] = 1; v[c] <= d.count[c]; ++v[c], ++pos) {
                    v[a] = 0;
                    current[index(v[0], v[1], v[2])] = d.low[a] == MPI_PROC_NULL ? 0 : recv_low[a][pos];
                    v[a] = d.count[a] + 1;
                    current[index(v[0], v[1], v[2])] = d.high[a] == MPI_PROC_NULL ? 0 : recv_high[a][pos];
                }
        }
#else
        (void)d;
#endif
    }

    void advance(const Parameters& p, Domain& d, bool first) {
#ifdef WAVE_OMP
#pragma omp parallel
        {
#pragma omp single
            {
                d.threads = std::max(d.threads, omp_get_num_threads());
            }
#pragma omp for collapse(2) schedule(static)
#endif
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                for (int k = 1; k <= nz; ++k) {
                    const std::size_t q = index(i, j, k);
                    const double center = current[q];
                    const double change =
                        p.weights[0] * (current[q - sx] - 2 * center + current[q + sx]) +
                        p.weights[1] * (current[q - sy] - 2 * center + current[q + sy]) +
                        p.weights[2] * (current[q - 1] - 2 * center + current[q + 1]);
                    next[q] = first ? center + 0.5 * change : 2 * center - previous[q] + change;
                }
#ifdef WAVE_OMP
        }
#else
        (void)d;
#endif
        previous.swap(current);
        current.swap(next);
    }
};

double shape(const Parameters& p, const Domain& d, int i, int j, int k) {
    const double factor = std::acos(-1.0) / (p.n - 1);
    return std::sin(factor * (d.start[0] + i)) *
           std::sin(factor * (d.start[1] + j)) *
           std::sin(factor * (d.start[2] + k));
}

void initialize(Grid& g, const Parameters& p, const Domain& d) {
#ifdef WAVE_OMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j)
            for (int k = 1; k <= g.nz; ++k)
                g.current[g.index(i, j, k)] = shape(p, d, i, j, k);
}

double error(const Grid& g, const Parameters& p, const Domain& d, int step) {
    const double amplitude = std::cos(p.omega * (p.dt * step));
    double result = 0;
#ifdef WAVE_OMP
#pragma omp parallel for collapse(2) reduction(max:result) schedule(static)
#endif
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j)
            for (int k = 1; k <= g.nz; ++k) {
                const double value = g.current[g.index(i, j, k)];
                const double diff = std::isfinite(value) ?
                    std::abs(value - shape(p, d, i, j, k) * amplitude) :
                    std::numeric_limits<double>::infinity();
                result = std::max(result, diff);
            }
    result = d.maximum(result);
    if (!std::isfinite(result)) throw std::runtime_error("nonfinite numerical field/error");
    return result;
}

void dump(const Grid& g, const Parameters& p, const Domain& d) {
    if (p.dump.empty()) return;
    std::vector<double> field;
    if (d.rank == 0) field.assign(multiply(multiply(p.n, p.n), p.n), 0);
#ifdef WAVE_MPI
    const int local_count = static_cast<int>(multiply(multiply(g.nx, g.ny), g.nz));
    std::vector<double> packed(local_count);
    int offset = 0;
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j)
            for (int k = 1; k <= g.nz; ++k) packed[offset++] = g.current[g.index(i, j, k)];
    int meta[6] = {d.start[0], d.start[1], d.start[2], g.nx, g.ny, g.nz};
    if (d.rank != 0) {
        checked(MPI_Send(meta, 6, MPI_INT, 0, 100, d.cart), "MPI_Send dump metadata");
        checked(MPI_Send(packed.data(), local_count, MPI_DOUBLE, 0, 101, d.cart), "MPI_Send dump field");
    } else {
        for (int rank = 0; rank < d.ranks; ++rank) {
            if (rank != 0) {
                checked(MPI_Recv(meta, 6, MPI_INT, rank, 100, d.cart, MPI_STATUS_IGNORE), "MPI_Recv dump metadata");
                packed.resize(multiply(multiply(meta[3], meta[4]), meta[5]));
                checked(MPI_Recv(packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE, rank, 101,
                                 d.cart, MPI_STATUS_IGNORE), "MPI_Recv dump field");
            }
            std::size_t pos = 0;
            for (int i = 1; i <= meta[3]; ++i)
                for (int j = 1; j <= meta[4]; ++j)
                    for (int k = 1; k <= meta[5]; ++k)
                        field[(static_cast<std::size_t>(meta[0] + i) * p.n + meta[1] + j) * p.n + meta[2] + k] = packed[pos++];
        }
    }
#else
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j)
            for (int k = 1; k <= g.nz; ++k)
                field[(static_cast<std::size_t>(i) * p.n + j) * p.n + k] = g.current[g.index(i, j, k)];
#endif
    if (d.rank == 0) {
        std::ofstream out(p.dump.c_str());
        if (!out) throw std::runtime_error("cannot open dump: " + p.dump);
        out << std::setprecision(17) << "{\"n\":" << p.n << ",\"values\":[";
        for (std::size_t i = 0; i < field.size(); ++i) {
            if (i) out << ',';
            out << field[i];
        }
        out << "]}\n";
        out.close();
        if (!out) throw std::runtime_error("cannot write dump: " + p.dump);
    }
}

const char* mode() {
#if defined(WAVE_MPI) && defined(WAVE_OMP)
    return "hybrid";
#elif defined(WAVE_MPI)
    return "mpi";
#elif defined(WAVE_OMP)
    return "omp";
#else
    return "seq";
#endif
}

void run(const Parameters& p) {
    Domain d(p);
    Grid g(d);
    initialize(g, p, d);
    double final_error = error(g, p, d, 0), max_error = final_error, elapsed = 0;
#ifdef WAVE_MPI
    checked(MPI_Barrier(d.cart), "MPI_Barrier");
#endif
    for (int step = 1; step <= p.steps; ++step) {
        const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
        g.exchange(d);
        g.advance(p, d, step == 1);
        elapsed += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        final_error = error(g, p, d, step);
        max_error = std::max(max_error, final_error);
    }
    elapsed = d.maximum(elapsed);
    const int threads = static_cast<int>(d.maximum(d.threads));
    if (!std::isfinite(elapsed)) throw std::runtime_error("nonfinite elapsed time");
    dump(g, p, d);
    if (d.rank == 0) {
        std::cout << std::setprecision(17)
                  << "{\"variant\":1,\"mode\":\"" << mode() << "\",\"n\":" << p.n
                  << ",\"intervals\":" << p.n - 1 << ",\"interior\":" << p.n - 2
                  << ",\"lengths\":[" << p.lengths[0] << ',' << p.lengths[1] << ',' << p.lengths[2]
                  << "],\"h\":[" << p.h[0] << ',' << p.h[1] << ',' << p.h[2]
                  << "],\"dt\":" << p.dt << ",\"steps\":" << p.steps << ",\"t_final\":" << p.final_time
                  << ",\"ranks\":" << d.ranks << ",\"dims\":[" << d.dims[0] << ',' << d.dims[1] << ',' << d.dims[2]
                  << "],\"threads\":" << threads << ",\"time_s\":" << elapsed
                  << ",\"error_final\":" << final_error << ",\"error_max_time\":" << max_error
                  << ",\"timing_scope\":\"compute+halo; first step included; initialization, analytical errors, error collectives, dump and I/O excluded\"}\n";
        if (!std::cout) throw std::runtime_error("cannot write result");
    }
#ifdef WAVE_MPI
    checked(MPI_Comm_free(&d.cart), "MPI_Comm_free");
#endif
}

}

int main(int argc, char** argv) {
#ifdef WAVE_MPI
    int provided = MPI_THREAD_SINGLE;
#ifdef WAVE_OMP
    const int requested = MPI_THREAD_FUNNELED;
#else
    const int requested = MPI_THREAD_SINGLE;
#endif
    const int init_status = MPI_Init_thread(&argc, &argv, requested, &provided);
    if (init_status != MPI_SUCCESS) {
        std::cerr << "error: MPI_Init_thread failed\n";
        return EXIT_FAILURE;
    }
#endif
    try {
#ifdef WAVE_MPI
        wave::checked(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
        if (provided < requested) throw std::runtime_error("MPI thread support below requested level");
#endif
        const wave::Parameters p = wave::parse(argc, argv);
        if (p.help) {
            int rank = 0;
#ifdef WAVE_MPI
            wave::checked(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
#endif
            if (rank == 0)
                std::cout << "Usage: wave_" << wave::mode()
                          << " [--n N] [--lx L] [--ly L] [--lz L] [--steps K] [--dt DT]"
#ifdef WAVE_MPI
                          << " [--dims PX PY PZ]"
#endif
                          << " [--dump PATH] [--help]\n";
        } else wave::run(p);
#ifdef WAVE_MPI
        if (MPI_Finalize() != MPI_SUCCESS) {
            std::cerr << "error: MPI_Finalize failed\n";
            return EXIT_FAILURE;
        }
#endif
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
#ifdef WAVE_MPI
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "error: unknown failure\n";
#ifdef WAVE_MPI
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
        return EXIT_FAILURE;
    }
}
