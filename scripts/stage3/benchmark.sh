#!/bin/bash
#SBATCH --job-name=wave-stage3
#SBATCH --partition=low
#SBATCH --nodelist=pg8
#SBATCH --nodes=1
#SBATCH --ntasks=96
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=benchmark-%j.out
#SBATCH --error=benchmark-%j.err

set -eo pipefail
: "${SLURM_JOB_ID:?Slurm allocation required}"
test "${SLURM_JOB_NUM_NODES:?}" = 1
test "$(hostname -s)" = "${SLURMD_NODENAME:?}"
test -r source/Makefile
test -r bind.py
source /etc/profile.d/modules.sh
module load mpi/mpich/4.3.0
set -ux
date -u
scontrol show job "$SLURM_JOB_ID"
lscpu
module list
gcc --version
test "$(gcc -dumpfullversion)" = 10.3.1
mpicc -show
mpiexec -info
unset GOMP_CPU_AFFINITY GOMP_DEBUG OMP_DISPLAY_ENV OMP_DISPLAY_AFFINITY OMP_AFFINITY_FORMAT
unset OMP_PLACES OMP_PROC_BIND OMP_WAIT_POLICY
export OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=4 OMP_MAX_ACTIVE_LEVELS=1
export MPIEXEC=mpiexec MPIEXEC_FLAGS='-launcher slurm -bind-to none'

mkdir raw warmups smoke
sha256sum source/Makefile source/src/*.c source/src/*.h source/tests/*.py benchmark.sh bind.py > source.sha256
make -C source clean > clean.out 2> clean.err
make -C source seq mpi hybrid CC=gcc MPICC=mpicc OMPFLAGS=-fopenmp \
    CFLAGS='-O3 -std=c99 -Wall -Wextra -pedantic' > build.out 2> build.err
test ! -s build.err
make -C source test-mpi test-hybrid > tests.out 2> tests.err

python3 -u - <<'PY'
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


STARTED = time.monotonic()
HERE = Path.cwd()
P = Path("/sys/devices/system/cpu")
cores = {}
for cpu in sorted(os.sched_getaffinity(0)):
    topology = P / ("cpu%d/topology" % cpu)
    key = tuple(int((topology / name).read_text()) for name in ("physical_package_id", "core_id"))
    cores.setdefault(key, []).append(cpu)
sockets = sorted(set(socket for socket, _ in cores))
if (len(sockets) != 2 or len(cores) != 48 or len(os.sched_getaffinity(0)) != 96
        or any(len(cpus) != 2 for cpus in cores.values())):
    raise SystemExit("Expected the whole 2-socket 48-physical-core allocation")
physical = [[cores[key][0] for key in sorted(cores) if key[0] == socket] for socket in sockets]
if any(len(cpus) != 24 for cpus in physical):
    raise SystemExit("Expected 24 physical cores per socket")
Path("allocation-cpus.json").write_text(json.dumps(
    [{"socket": socket, "core": core, "siblings": cpus}
     for (socket, core), cpus in sorted(cores.items())], indent=2) + "\n")

layouts = [("seq", 1, 1)]
for workers in (4, 8, 16, 32):
    layouts.extend([("mpi", workers, 1), ("hybrid", workers // 4, 4)])


def label(layout):
    return "{}-p{}-t{}".format(*layout)


def require(condition, where, reason):
    if not condition:
        raise RuntimeError("{}: {}".format(where, reason))


def run(layout, n, steps, lengths, base, reference=None, smoke=False):
    mode, ranks, threads = layout
    workers = ranks * threads
    cpus = (physical[0][:1] if workers == 1
            else physical[0][:workers // 2] + physical[1][:workers // 2])
    mask = ",".join(map(str, cpus))
    dump = base.with_suffix(".json")
    command = [sys.executable, "bind.py", str(ranks), str(threads), mask,
               str(base) if smoke else "-", "./source/build/wave_" + mode,
               "--n", str(n), "--steps", str(steps)]
    for axis, length in zip("xyz", lengths):
        command.extend(["--l" + axis, repr(length)])
    if smoke:
        command.extend(["--dump", str(dump)])
    if mode != "seq":
        command = ["mpiexec", "-launcher", "slurm", "-bind-to", "none", "-n", str(ranks)] + command
    require(time.monotonic() - STARTED < 27 * 60, base, "stopping before allocation limit")
    print("START", base, json.dumps(command), flush=True)
    stdout, stderr = base.with_suffix(".out"), base.with_suffix(".err")
    with stdout.open("x") as out, stderr.open("x") as err:
        subprocess.run(command, cwd=str(HERE), stdout=out, stderr=err, check=True, timeout=180)

    if smoke:
        expected = {}
        for rank in range(ranks):
            assigned = cpus[rank * threads:(rank + 1) * threads]
            actual = json.loads(Path(str(base) + ".rank" + str(rank)).read_text())
            require(actual == assigned, base, "wrong rank mask for rank {}".format(rank))
            for worker, cpu in enumerate(assigned):
                expected[rank, worker] = cpu
        seen = {}
        for line in stderr.read_text().splitlines():
            match = re.fullmatch(r"rank=(\d+) worker=(\d+) team=(\d+) affinity=(\d+)", line)
            require(mode == "hybrid" and match is not None, stderr, "unexpected stderr: " + line)
            rank, worker, team, cpu = map(int, match.groups())
            require(team == threads and expected.get((rank, worker)) == cpu,
                    stderr, "wrong thread binding: " + line)
            seen[rank, worker] = cpu
        if mode == "hybrid":
            require(seen == expected, stderr, "missing OpenMP thread-affinity records")
    else:
        require(stderr.stat().st_size == 0, stderr, "unexpected stderr")

    lines = stdout.read_text().splitlines()
    require(len(lines) == steps + 2, stdout, "wrong count of step lines")
    report = json.loads(lines[-1])
    for key, value in dict(variant=1, mode=mode, n=n, lengths=list(lengths),
                           steps=steps, ranks=ranks, threads=threads).items():
        require(report[key] == value, stdout, "wrong " + key)
    dims = report["dims"]
    require(len(dims) == 3 and all(type(d) is int and 1 <= d <= n - 2 for d in dims)
            and dims[0] * dims[1] * dims[2] == ranks, stdout, "wrong Cartesian layout")
    dt = report["dt"]
    require(abs(dt - 0.8 / math.sqrt(sum(((n - 1) / length) ** 2 for length in lengths))) < 1e-15
            and report["t_final"] == dt * steps, stdout, "wrong time grid")
    require(math.isfinite(report["time_s"]) and report["time_s"] > 0, stdout, "invalid compute time")
    trace = []
    for step, line in enumerate(lines[:-1]):
        match = re.fullmatch(r"step=(\d+) t=(\S+) error=(\S+)", line)
        require(match is not None, stdout, "invalid step line")
        instant, error = map(float, match.groups()[1:])
        require(int(match[1]) == step and instant == step * dt and math.isfinite(error) and error >= 0,
                stdout, "invalid step values")
        trace.append(error)
    require(trace[0] == 0 and trace[-1] == report["error_final"] and max(trace) == report["error_max_time"],
            stdout, "inconsistent error summary")
    if reference is not None:
        require(max(abs(a - b) for a, b in zip(trace, reference)) <= 3e-12,
                stdout, "error trace disagrees with sequential")
    print("OK", base, "time_s={:.9g}".format(report["time_s"]), flush=True)
    return report, trace


reference = field = None
for layout in layouts:
    base = Path("smoke") / label(layout)
    _, trace = run(layout, 9, 6, (1.0, math.pi, 2.0), base, reference, smoke=True)
    dump = json.loads(base.with_suffix(".json").read_text())
    values = dump["values"]
    require(dump["n"] == 9 and len(values) == 9 ** 3 and all(map(math.isfinite, values)),
            base, "invalid dump")
    require(all(values[(i * 9 + j) * 9 + k] == 0
                for i in range(9) for j in range(9) for k in range(9)
                if 0 in (i, j, k) or 8 in (i, j, k)), base, "nonzero face")
    if field is None:
        reference, field = trace, values
    else:
        require(max(abs(a - b) for a, b in zip(field, values)) <= 3e-12,
                base, "field disagrees with sequential")
print("Placement and uneven-grid full-field smoke passed", flush=True)

metrics = ["time_s", "error_final", "error_max_time"]
columns = ["n", "length", "mode", "ranks", "threads", "workers", "dims", "dt"]
with open("runs.csv", "x", newline="") as runs, open("medians.csv", "x", newline="") as medians:
    samples = csv.writer(runs)
    summary = csv.writer(medians)
    samples.writerow(columns + ["repeat"] + metrics)
    summary.writerow(columns + ["repeats"] + metrics)
    for n in (128, 256, 512):
        for length_label, length in (("1", 1.0), ("pi", math.pi)):
            reference = None
            for layout in layouts:
                mode, ranks, threads = layout
                tag = "n{}-l{}-{}".format(n, length_label, label(layout))
                warmup, trace = run(layout, n, 20, (length,) * 3, Path("warmups") / tag, reference)
                if mode == "seq":
                    reference = trace
                data = [n, length, mode, ranks, threads, ranks * threads,
                        "x".join(map(str, warmup["dims"])), warmup["dt"]]
                timings = []
                for repeat in (1, 2, 3):
                    base = Path("raw") / (tag + "-r" + str(repeat))
                    report, _ = run(layout, n, 20, (length,) * 3, base, reference)
                    require(report["dims"] == warmup["dims"] and report["dt"] == warmup["dt"],
                            base, "run layout or time grid changed from warmup")
                    values = [report[key] for key in metrics]
                    samples.writerow(data + [repeat] + values)
                    runs.flush()
                    timings.append(values)
                summary.writerow(data + [len(timings)] + [statistics.median(v) for v in zip(*timings)])
                medians.flush()
PY
date -u
