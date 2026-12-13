#!/usr/bin/env bash
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 2; }
need() { command -v "$1" >/dev/null || die "Required executable not found: $1"; }
uint() { [[ $2 =~ ^(0|[1-9][0-9]{0,8})$ ]] || die "$1 must be an unsigned integer"; }

action=${1:-}
mode=${2:-smoke}
case "$action" in
    submit) [[ $# -le 2 ]] || die "Usage: $0 submit [smoke|cuda|seq|mpi|omp]" ;;
    run)
        [[ -n ${LSB_JOBID:-} ]] || die 'Refusing execution outside an LSF allocation.'
        [[ $# == 2 ]] || die "Usage: $0 run MODE (inside the submitted job only)"
        ;;
    *) die "Usage: $0 submit [smoke|cuda|seq|mpi|omp]" ;;
esac
gpu=0
case "$mode" in
    smoke|cuda) gpu=1 ;;
    seq|mpi|omp) ;;
    *) die "Unknown Stage 4 mode: $mode" ;;
esac

ranks=${STAGE4_RANKS-1}
gpu_mode=${STAGE4_GPU_MODE-exclusive_process}
n=${STAGE4_N:-32}
k=${STAGE4_K:-20}
length=${STAGE4_L:-1}
repeats=${STAGE4_REPEATS:-1}
limit=${STAGE4_RUN_SECONDS:-180}
wall=${STAGE4_WALL_MINUTES:-10}
mem=${STAGE4_MEM_MB:-8192}
cpu_ranks=${STAGE4_MPI_RANKS:-20}
threads=${STAGE4_THREADS:-20}
[[ $ranks == 1 || $ranks == 2 ]] || die 'STAGE4_RANKS must be 1 or 2.'
case "$gpu_mode" in
    exclusive_process) gpu_request="num=$ranks:mode=exclusive_process" ;;
    shared) gpu_request="num=$ranks:mode=shared:j_exclusive=yes" ;;
    *) die 'STAGE4_GPU_MODE must be exclusive_process or shared (with job-exclusive GPUs).' ;;
esac
uint STAGE4_N "$n"
uint STAGE4_K "$k"
uint STAGE4_REPEATS "$repeats"
uint STAGE4_RUN_SECONDS "$limit"
uint STAGE4_WALL_MINUTES "$wall"
uint STAGE4_MEM_MB "$mem"
uint STAGE4_MPI_RANKS "$cpu_ranks"
uint STAGE4_THREADS "$threads"
(( n >= 3 && repeats >= 1 && limit >= 1 && limit <= 300 && wall >= 1 && wall <= 30 && mem >= 1 )) ||
    die 'Require N >= 3, repeats >= 1, run seconds in 1..300, wall minutes in 1..30 and memory >= 1 MB.'
(( cpu_ranks >= 1 && cpu_ranks <= 20 && threads >= 1 && threads <= 20 )) ||
    die 'CPU MPI ranks and OpenMP threads must be in 1..20.'
[[ $length =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] &&
    LC_ALL=C awk -v l="$length" 'BEGIN {exit !(l > 0 && l < 1e308)}' ||
    die 'STAGE4_L must be a positive finite length.'
if [[ $mode == seq || $mode == mpi || $mode == omp ]]; then
    awk -v n="$n" -v mem="$mem" 'BEGIN {exit !(24*n*n*n < mem*1048576)}' ||
        die 'Increase STAGE4_MEM_MB: even the three full CPU grids exceed the memory request.'
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ $action == submit ]]; then
    root=$(cd -- "$here/../.." && pwd -P)
    need bsub
    mkdir -p "$root/logs"
    output=$(mktemp -d "$root/logs/stage4-$mode-XXXXXXXX")
    mkdir "$output/work" "$output/work/src" "$output/work/tests"
    cp "$root/Makefile" "$output/work/"
    cp "$root/src/common.h" "$root/src/"*.c "$root/src/"*.cu "$output/work/src/"
    cp "$root/tests/"*.py "$output/work/tests/"
    cp "$here/polus.sh" "$output/polus.sh"

    lsf=(-q short -J "wave-stage4-$mode" -W "$wall" -n 20 -x
         -m polus-c4-ib.bmc.hpc.cs.msu.ru -R "span[hosts=1] rusage[mem=$mem]"
         -oo "$output/lsf.%J.out" -eo "$output/lsf.%J.err")
    if (( gpu )); then lsf+=(-gpu "$gpu_request"); fi
    printf 'Stage 4 logs and work tree: %s\n' "$output"
    printf -v job 'exec bash %q run %q' "$output/polus.sh" "$mode"
    printf '#!/bin/bash -l\n%s\n' "$job" | bsub "${lsf[@]}"
    exit
fi

read -r -a allocation <<< "${LSB_MCPU_HOSTS:-}"
[[ ${#allocation[@]} == 2 && ${allocation[1]} == 20 ]] ||
    die 'Expected a single LSF host with 20 slots (LSB_MCPU_HOSTS).'
output=$here
cd "$output/work"
exec >"$output/job.out" 2>"$output/job.err"

export LC_ALL=C OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1
unset MAKEFLAGS MFLAGS MAKEOVERRIDES
if [[ -n ${STAGE4_SETUP:-} ]]; then
    [[ $STAGE4_SETUP == /* && -r $STAGE4_SETUP ]] || die 'STAGE4_SETUP must be an absolute readable shell file.'
    source "$STAGE4_SETUP"
elif (( gpu )) || [[ $mode == mpi ]]; then
    type module >/dev/null 2>&1 || die 'module unavailable; set STAGE4_SETUP for the MPI/CUDA environment.'
    module load OpenMPI/4.0.0
fi

printf 'job=%s allocation=%s mode=%s N=%s K=%s L=%s repeats=%s limit_s=%s\n' \
    "$LSB_JOBID" "$LSB_MCPU_HOSTS" "$mode" "$n" "$k" "$length" "$repeats" "$limit"
hostname
date -u '+%Y-%m-%dT%H:%M:%SZ'
need make
need timeout
need taskset
cc=${CC:-gcc}
need "$cc"
"$cc" --version
mask=$(taskset -pc "$$")
printf '%s\n' "$mask"
first_cpu=${mask##*: }
first_cpu=${first_cpu%%[,-]*}
[[ $first_cpu =~ ^[0-9]+$ ]] || die 'Could not identify one CPU for the sequential baseline.'

if [[ $mode == mpi && ! ${MPIEXEC_FLAGS+x} ]]; then
    MPIEXEC_FLAGS='--map-by core --bind-to core'
fi
export STAGE4_RANKS=$ranks MPIEXEC=${MPIEXEC:-mpiexec} MPIEXEC_FLAGS=${MPIEXEC_FLAGS:-}
if (( gpu )) || [[ $mode == mpi ]]; then
    need "$MPIEXEC"
    mpicc=${MPICC:-mpicc}
    need "$mpicc"
    "$MPIEXEC" --version
    [[ $MPIEXEC_FLAGS != *"'"* && $MPIEXEC_FLAGS != *'"'* && $MPIEXEC_FLAGS != *'\'* &&
       $MPIEXEC_FLAGS != *$'\n'* && $MPIEXEC_FLAGS != *$'\r'* ]] ||
        die 'Use whitespace-separated MPIEXEC_FLAGS or a launcher wrapper as MPIEXEC for complex arguments.'
    read -r -a flags <<< "$MPIEXEC_FLAGS"
    launcher=("$MPIEXEC")
    if (( ${#flags[@]} )); then launcher+=("${flags[@]}"); fi
    launch_ranks=$ranks
    if [[ $mode == mpi ]]; then launch_ranks=$cpu_ranks; fi
    printf 'MPI launcher:'; printf ' %q' "${launcher[@]}"; printf ' -n %s\n' "$launch_ranks"
    if (( gpu )); then
        printf 'LSF GPU request: %s\n' "$gpu_request"
        nvcc=${NVCC:-/usr/local/cuda-10.2/bin/nvcc}
        if [[ $nvcc == /usr/local/cuda-10.2/bin/nvcc ]]; then
            export PATH="/usr/local/cuda-10.2/bin:$PATH"
            export LD_LIBRARY_PATH="/usr/local/cuda-10.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        need "$nvcc"
        need nvidia-smi
        "$nvcc" --version
        for field in command compile link; do
            printf 'MPI compiler wrapper --showme:%s: ' "$field"
            "$mpicc" "--showme:$field"
        done
        nvidia-smi --query-gpu=index,uuid,name,compute_mode,memory.total,memory.free --format=csv
        printf 'Job CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}"
    fi
    timeout -k 10s "${limit}s" "${launcher[@]}" -n "$launch_ranks" bash -c '
        set -eu
        mask=$(grep "^Cpus_allowed_list:" /proc/self/status)
        printf "rank=%s host=%s CUDA_VISIBLE_DEVICES=%s %s\n" \
            "${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-?}}" "$(hostname)" "${CUDA_VISIBLE_DEVICES-<unset>}" "$mask"
        if [[ $1 == 1 ]]; then
            [[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != -1 ]] ||
                { printf "GPU allocation is not visible to the MPI rank\n" >&2; exit 2; }
            IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
            (( ${#devices[@]} <= $2 )) ||
                { printf "MPI rank sees more GPUs than requested\n" >&2; exit 2; }
        fi
    ' bash "$gpu" "$ranks"
fi

run_timed() {
    local prefix=$1 status=0
    shift
    printf '%q ' "$@" > "$prefix.command"
    printf '\n' >> "$prefix.command"
    local TIMEFORMAT='real %R user %U sys %S'
    { time timeout -k 10s "${limit}s" "$@" >"$prefix.out" 2>"$prefix.err"; } 2>"$prefix.wall" || status=$?
    printf '%s\n' "$status" > "$prefix.exit"
    if (( status != 0 )); then
        printf 'Command failed (%s): %s\n' "$status" "$prefix" >&2
        return "$status"
    fi
}

snapshot_compute_apps() {
    local prefix="$output/compute-apps.$1" status=0
    timeout -k 2s 10s nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name --format=csv \
        >"$prefix.out" 2>"$prefix.err" || status=$?
    printf '%s\n' "$status" >"$prefix.exit" ||
        printf 'Could not record compute-apps snapshot status (%s): %s\n' "$status" "$prefix" >&2
}

case "$mode" in
    smoke|cuda)
        targets=(cuda)
        if [[ $mode == smoke ]]; then targets+=(seq); fi
        make "${targets[@]}" CC="$cc" NVCC="$nvcc" MPICC="$mpicc" ARCH=sm_60 HOST_COMP="$mpicc"
        solver=("${launcher[@]}" -n "$ranks" build/wave_cuda)
        ;;
    seq)
        make seq CC="$cc" CPPFLAGS='-D_POSIX_C_SOURCE=200809L -DWAVE_STAGE4_TIMINGS'
        solver=(taskset -c "$first_cpu" build/wave_seq)
        ;;
    mpi)
        make mpi MPICC="$mpicc" CPPFLAGS='-D_POSIX_C_SOURCE=200809L -DWAVE_STAGE4_TIMINGS'
        solver=("${launcher[@]}" -n "$cpu_ranks" build/wave_mpi)
        ;;
    omp)
        need lscpu
        selected=$(lscpu -b -p=CPU,CORE,SOCKET | awk -F, -v allowed="${mask##*: }" -v limit="$threads" '
            BEGIN {
                count = split(allowed, ranges, ",")
                for (i = 1; i <= count; i++) {
                    edges = split(ranges[i], range, "-")
                    last = (edges == 2 ? range[2] : range[1])
                    for (cpu = range[1]; cpu <= last; cpu++) permitted[cpu] = 1
                }
            }
            !/^#/ && permitted[$1] && !seen[$3 ":" $2]++ { print $1; if (++chosen == limit) exit }
        ')
        read -r -a cpus <<< "${selected//$'\n'/ }"
        [[ ${#cpus[@]} == "$threads" ]] || die 'Fewer distinct physical cores in the job CPU mask than requested threads.'
        cpu_list=$(IFS=,; printf '%s' "${cpus[*]}")
        printf 'OpenMP allowed CPU list (one CPU per physical core): %s\n' "$cpu_list"
        make omp CC="$cc" CC_OMP="${CC_OMP:-$cc}" CPPFLAGS='-D_POSIX_C_SOURCE=200809L -DWAVE_STAGE4_TIMINGS'
        unset OMP_PLACES OMP_PROC_BIND
        export OMP_NUM_THREADS=$threads GOMP_CPU_AFFINITY="${cpus[*]}"
        solver=(taskset -c "$cpu_list" build/wave_omp)
        ;;
esac
if (( gpu )); then
    trap 'status=$?; snapshot_compute_apps after || :; exit "$status"' EXIT
    snapshot_compute_apps before
fi
if [[ $mode == smoke ]]; then
    python=${STAGE4_PYTHON:-python3}
    check_python() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 6))'; }
    if [[ -z ${STAGE4_PYTHON:-} ]] && ! check_python "$python"; then
        python=/polusfs/modules/anaconda/anaconda-3/bin/python3
    fi
    need "$python"
    check_python "$python" || die 'Python >=3.6 required for the CUDA numerical checks.'
    run_timed "$output/smoke" "$python" tests/cuda_checks.py -v
else
    for (( repeat=1; repeat<=repeats; repeat++ )); do
        run_timed "$output/$mode-r$repeat" "${solver[@]}" --n "$n" --steps "$k" \
            --lx "$length" --ly "$length" --lz "$length"
    done
fi
