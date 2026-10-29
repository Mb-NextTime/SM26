#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
mode=${1:-submit}
batch=${2:-small}
if [[ "$mode" == run ]]; then batch=${4:-small}; fi
case "$batch" in
    small) sizes='128 256'; lengths='1 3.1415926535897931'; repeats='1 2 3' ;;
    l1-r[123]) sizes=512; lengths=1; repeats=${batch##*-r} ;;
    lpi-r[123]) sizes=512; lengths=3.1415926535897931; repeats=${batch##*-r} ;;
    *) printf '%s\n' 'Batch must be small or l1-r1/2/3 or lpi-r1/2/3.' >&2; exit 2 ;;
esac
case "$mode" in
    submit)
        root=$(pwd -P)
        test -f "$root/src/sequential.c" -a -f "$root/src/openmp.c" -a -f "$root/scripts/stage1.sh" || { printf '%s\n' 'Run from the project root.' >&2; exit 2; }
        test -f "$root/checks/probe.cpp" || { printf '%s\n' 'Existing stage1 requires checks/probe.cpp for worker-mask verification; no job submitted.' >&2; exit 2; }
        if [[ "${WAVE_STAGE1_PILOT:-0}" == 1 ]]; then
            test -f "$root/checks/check.py" || { printf '%s\n' 'Existing pilot requires checks/check.py; no job submitted.' >&2; exit 2; }
        fi
        command -v bsub >/dev/null || { printf '%s\n' 'bsub unavailable; no job submitted.' >&2; exit 2; }
        mkdir -p "$root/logs"
        output=$(mktemp -d "$root/logs/stage1-$(date +%Y%m%d-%H%M%S).XXXXXX")
        printf 'Stage1 outputs: %s\n' "$output"
        bsub -q short -J wave-stage1 -W 00:30 -n 20 -x \
            -m 'polus-c4-ib.bmc.hpc.cs.msu.ru' \
            -R 'span[hosts=1] rusage[mem=8192]' \
            -oo "$output/scheduler.%J.out" -eo "$output/scheduler.%J.err" \
            timeout 1710 bash -l "$root/scripts/stage1.sh" run "$root" "$output" "$batch"
        exit $?
        ;;
    run) ;;
    *) printf '%s\n' 'Usage: bash scripts/stage1.sh submit|run ROOT OUTPUT' >&2; exit 2 ;;
esac
test -n "${LSB_JOBID:-}" || { printf '%s\n' 'Refusing execution outside an LSF allocation.' >&2; exit 2; }
root=${2:?missing project root}
output=${3:?missing output directory}
test -d "$output" || { printf '%s\n' 'Output directory missing.' >&2; exit 2; }
exec > >(tee "$output/job.out") 2> >(tee "$output/job.err" >&2)
started=$SECONDS
hostname
printf 'batch=%s\n' "$batch"
tar -cf "$output/source.tar" -C "$root" Makefile README.md AGENTS.md src/sequential.c src/openmp.c src/common.h scripts/stage1.sh checks
read -r -a allocation <<< "${LSB_MCPU_HOSTS:-}"
test "${#allocation[@]}" -eq 2 -a "${allocation[1]:-}" = 20 || { printf '%s\n' 'Expected one host with20 slots.' >&2; exit 2; }
type module >/dev/null 2>&1 || { printf '%s\n' 'module unavailable in job shell.' >&2; exit 2; }
module purge
module load OpenMPI/4.0.0
unset MAKEFLAGS MFLAGS MAKEOVERRIDES OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
export LC_ALL=C OMP_DYNAMIC=FALSE
printf 'job=%s allocation=%s output=%s\n' "$LSB_JOBID" "$LSB_MCPU_HOSTS" "$output"
date -Is
module list
gcc --version
g++ --version
lscpu
lscpu -b -p=CPU,CORE,SOCKET
taskset -pc $$
allowed=$(taskset -pc $$)
allowed=${allowed##*: }
cpus=()
while IFS= read -r cpu; do cpus+=("$cpu"); done < <(
    lscpu -b -p=CPU,CORE,SOCKET | sort -t, -k3,3n -k2,2n -k1,1n | awk -F, -v allowed="$allowed" '
        BEGIN {
            n=split(allowed, ranges, ",")
            for(i=1;i<=n;i++) {
                m=split(ranges[i], edge, "-")
                last=(m==2 ? edge[2] : edge[1])
                for(cpu=edge[1];cpu<=last;cpu++) permitted[cpu]=1
            }
        }
        !/^#/ && permitted[$1] && !seen[$3 ":" $2]++ {print $1}
    '
)
test "${#cpus[@]}" -ge 16 || { printf '%s\n' 'Fewer than16 allowed physical cores.' >&2; exit 2; }
printf 'Selected one CPU per physical core (compact socket/core order): %s\n' "${cpus[*]:0:16}"
printf '%s\n' 'Selection is not worker-mask proof; inspect actual GNU thread affinity in the pilot.'
make -C "$root" clean
make -C "$root" seq omp CC=gcc CC_OMP=gcc
cd "$root"
g++ -O2 -std=c++11 -fopenmp checks/probe.cpp -o build/affinity-probe
selected=("${cpus[@]:0:16}")
affinity=$(IFS=,; printf '%s' "${selected[*]}")
OMP_NUM_THREADS=16 GOMP_CPU_AFFINITY="${selected[*]}" taskset -c "$affinity" build/affinity-probe > "$output/worker-masks.txt"
if [[ "${WAVE_STAGE1_PILOT:-0}" == 1 ]]; then
    cd "$root"
    g++ -O2 -std=c++11 -fopenmp checks/probe.cpp -o build/affinity-probe
    selected=("${cpus[@]:0:16}")
    affinity=$(IFS=,; printf '%s' "${selected[*]}")
    OMP_NUM_THREADS=16 GOMP_CPU_AFFINITY="${selected[*]}" taskset -c "$affinity" build/affinity-probe > "$output/worker-masks.txt"
    GOMP_CPU_AFFINITY="${selected[*]}" taskset -c "$affinity" /polusfs/modules/anaconda/anaconda-3/bin/python3 checks/check.py "$output"
    for threads in 1 16; do
        backend=omp
        if [[ "$threads" == 1 ]]; then backend=seq; fi
        selected=("${cpus[@]:0:threads}")
        affinity=$(IFS=,; printf '%s' "${selected[*]}")
        prefix="$output/pilot-n512-${backend}-t${threads}"
        export OMP_NUM_THREADS=$threads GOMP_CPU_AFFINITY="${selected[*]}"
        TIMEFORMAT='real %R user %U sys %S'
        if { time taskset -c "$affinity" "build/wave_$backend" --n 512 --steps 20 > "$prefix.out" 2> "$prefix.err"; } 2> "$prefix.wall"; then
            printf '0\n' > "$prefix.exit"
        else
            status=$?
            printf '%s\n' "$status" > "$prefix.exit"
            exit "$status"
        fi
    done
    exit 0
fi
printf 'batch\tjob_id\thost\tn\tlength\trepeat\tbackend\tthreads\tcpus\tstart\tend\texit\tprefix\n' > "$output/runs.tsv"
for length in $lengths; do
    label=l1
    if [[ "$length" != 1 ]]; then label=lpi; fi
    for n in $sizes; do
        for repeat in $repeats; do
            for threads in 1 2 4 8 16; do
                # Conservative per-call allowance from the pilot, plus margin.
                reserve=$((540 * n * n * n / 512 / 512 / 512 / threads + 30))
                if (( SECONDS - started + reserve > 1500 )); then
                    printf 'Safe budget reached before N=%s L=%s r=%s t=%s; remaining calls not started.\n' "$n" "$length" "$repeat" "$threads"
                    exit 75
                fi
                backend=omp
                if [[ "$threads" == 1 ]]; then backend=seq; fi
                selected=("${cpus[@]:0:threads}")
                affinity=$(IFS=,; printf '%s' "${selected[*]}")
                export OMP_NUM_THREADS=$threads GOMP_CPU_AFFINITY="${selected[*]}"
                prefix="$output/${label}-n${n}-${backend}-t${threads}-r${repeat}"
                printf '%s N=%s L=%s threads=%s repeat=%s CPUs=%s\n' "$backend" "$n" "$length" "$threads" "$repeat" "$affinity"
                date -Is
                begin=$(date -Is)
                TIMEFORMAT='real %R user %U sys %S'
                status=0
                if { time taskset -c "$affinity" "$root/build/wave_$backend" --n "$n" \
                    --lx "$length" --ly "$length" --lz "$length" --steps 20 \
                    > "$prefix.out" 2> "$prefix.err"; } 2> "$prefix.wall"; then
                    status=0
                else
                    status=$?
                fi
                printf '%s\n' "$status" > "$prefix.exit"
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$batch" "$LSB_JOBID" "$(hostname)" "$n" "$length" "$repeat" "$backend" "$threads" "$affinity" "$begin" "$(date -Is)" "$status" "${prefix##*/}" >> "$output/runs.tsv"
                if (( status != 0 )); then
                    printf 'Solver failed (%s): %s\n' "$status" "$prefix" >&2
                    exit "$status"
                fi
            done
        done
    done
done
date -Is
