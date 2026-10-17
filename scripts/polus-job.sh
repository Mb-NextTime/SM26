#!/usr/bin/env bash
set -euo pipefail
mode=${1:?missing mode}
root=${2:?missing project root}
qa_python=${3:-${WAVE_QA_PYTHON:-/polusfs/modules/anaconda/anaconda-3/bin/python3}}
if [[ -z ${LSB_JOBID:-} ]]; then
    printf '%s\n' 'Refusing solver execution outside an LSF allocation.' >&2
    exit 2
fi
case "$mode" in
    smoke) target=smoke-polus ;;
    qa) target=qa-polus ;;
    *) printf '%s\n' 'Invalid job mode' >&2; exit 2 ;;
esac
if [[ "$mode" == qa ]]; then
    bash "$root/scripts/check-python.sh" "$qa_python"
fi
if ! command -v module >/dev/null 2>&1; then
    printf '%s\n' 'module command unavailable in login job shell.' >&2
    exit 2
fi
module purge
module load OpenMPI/4.0.0
export OMP_DYNAMIC=FALSE
export OMP_NUM_THREADS=1
export MPIEXEC=mpiexec
export MPIEXEC_FLAGS='--bind-to none'
printf 'job_id=%s mode=%s host=%s\n' "$LSB_JOBID" "$mode" "$(hostname)"
date -Is
module list
g++ --version
mpicxx --showme:command
mpiexec --version
make -C "$root" clean
timeout 480 make -C "$root" "$target" CXX=g++ MPICXX=mpicxx MPIEXEC="$MPIEXEC" MPIEXEC_FLAGS="$MPIEXEC_FLAGS" PYTHON="$qa_python"
date -Is
