#!/bin/bash
#SBATCH --job-name=wave-mpi-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=wave-mpi-smoke-%j.out
#SBATCH --error=wave-mpi-smoke-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run this script inside a Slurm allocation}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
module load mpi/mpich/4.3.0
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE

make clean
make seq mpi CC=gcc MPICC=mpicc

mpiexec -n 4 ./build/wave_mpi --n 9 --steps 6 --lx 1 --ly 2 --lz 3
MPIEXEC=mpiexec MPIEXEC_FLAGS="" make test-mpi CC=gcc MPICC=mpicc
