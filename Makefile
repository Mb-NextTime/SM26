CC = gcc
CC_OMP = $(CC)
MPICC = mpicc
NVCC = nvcc
HOST_COMP ?= $(MPICC)
ARCH ?= sm_60
CUDA_MPI_CPPFLAGS ?= $(shell $(HOST_COMP) --showme:compile)
CUDA_MPI_LDLIBS ?= $(shell $(HOST_COMP) --showme:link)
comma := ,
CPPFLAGS = -D_POSIX_C_SOURCE=200809L
CFLAGS = -O3 -std=c99 -Wall -Wextra -pedantic
LDFLAGS =
LDLIBS = -lm
ifeq ($(shell uname -s),Linux)
LDLIBS += -lrt
endif
OMPFLAGS = -fopenmp
CUDAFLAGS = -O3 --fmad=false
PYTHON = python3

.PHONY: all seq omp mpi hybrid cuda test test-mpi test-hybrid submit-stage1 clean

all: seq omp
seq: build/wave_seq
omp: build/wave_omp
mpi: build/wave_mpi
hybrid: build/wave_hybrid
cuda: build/wave_cuda

build:
	mkdir -p build

build/wave_seq: src/sequential.c src/common.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/sequential.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_omp: src/openmp.c src/common.h Makefile | build
	$(CC_OMP) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) src/openmp.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_mpi: src/mpi.c src/common.h Makefile | build
	$(MPICC) $(CPPFLAGS) $(CFLAGS) src/mpi.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_hybrid: src/mpi_openmp.c src/common.h Makefile | build
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) src/mpi_openmp.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_cuda: src/mpi_cuda.cu src/common.h Makefile | build
	$(NVCC) -ccbin "$(HOST_COMP)" -arch=$(ARCH) $(CPPFLAGS) $(patsubst -pthread,-Xcompiler=-pthread,$(CUDA_MPI_CPPFLAGS)) \
		$(CUDAFLAGS) src/mpi_cuda.cu $(LDFLAGS) \
		$(patsubst -Wl$(comma)%,-Xlinker=%,$(patsubst -pthread,-Xcompiler=-pthread,$(CUDA_MPI_LDLIBS))) $(LDLIBS) -lstdc++ -o $@

test:
	"$(PYTHON)" -c 'import sys; sys.exit("Python >=3.6 required" if sys.version_info < (3, 6) else 0)'
	$(MAKE) all
	"$(PYTHON)" -m unittest discover -s tests -v

test-mpi:
	"$(PYTHON)" -c 'import sys; sys.exit("Python >=3.6 required" if sys.version_info < (3, 6) else 0)'
	$(MAKE) seq mpi
	"$(PYTHON)" tests/mpi_checks.py

test-hybrid:
	"$(PYTHON)" -c 'import sys; sys.exit("Python >=3.6 required" if sys.version_info < (3, 6) else 0)'
	$(MAKE) seq hybrid
	"$(PYTHON)" tests/mpi_checks.py HybridChecks

submit-stage1:
	bash scripts/stage1.sh submit

clean:
	rm -rf build
