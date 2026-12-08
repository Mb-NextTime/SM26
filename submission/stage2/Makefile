CC = gcc
CC_OMP = $(CC)
MPICC = mpicc
CPPFLAGS = -D_POSIX_C_SOURCE=200809L
CFLAGS = -O3 -std=c99 -Wall -Wextra -pedantic
LDFLAGS =
LDLIBS = -lm
ifeq ($(shell uname -s),Linux)
LDLIBS += -lrt
endif
OMPFLAGS = -fopenmp

.PHONY: all seq omp mpi clean

all: seq omp
seq: build/wave_seq
omp: build/wave_omp
mpi: build/wave_mpi

build:
	mkdir -p build

build/wave_seq: src/sequential.c src/common.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/sequential.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_omp: src/openmp.c src/common.h Makefile | build
	$(CC_OMP) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) src/openmp.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_mpi: src/mpi.c src/common.h Makefile | build
	$(MPICC) $(CPPFLAGS) $(CFLAGS) src/mpi.c $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf build
