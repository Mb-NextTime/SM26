CC = gcc
CC_OMP = $(CC)
CPPFLAGS = -D_POSIX_C_SOURCE=200809L
CFLAGS = -O3 -std=c99 -Wall -Wextra -pedantic
LDFLAGS =
LDLIBS = -lm
ifeq ($(shell uname -s),Linux)
LDLIBS += -lrt
endif
OMPFLAGS = -fopenmp
PYTHON = python3

.PHONY: all seq omp test submit-stage1 clean

all: seq omp
seq: build/wave_seq
omp: build/wave_omp

build:
	mkdir -p build

build/wave_seq: src/sequential.c src/common.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/sequential.c $(LDFLAGS) $(LDLIBS) -o $@

build/wave_omp: src/openmp.c src/common.h Makefile | build
	$(CC_OMP) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) src/openmp.c $(LDFLAGS) $(LDLIBS) -o $@

test:
	"$(PYTHON)" -c 'import sys; sys.exit("Python >=3.6 required" if sys.version_info < (3, 6) else 0)'
	$(MAKE) all
	"$(PYTHON)" -m unittest discover -s tests -v

submit-stage1:
	bash scripts/stage1.sh submit

clean:
	rm -rf build
