CXX = g++
CXX_OMP = $(CXX)
MPICXX = mpicxx
CPPFLAGS =
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -pedantic
LDFLAGS =
LDLIBS =
OMPFLAGS = -fopenmp
PYTHON = python3
MPIEXEC = mpiexec
MPIEXEC_FLAGS =
TEST_PROFILE = full

.PHONY: all seq omp mpi hybrid test test-serial test-omp test-mpi test-all qa-local qa-polus qa-polus-full smoke-polus require-lsf require-python submit-smoke submit-qa clean

all: seq omp mpi hybrid
seq: build/wave_seq
omp: build/wave_omp
mpi: build/wave_mpi
hybrid: build/wave_hybrid

build:
	mkdir -p build

build/wave_seq: src/main.cpp Makefile | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/wave_omp: src/main.cpp Makefile | build
	$(CXX_OMP) $(CPPFLAGS) $(CXXFLAGS) -DWAVE_OMP $(OMPFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

build/wave_mpi: src/main.cpp Makefile | build
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DWAVE_MPI $< $(LDFLAGS) $(LDLIBS) -o $@

build/wave_hybrid: src/main.cpp Makefile | build
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DWAVE_MPI -DWAVE_OMP $(OMPFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

require-python:
	bash scripts/check-python.sh "$(PYTHON)"

test: require-python
	$(MAKE) seq
	@printf '%s\n' 'AVAILABLE suite: only built backends run; unavailable backends are explicitly SKIPPED, not validated. Use test-all for strict coverage.'
	WAVE_TEST_PROFILE='$(TEST_PROFILE)' WAVE_TEST_MODE=available MPIEXEC='$(MPIEXEC)' MPIEXEC_FLAGS='$(MPIEXEC_FLAGS)' "$(PYTHON)" -m unittest discover -s tests -v

test-serial: require-python
	$(MAKE) seq
	WAVE_TEST_PROFILE='$(TEST_PROFILE)' WAVE_TEST_MODE=serial "$(PYTHON)" -m unittest discover -s tests -v

test-omp: require-python
	$(MAKE) seq omp
	WAVE_TEST_PROFILE='$(TEST_PROFILE)' WAVE_TEST_MODE=omp "$(PYTHON)" -m unittest discover -s tests -v

test-mpi: require-python
	$(MAKE) seq mpi hybrid
	WAVE_TEST_PROFILE='$(TEST_PROFILE)' WAVE_TEST_MODE=mpi MPIEXEC='$(MPIEXEC)' MPIEXEC_FLAGS='$(MPIEXEC_FLAGS)' "$(PYTHON)" -m unittest discover -s tests -v

test-all: require-python
	$(MAKE) all
	WAVE_TEST_PROFILE='$(TEST_PROFILE)' WAVE_TEST_MODE=all MPIEXEC='$(MPIEXEC)' MPIEXEC_FLAGS='$(MPIEXEC_FLAGS)' "$(PYTHON)" -m unittest discover -s tests -v

qa-local: test-omp
qa-polus: require-lsf
	$(MAKE) test-all TEST_PROFILE=bounded

qa-polus-full: require-lsf
	$(MAKE) test-all TEST_PROFILE=full

require-lsf:
	@test -n "$$LSB_JOBID" || { printf '%s\n' 'Refusing Polus runtime outside an LSF allocation.' >&2; exit 2; }

smoke-polus: require-lsf
	$(MAKE) all
	./build/wave_seq --n 15 --lx 1 --ly 2 --lz 3 --steps 2
	OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE ./build/wave_omp --n 15 --lx 1 --ly 2 --lz 3 --steps 2
	$(MPIEXEC) $(MPIEXEC_FLAGS) -n 5 ./build/wave_mpi --n 15 --lx 1 --ly 2 --lz 3 --steps 2
	OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE $(MPIEXEC) $(MPIEXEC_FLAGS) -n 3 ./build/wave_hybrid --n 15 --lx 1 --ly 2 --lz 3 --steps 2
	$(MPIEXEC) $(MPIEXEC_FLAGS) -n 4 ./build/wave_mpi --n 15 --lx 1 --ly 2 --lz 3 --steps 2 --dims 2 2 1

submit-smoke:
	bash scripts/submit-polus.sh smoke

submit-qa:
	bash scripts/submit-polus.sh qa

clean:
	rm -rf build
