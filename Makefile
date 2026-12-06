CC = gcc
MPICC = mpicc
CFLAGS = -O2 -Wall -Wextra
LDFLAGS = -lm

all: nbody_seq nbody_omp nbody_mpi

nbody_seq: nbody_seq.c
	$(CC) $(CFLAGS) nbody_seq.c -o nbody_seq $(LDFLAGS)

nbody_omp: nbody_omp.c
	$(CC) $(CFLAGS) -fopenmp nbody_omp.c -o nbody_omp $(LDFLAGS)

nbody_mpi: nbody_mpi.c
	$(MPICC) $(CFLAGS) nbody_mpi.c -o nbody_mpi $(LDFLAGS)

test: all
	./nbody_seq 10 100 1.0
	./nbody_omp 10 100 1.0 4
	mpirun --oversubscribe -np 4 ./nbody_mpi 10 100 1.0

clean:
	rm -f nbody_seq nbody_omp nbody_mpi

.PHONY: all test clean
