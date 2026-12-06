#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Gravitational constant (scaled units for simulation stability) */
#define G_CONST 6.67430e-11
#define SOFTENING 1e-5

typedef struct {
    double mass;
    double x, y, z;
    double vx, vy, vz;
} Body;

/* Return a uniform random double in [min_val, max_val]. */
static double rand_range(double min_val, double max_val) {
    double scale = (double)rand() / (double)RAND_MAX;
    return min_val + scale * (max_val - min_val);
}

/* Initialize N bodies with mass, position, and velocity. */
void init_bodies(Body *bodies, int n, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < n; i++) {
        bodies[i].mass = rand_range(1.0e20, 1.0e24);
        bodies[i].x = rand_range(-1.0e6, 1.0e6);
        bodies[i].y = rand_range(-1.0e6, 1.0e6);
        bodies[i].z = rand_range(-1.0e6, 1.0e6);
        bodies[i].vx = rand_range(-100.0, 100.0);
        bodies[i].vy = rand_range(-100.0, 100.0);
        bodies[i].vz = rand_range(-100.0, 100.0);
    }
}

/* Compute gravitational accelerations for a local slice [start_idx, start_idx + local_n). */
void compute_forces_local(const Body *bodies, int n, int start_idx, int local_n,
                          double *ax, double *ay, double *az) {
    for (int idx = 0; idx < local_n; idx++) {
        int i = start_idx + idx;
        double fx = 0.0;
        double fy = 0.0;
        double fz = 0.0;

        for (int j = 0; j < n; j++) {
            if (i == j) {
                continue;
            }
            double dx = bodies[j].x - bodies[i].x;
            double dy = bodies[j].y - bodies[i].y;
            double dz = bodies[j].z - bodies[i].z;

            double dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING * SOFTENING;
            double inv_dist = 1.0 / sqrt(dist_sq);
            double inv_dist3 = inv_dist * inv_dist * inv_dist;

            double accel_mag = G_CONST * bodies[j].mass * inv_dist3;
            fx += accel_mag * dx;
            fy += accel_mag * dy;
            fz += accel_mag * dz;
        }

        ax[idx] = fx;
        ay[idx] = fy;
        az[idx] = fz;
    }
}

/* Update local slice of bodies using Symplectic Euler. */
void update_bodies_local(const Body *all_bodies, Body *local_bodies, int start_idx, int local_n,
                         const double *ax, const double *ay, const double *az, double dt) {
    for (int idx = 0; idx < local_n; idx++) {
        Body b = all_bodies[start_idx + idx];
        b.vx += ax[idx] * dt;
        b.vy += ay[idx] * dt;
        b.vz += az[idx] * dt;

        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.z += b.vz * dt;
        local_bodies[idx] = b;
    }
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 10;
    int steps = 100;
    double dt = 1.0;
    unsigned int seed = 42;

    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) steps = atoi(argv[2]);
    if (argc > 3) dt = atof(argv[3]);

    if (n <= 0 || steps <= 0 || dt <= 0.0) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s [num_bodies] [steps] [dt]\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    int *counts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));
    int *byte_counts = (int *)malloc((size_t)size * sizeof(int));
    int *byte_displs = (int *)malloc((size_t)size * sizeof(int));
    Body *bodies = (Body *)malloc((size_t)n * sizeof(Body));

    if (!counts || !displs || !byte_counts || !byte_displs || !bodies) {
        fprintf(stderr, "Rank %d: Memory allocation failed.\n", rank);
        free(counts);
        free(displs);
        free(byte_counts);
        free(byte_displs);
        free(bodies);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int base = n / size;
    int rem = n % size;
    int offset = 0;
    for (int r = 0; r < size; r++) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = offset;
        byte_counts[r] = counts[r] * (int)sizeof(Body);
        byte_displs[r] = displs[r] * (int)sizeof(Body);
        offset += counts[r];
    }

    int local_n = counts[rank];
    int start_idx = displs[rank];

    Body *local_bodies = (Body *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(Body));
    double *ax = (double *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(double));
    double *ay = (double *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(double));
    double *az = (double *)malloc((size_t)(local_n > 0 ? local_n : 1) * sizeof(double));

    if (!local_bodies || !ax || !ay || !az) {
        fprintf(stderr, "Rank %d: Local allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0) {
        init_bodies(bodies, n, seed);
        printf("MPI N-Body Simulation (N=%d, steps=%d, dt=%.2f, ranks=%d)\n",
               n, steps, dt, size);
        printf("Initial Body 0: pos=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f) mass=%.3e\n",
               bodies[0].x, bodies[0].y, bodies[0].z,
               bodies[0].vx, bodies[0].vy, bodies[0].vz,
               bodies[0].mass);
    }

    MPI_Bcast(bodies, n * (int)sizeof(Body), MPI_BYTE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (int s = 0; s < steps; s++) {
        compute_forces_local(bodies, n, start_idx, local_n, ax, ay, az);
        update_bodies_local(bodies, local_bodies, start_idx, local_n, ax, ay, az, dt);
        MPI_Allgatherv(local_bodies, byte_counts[rank], MPI_BYTE,
                       bodies, byte_counts, byte_displs, MPI_BYTE,
                       MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();

    if (rank == 0) {
        printf("Final   Body 0: pos=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f)\n",
               bodies[0].x, bodies[0].y, bodies[0].z,
               bodies[0].vx, bodies[0].vy, bodies[0].vz);
        printf("Elapsed time: %.6f seconds\n", end - start);
    }

    free(local_bodies);
    free(ax);
    free(ay);
    free(az);
    free(counts);
    free(displs);
    free(byte_counts);
    free(byte_displs);
    free(bodies);

    MPI_Finalize();
    return 0;
}
