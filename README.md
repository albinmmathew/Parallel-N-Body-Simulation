# Parallel N-Body Gravitational Simulation

A sequential and parallel (OpenMP + MPI) 3D N-Body gravitational simulation with interactive Matplotlib visualization and performance benchmarking.

## Project Structure

- `nbody_seq.c` — Baseline sequential C implementation
- `nbody_omp.c` — Shared-memory parallel implementation using OpenMP
- `nbody_mpi.c` — Distributed-memory parallel implementation using MPI
- `visualize.py` — 3D Matplotlib simulation visualizer with interactive controls
- `benchmark.py` — Automated benchmarking and speedup/efficiency plotting
- `test_verify.py` — End-to-end build and correctness verification across all three implementations
- `Makefile` — Build targets for `nbody_seq`, `nbody_omp`, and `nbody_mpi`
- `docs/math_foundation.md` — Mathematical foundation and gravitational force equations

## Build & Run (WSL Ubuntu)

```bash
make all
./nbody_seq 100 100 1.0
./nbody_omp 100 100 1.0 4
mpirun --oversubscribe -np 4 ./nbody_mpi 100 100 1.0
```

## Visualization & Benchmarking (Windows Python)

```powershell
# Interactive 3D visualization
python visualize.py --bodies 15 --steps 150 --dt 10.0

# Headless snapshot
python visualize.py --bodies 15 --steps 150 --dt 10.0 --save output/nbody_sim.png --no-show

# Run benchmarks and generate graphs in output/
python benchmark.py --bodies 200 500 1000 --steps 50 --workers 1 2 4

# Verify all C implementations match
python test_verify.py
```
