# Parallel N-Body Gravitational Simulation

A sequential and parallel (OpenMP + MPI) 3D N-Body gravitational simulation with interactive Matplotlib visualization, performance benchmarking, and a multi-device distributed 3D/WebXR live demo.

## Project Structure

- `nbody_seq.c` — Baseline sequential C implementation
- `nbody_omp.c` — Shared-memory parallel implementation using OpenMP
- `nbody_mpi.c` — Distributed-memory parallel implementation using MPI
- `distributed_server.py` — Multi-device WebSocket coordinator server (Python stdlib)
- `web/index.html` & `web/worker.js` — Browser 3D/WebXR visualizer & Web Worker compute node
- `visualize.py` — 3D Matplotlib simulation visualizer with interactive controls
- `benchmark.py` — Automated benchmarking and speedup/efficiency plotting
- `test_verify.py` — End-to-end build and correctness verification across all three C implementations
- `Makefile` — Build targets for `nbody_seq`, `nbody_omp`, and `nbody_mpi`
- `docs/math_foundation.md` — Mathematical foundation and gravitational force equations
- `docs/parallelization_guide.md` — Sequential vs. parallel breakdown & OpenMP vs. MPI comparison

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

## Multi-Device Distributed 3D/WebXR Live Demo

Run a live browser-based demo where each connected device (laptop, phone, or browser tab) acts as a compute node and renders color-coded 3D particles with real-time speedup and efficiency metrics:

```powershell
python distributed_server.py --bodies 5000
```

1. Open `http://localhost:8000` on your main machine and click **Start** to record the 1-node baseline ($T_1$).
2. Open the printed Wi-Fi URL (`http://<your-ip>:8000`) on other phones/laptops on the same Wi-Fi (or open additional browser tabs) to add compute nodes and watch step time drop and speedup rise in real time.
3. Use the `2k`, `5k`, `10k`, `20k` presets to scale the number of bodies, drag to orbit the 3D view, and scroll to zoom.
