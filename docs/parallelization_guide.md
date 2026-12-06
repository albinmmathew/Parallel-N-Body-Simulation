# Parallelization Guide: Sequential vs. Parallel Sections & OpenMP vs. MPI

This document explains which parts of the N-Body simulation (`nbody_seq.c`) can be parallelized, which parts must remain sequential, and how **OpenMP**, **MPI**, and the **Multi-Device Live Demo** compare.

---

## 1. Sequential vs. Parallel Sections in `nbody_seq.c`

In `nbody_seq.c`, the program has five main phases. Here is what **must run sequentially** and what **can run in parallel**:

| Section | Can Be Parallelized? | Why? |
| :--- | :--- | :--- |
| **1. Argument parsing & memory allocation** (`main`) | **Sequential** | Runs once at startup; negligible cost and sets up shared arrays. |
| **2. Body initialization** (`init_bodies`) | **Sequential** *(by default)* | Uses `rand()`, which has internal state (`srand(seed)`). Keeping it sequential guarantees deterministic, identical starting conditions across Sequential, OpenMP, and MPI. |
| **3. Outer time-step loop** (`for (s = 0; s < steps; s++)`) | **Sequential** *(inherent dependency)* | Step `s + 1` depends on the positions computed at the end of step `s`. You cannot compute future time steps before the current step finishes. |
| **4. Gravitational force calculation** (`compute_forces`) | **YES — Embarrassingly Parallel ($O(N^2)$)** | This is ~99% of the runtime. Each body `i`'s acceleration (`ax[i], ay[i], az[i]`) only *reads* `bodies[]` and *writes* to its own index `i`. There are **no write conflicts** between different `i` values, so threads/devices can compute different bodies simultaneously. |
| **5. Velocity & position update** (`update_bodies`) | **YES — Data Parallel ($O(N)$)** | Updating body `i`'s velocity and position depends only on `bodies[i]` and `ax[i], ay[i], az[i]`. Every body can be updated independently in parallel. |
| **6. Synchronization between `compute_forces` and `update_bodies`** | **Sequential Barrier** | All forces must finish before any body moves, and all bodies must finish moving before the next step begins. |

### Key Takeaway (Amdahl's Law)
- The **time-step loop** and **synchronization** are the sequential/serial fraction.
- Inside each step, **`compute_forces`** ($O(N^2)$) dominates as $N$ grows (e.g., $N = 10{,}000 \Rightarrow 10^8$ pair calculations per step), which is why parallelizing `compute_forces` yields large speedups.

---

## 2. OpenMP vs. MPI: Key Differences

| Feature | OpenMP (`nbody_omp.c`) | MPI (`nbody_mpi.c`) |
| :--- | :--- | :--- |
| **Parallelism Model** | **Shared-Memory** (threads inside 1 machine) | **Distributed-Memory** (processes across 1 or multiple machines) |
| **Memory Access** | All threads share the same `bodies` array in RAM. | Each process has its own private memory; data must be exchanged explicitly. |
| **How Work is Divided** | `#pragma omp parallel for` splits loop iterations `i` across CPU threads. | `counts` & `displs` split the `bodies` array into slices per rank (`MPI_Comm_rank`). |
| **Communication / Sync** | Implicit barrier at the end of `#pragma omp parallel for`. | Explicit calls: `MPI_Bcast` (initial data), `MPI_Allgatherv` (sync updated slices every step). |
| **Scalability Limit** | Limited to the CPU cores on **one** computer. | Scales across **many** computers over a network (clusters). |
| **Overhead** | Very low (thread creation/sync in nanoseconds–microseconds). | Higher (message serialization & network/IPC latency in `MPI_Allgatherv`). |
| **Code Complexity** | Minimal — a few `#pragma` directives added to sequential loops. | Higher — requires rank indexing, buffers, and collective communication. |

---

## 3. How the Multi-Device Live Demo Distributes Work

In the browser-based multi-device demo (`distributed_server.py` + `web/`):

- **Your laptop is only the Coordinator:** It holds the master `N`-body state, partitions index ranges `[start, end)` across connected devices, broadcasts positions, and collects updated slices. It does **not** run the $O(N^2)$ physics math for other devices.
- **Each connected device (phone, tablet, or another laptop) is a Compute Node:**
  - Its browser spawns a **Web Worker** (`web/worker.js`) that runs the $O(N^2)$ force calculations on **that device's own CPU** for its assigned slice.
  - Because `N` bodies are split into `N / K` slices across `K` devices, adding more devices reduces the per-device calculation load and lowers step time—just like MPI ranks over a network.
- *(Note: If you open multiple tabs on the same laptop, those tabs share that single laptop's CPU cores. To distribute across separate hardware, connect separate phones or laptops on the same Wi-Fi.)*
