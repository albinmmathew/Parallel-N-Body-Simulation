"""Benchmark sequential, OpenMP, and MPI N-Body simulations and plot performance graphs."""

import argparse
import csv
import os
import re
import subprocess
from typing import Dict, List

import matplotlib.pyplot as plt

TIME_PATTERN = re.compile(r"Elapsed time:\s*([0-9.]+)\s*seconds")


def run_wsl_cmd(cmd: str) -> float:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    drive = repo_dir[0].lower()
    rel_path = repo_dir[2:].replace("\\", "/")
    wsl_dir = f"/mnt/{drive}{rel_path}"

    full_cmd = f"cd '{wsl_dir}' && {cmd}"
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash", "-c", full_cmd],
        capture_output=True,
        text=True,
        check=True,
    )
    match = TIME_PATTERN.search(proc.stdout)
    if not match:
        raise RuntimeError(f"Could not parse elapsed time from output:\n{proc.stdout}")
    return float(match.group(1))


def run_benchmarks(body_counts: List[int], steps: int, dt: float, workers: List[int]) -> List[Dict]:
    results = []
    for n in body_counts:
        t_seq = run_wsl_cmd(f"./nbody_seq {n} {steps} {dt}")
        results.append({
            "mode": "Sequential",
            "n": n,
            "workers": 1,
            "time_sec": t_seq,
            "speedup": 1.0,
            "efficiency": 1.0,
        })
        print(f"N={n:4d} | Sequential      | workers=1 | time={t_seq:.6f}s | speedup=1.00x | eff=100.0%")

        for w in workers:
            t_omp = run_wsl_cmd(f"./nbody_omp {n} {steps} {dt} {w}")
            sp_omp = t_seq / t_omp if t_omp > 0 else 0.0
            eff_omp = sp_omp / w
            results.append({
                "mode": "OpenMP",
                "n": n,
                "workers": w,
                "time_sec": t_omp,
                "speedup": sp_omp,
                "efficiency": eff_omp,
            })
            print(f"N={n:4d} | OpenMP          | workers={w} | time={t_omp:.6f}s | speedup={sp_omp:.2f}x | eff={eff_omp*100:.1f}%")

        for w in workers:
            t_mpi = run_wsl_cmd(f"mpirun --oversubscribe -np {w} ./nbody_mpi {n} {steps} {dt}")
            sp_mpi = t_seq / t_mpi if t_mpi > 0 else 0.0
            eff_mpi = sp_mpi / w
            results.append({
                "mode": "MPI",
                "n": n,
                "workers": w,
                "time_sec": t_mpi,
                "speedup": sp_mpi,
                "efficiency": eff_mpi,
            })
            print(f"N={n:4d} | MPI             | workers={w} | time={t_mpi:.6f}s | speedup={sp_mpi:.2f}x | eff={eff_mpi*100:.1f}%")

    return results


def save_csv(results: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "n", "workers", "time_sec", "speedup", "efficiency"])
        writer.writeheader()
        writer.writerows(results)


def plot_graphs(results: List[Dict], body_counts: List[int], workers: List[int], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    max_w = max(workers)
    max_n = max(body_counts)

    # 1. Execution Time vs N
    plt.figure(figsize=(8, 5))
    for mode, w_target in [("Sequential", 1), ("OpenMP", max_w), ("MPI", max_w)]:
        ys = [
            next(r["time_sec"] for r in results if r["mode"] == mode and r["n"] == n and r["workers"] == w_target)
            for n in body_counts
        ]
        label = mode if mode == "Sequential" else f"{mode} ({w_target} workers)"
        plt.plot(body_counts, ys, marker="o", linewidth=2, label=label)

    plt.xlabel("Number of Bodies (N)")
    plt.ylabel("Execution Time (seconds)")
    plt.title("N-Body Execution Time: Sequential vs OpenMP vs MPI")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "execution_time.png"), dpi=150)
    plt.close()

    # 2. Speedup and Efficiency vs Workers (at largest N)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for mode in ["OpenMP", "MPI"]:
        sp = [
            next(r["speedup"] for r in results if r["mode"] == mode and r["n"] == max_n and r["workers"] == w)
            for w in workers
        ]
        eff = [
            next(r["efficiency"] for r in results if r["mode"] == mode and r["n"] == max_n and r["workers"] == w) * 100.0
            for w in workers
        ]
        ax1.plot(workers, sp, marker="o", linewidth=2, label=mode)
        ax2.plot(workers, eff, marker="s", linewidth=2, label=mode)

    ax1.plot(workers, workers, linestyle="--", color="gray", label="Ideal")
    ax1.set_xlabel("Threads / Processes")
    ax1.set_ylabel("Speedup (T_seq / T_parallel)")
    ax1.set_title(f"Speedup (N={max_n})")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_xlabel("Threads / Processes")
    ax2.set_ylabel("Parallel Efficiency (%)")
    ax2.set_title(f"Efficiency (N={max_n})")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "speedup_efficiency.png"), dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Sequential, OpenMP, and MPI N-Body implementations.")
    parser.add_argument("--bodies", type=int, nargs="+", default=[200, 500, 1000], help="Body counts to test")
    parser.add_argument("--steps", type=int, default=50, help="Simulation steps per run")
    parser.add_argument("--dt", type=float, default=1.0, help="Time step")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4], help="Thread/process counts")
    parser.add_argument("--out-dir", type=str, default="output", help="Output directory for CSV and graphs")
    args = parser.parse_args()

    results = run_benchmarks(args.bodies, args.steps, args.dt, args.workers)
    csv_path = os.path.join(args.out_dir, "benchmark_results.csv")
    save_csv(results, csv_path)
    plot_graphs(results, args.bodies, args.workers, args.out_dir)
    print(f"\nSaved benchmark results to {csv_path} and graphs to {args.out_dir}/")


if __name__ == "__main__":
    main()
