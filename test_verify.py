"""End-to-end verification script for Sequential, OpenMP, and MPI N-Body binaries."""

import os
import re
import subprocess
import sys

FINAL_RE = re.compile(
    r"Final\s+Body 0:\s+pos=\(([^)]+)\)\s+vel=\(([^)]+)\)"
)


def wsl_exec(cmd: str) -> str:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    drive = repo_dir[0].lower()
    rel_path = repo_dir[2:].replace("\\", "/")
    wsl_dir = f"/mnt/{drive}{rel_path}"

    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash", "-c", f"cd '{wsl_dir}' && {cmd}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def extract_final(output: str, label: str):
    m = FINAL_RE.search(output)
    if not m:
        raise AssertionError(f"[{label}] Could not find Final Body 0 in output:\n{output}")
    pos = tuple(float(x.strip()) for x in m.group(1).split(","))
    vel = tuple(float(x.strip()) for x in m.group(2).split(","))
    return pos, vel


def main() -> int:
    print("Building all targets with make...")
    wsl_exec("make clean && make all")

    runs = [
        ("Sequential", "./nbody_seq 20 100 1.0"),
        ("OpenMP (4 threads)", "./nbody_omp 20 100 1.0 4"),
        ("MPI (4 ranks)", "mpirun --oversubscribe -np 4 ./nbody_mpi 20 100 1.0"),
    ]

    ref_pos = ref_vel = None
    for label, cmd in runs:
        out = wsl_exec(cmd)
        pos, vel = extract_final(out, label)
        print(f"{label:20s} -> pos={pos}, vel={vel}")
        if ref_pos is None:
            ref_pos, ref_vel = pos, vel
        else:
            for a, b in zip(ref_pos + ref_vel, pos + vel):
                if abs(a - b) > 1e-3:
                    raise AssertionError(f"Mismatch in {label}: expected {ref_pos}, {ref_vel}, got {pos}, {vel}")

    print("All implementations match and verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
