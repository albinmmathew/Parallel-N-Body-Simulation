"""Interactive 3D N-Body gravitational simulation visualizer using Matplotlib."""

import argparse
import csv
import math
import os
import random
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

G_CONST = 6.67430e-11
SOFTENING = 1e-5


class Body:
    def __init__(self, mass: float, x: float, y: float, z: float, vx: float, vy: float, vz: float):
        self.mass = mass
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz


def init_bodies(n: int, seed: int = 42) -> List[Body]:
    rng = random.Random(seed)
    bodies = []
    for _ in range(n):
        bodies.append(
            Body(
                mass=rng.uniform(1.0e20, 1.0e24),
                x=rng.uniform(-1.0e6, 1.0e6),
                y=rng.uniform(-1.0e6, 1.0e6),
                z=rng.uniform(-1.0e6, 1.0e6),
                vx=rng.uniform(-100.0, 100.0),
                vy=rng.uniform(-100.0, 100.0),
                vz=rng.uniform(-100.0, 100.0),
            )
        )
    return bodies


def step_simulation(bodies: List[Body], dt: float) -> None:
    n = len(bodies)
    ax = [0.0] * n
    ay = [0.0] * n
    az = [0.0] * n

    for i in range(n):
        fx = fy = fz = 0.0
        bi = bodies[i]
        for j in range(n):
            if i == j:
                continue
            bj = bodies[j]
            dx = bj.x - bi.x
            dy = bj.y - bi.y
            dz = bj.z - bi.z
            dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING * SOFTENING
            inv_dist = 1.0 / math.sqrt(dist_sq)
            inv_dist3 = inv_dist * inv_dist * inv_dist
            accel_mag = G_CONST * bj.mass * inv_dist3
            fx += accel_mag * dx
            fy += accel_mag * dy
            fz += accel_mag * dz
        ax[i], ay[i], az[i] = fx, fy, fz

    for i in range(n):
        b = bodies[i]
        b.vx += ax[i] * dt
        b.vy += ay[i] * dt
        b.vz += az[i] * dt
        b.x += b.vx * dt
        b.y += b.vy * dt
        b.z += b.vz * dt


def run_trajectory(n: int, steps: int, dt: float, seed: int = 42) -> Tuple[List[Body], List[List[Tuple[float, float, float]]]]:
    bodies = init_bodies(n, seed)
    history = [[(b.x, b.y, b.z) for b in bodies]]
    for _ in range(steps):
        step_simulation(bodies, dt)
        history.append([(b.x, b.y, b.z) for b in bodies])
    return bodies, history


def load_csv_trajectory(csv_path: str) -> Tuple[List[float], List[List[Tuple[float, float, float]]]]:
    frames = {}
    masses = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = int(row["step"])
            idx = int(row["body_id"])
            masses[idx] = float(row.get("mass", 1e22))
            frames.setdefault(step, {})[idx] = (float(row["x"]), float(row["y"]), float(row["z"]))

    ordered_steps = sorted(frames.keys())
    num_bodies = len(frames[ordered_steps[0]])
    history = [[frames[s][i] for i in range(num_bodies)] for s in ordered_steps]
    mass_list = [masses[i] for i in range(num_bodies)]
    return mass_list, history


def visualize(n: int, steps: int, dt: float, seed: int, csv_path: str | None, save_path: str | None, no_show: bool) -> None:
    if csv_path:
        masses, history = load_csv_trajectory(csv_path)
        n = len(masses)
        steps = len(history) - 1
    else:
        bodies, history = run_trajectory(n, steps, dt, seed)
        masses = [b.mass for b in bodies]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    plt.subplots_adjust(bottom=0.22)

    sizes = [max(20.0, (m / 1.0e24) * 140.0) for m in masses]
    colors = plt.cm.tab20([i % 20 for i in range(n)])

    xs = [p[0] for p in history[-1]]
    ys = [p[1] for p in history[-1]]
    zs = [p[2] for p in history[-1]]

    scatter = ax.scatter(xs, ys, zs, s=sizes, c=colors, depthshade=True)
    trails = [ax.plot([], [], [], color=colors[i], alpha=0.55, linewidth=1.0)[0] for i in range(n)]

    all_coords = [c for frame in history for pt in frame for c in pt]
    bound = max(abs(min(all_coords)), abs(max(all_coords)), 1.0) * 1.1
    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_zlim(-bound, bound)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    title = ax.set_title(f"N-Body Gravitational Simulation (N={n}, step={steps}/{steps})")

    def draw_frame(frame_idx: int) -> None:
        pts = history[frame_idx]
        fx = [p[0] for p in pts]
        fy = [p[1] for p in pts]
        fz = [p[2] for p in pts]
        scatter._offsets3d = (fx, fy, fz)
        for i in range(n):
            tx = [history[k][i][0] for k in range(frame_idx + 1)]
            ty = [history[k][i][1] for k in range(frame_idx + 1)]
            tz = [history[k][i][2] for k in range(frame_idx + 1)]
            trails[i].set_data(tx, ty)
            trails[i].set_3d_properties(tz)
        title.set_text(f"N-Body Gravitational Simulation (N={n}, step={frame_idx}/{steps})")

    draw_frame(len(history) - 1)

    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {save_path}")

    if not no_show:
        state = {"playing": True, "frame": 0}

        ax_btn = plt.axes([0.15, 0.06, 0.14, 0.06])
        btn_play = Button(ax_btn, "Pause")

        ax_rst = plt.axes([0.31, 0.06, 0.14, 0.06])
        btn_reset = Button(ax_rst, "Reset")

        ax_slider = plt.axes([0.52, 0.07, 0.36, 0.04])
        slider = Slider(ax_slider, "Step", 0, len(history) - 1, valinit=0, valstep=1)

        def update_anim(_):
            if state["playing"]:
                state["frame"] = (state["frame"] + 1) % len(history)
                draw_frame(state["frame"])
                slider.set_val(state["frame"])

        def on_play(_):
            state["playing"] = not state["playing"]
            btn_play.label.set_text("Pause" if state["playing"] else "Play")

        def on_reset(_):
            state["frame"] = 0
            draw_frame(0)
            slider.set_val(0)

        def on_slider(val):
            idx = int(val)
            if idx != state["frame"]:
                state["frame"] = idx
                draw_frame(idx)

        btn_play.on_clicked(on_play)
        btn_reset.on_clicked(on_reset)
        slider.on_changed(on_slider)

        _anim = FuncAnimation(fig, update_anim, interval=50, cache_frame_data=False)
        plt.show()

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize N-Body gravitational simulation.")
    parser.add_argument("--bodies", type=int, default=15, help="Number of bodies")
    parser.add_argument("--steps", type=int, default=150, help="Number of simulation steps")
    parser.add_argument("--dt", type=float, default=10.0, help="Time step")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--csv", type=str, default=None, help="Optional trajectory CSV file")
    parser.add_argument("--save", type=str, default=None, help="Save final frame to image path")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive window")
    args = parser.parse_args()

    visualize(args.bodies, args.steps, args.dt, args.seed, args.csv, args.save, args.no_show)


if __name__ == "__main__":
    main()
