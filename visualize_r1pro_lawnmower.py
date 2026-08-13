#!/usr/bin/env python3
"""Visualize r1pro_lawnmower.npz trajectory."""

import numpy as np
import matplotlib.pyplot as plt


def load_trajectory(path: str):
    data = np.load(path, allow_pickle=True)
    positions = data["positions"]
    velocities = data["velocities"]
    dt = float(data["dt"])
    joint_names = list(data["joint_names"])
    peak_velocity = float(data["peak_velocity"])
    t = np.arange(positions.shape[0]) * dt
    return t, positions, velocities, joint_names, dt, peak_velocity


def plot_trajectory(t, positions, velocities, joint_names, dt, peak_velocity, save_path=None):
    n_joints = positions.shape[1]

    fig, axes = plt.subplots(n_joints, 2, figsize=(14, 2.2 * n_joints), sharex=True)
    fig.suptitle(
        f"R1Pro Lawnmower Trajectory\n"
        f"duration={t[-1]:.2f}s | dt={dt}s | samples={len(t)} | peak_velocity={peak_velocity:.4f} rad/s",
        fontsize=12,
    )

    for i, name in enumerate(joint_names):
        ax_pos = axes[i, 0]
        ax_vel = axes[i, 1]

        ax_pos.plot(t, positions[:, i], label=name, color="C0")
        ax_pos.set_ylabel("position (rad)")
        ax_pos.set_title(name)
        ax_pos.grid(True, linestyle="--", alpha=0.5)
        ax_pos.legend(loc="upper right")

        ax_vel.plot(t, velocities[:, i], color="C1")
        ax_vel.set_ylabel("velocity (rad/s)")
        ax_vel.set_xlabel("time (s)")
        ax_vel.grid(True, linestyle="--", alpha=0.5)

    axes[-1, 0].set_xlabel("time (s)")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


def plot_summary(t, positions, velocities, joint_names, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("R1Pro Lawnmower Trajectory Summary", fontsize=12)

    # All joint positions overlaid
    ax = axes[0, 0]
    for i, name in enumerate(joint_names):
        ax.plot(t, positions[:, i], label=name, alpha=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position (rad)")
    ax.set_title("Joint Positions")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.5)

    # All joint velocities overlaid
    ax = axes[0, 1]
    for i, name in enumerate(joint_names):
        ax.plot(t, velocities[:, i], label=name, alpha=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("velocity (rad/s)")
    ax.set_title("Joint Velocities")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Joint position distribution (boxplot)
    ax = axes[1, 0]
    ax.boxplot([positions[:, i] for i in range(len(joint_names))], tick_labels=joint_names)
    ax.set_ylabel("position (rad)")
    ax.set_title("Position Distribution")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Velocity norm over time
    ax = axes[1, 1]
    vel_norm = np.linalg.norm(velocities, axis=1)
    ax.plot(t, vel_norm, color="C2")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("velocity norm (rad/s)")
    ax.set_title("Joint Velocity Norm")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Visualize r1pro_lawnmower.npz")
    parser.add_argument(
        "--npz",
        default="robot_toolbox_examples/python/r1pro_lawnmower.npz",
        help="Path to the npz file",
    )
    parser.add_argument(
        "--output-prefix",
        default="r1pro_lawnmower",
        help="Prefix for saved PNG files",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not call plt.show(); useful in headless environments",
    )
    args = parser.parse_args()

    t, positions, velocities, joint_names, dt, peak_velocity = load_trajectory(args.npz)

    print(f"Loaded: {args.npz}")
    print(f"  samples: {len(t)}")
    print(f"  duration: {t[-1]:.3f} s")
    print(f"  dt: {dt} s")
    print(f"  joints: {joint_names}")
    print(f"  peak_velocity: {peak_velocity:.6f} rad/s")

    detailed_path = f"{args.output_prefix}_detailed.png"
    summary_path = f"{args.output_prefix}_summary.png"

    plot_trajectory(t, positions, velocities, joint_names, dt, peak_velocity, save_path=detailed_path)
    plot_summary(t, positions, velocities, joint_names, save_path=summary_path)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
