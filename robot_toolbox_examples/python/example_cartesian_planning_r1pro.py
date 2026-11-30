#!/usr/bin/env python3
"""
Plan a lawnmower Cartesian path for the R1 Pro left arm, solve it in joint
space with DLS IK, export the joint positions q to a .npz file, and visualize
the result in Viser.

The .npz contains only the joint names and the joint positions q (one row per
waypoint). The full IK-solved path (approach + pattern + return) is played back
in Viser at a fixed 2 s per waypoint.

Usage:
    PYTHONPATH="" pixi run python example_cartesian_planning_r1pro.py
"""

import sys
import time

import tyro
import xacro

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import ASSETS_DIR, get_home_configuration, get_model_data
from robot_toolbox.core import CartesianConfiguration, JointConfiguration, JointTrajectory, Scene, interpolatePose
from robot_toolbox.dls_ik import DlsIk, DlsIkOptions
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.visualization import plotJointTrajectory, visualizeJointTrajectory, visualizePositionTrace

MODEL = "r1_pro_left"

_PATH_PLANE_DIRS = {
    "x-y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "x-z": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "y-z": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "+y+z": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-y+z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-y-z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
}


def _target_rotation() -> np.ndarray:
    """Return the target tool rotation RPY = [0, -1.57, 0]."""
    return pin.rpy.rpyToMatrix(0.0, -np.pi / 2, 0.0)


def _build_lawnmower_path(
    scene: Scene,
    frame: str,
    tip_frame: str,
    q_home_full: np.ndarray,
    path_size: float,
    path_num_passes: int,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    target_rot: np.ndarray,
) -> list[np.ndarray]:
    """Build the lawnmower waypoints as 4x4 transforms of the tool frame.

    Positions are expressed relative to ``frame`` (e.g. torso_link4). Even passes
    sweep u from ``path_size`` down to 0 and odd passes from 0 up to
    ``path_size``, so the first pass finishes at u = 0.
    """
    start = scene.forwardKinematics(q_home_full, tip_frame, frame)

    vertices = []
    for i in range(path_num_passes):
        v = path_size * i / (path_num_passes - 1) if path_num_passes > 1 else 0.0
        u_values = (path_size, 0.0) if i % 2 == 0 else (0.0, path_size)
        for u in u_values:
            vertices.append(u * u_dir + v * v_dir)

    waypoints = []
    for offset in vertices:
        wp = np.eye(4)
        wp[:3, :3] = target_rot
        wp[:3, 3] = start[:3, 3] + offset
        waypoints.append(wp)
    return waypoints


def _densify_path(waypoints: list[np.ndarray], spacing: float) -> list[np.ndarray]:
    """Densify the sparse corner waypoints so the tool stays on the line."""
    poses = [waypoints[0]]
    for i in range(len(waypoints) - 1):
        a, b = waypoints[i], waypoints[i + 1]
        length = float(np.linalg.norm(b[:3, 3] - a[:3, 3]))
        steps = max(1, int(np.ceil(length / spacing)))
        for k in range(1, steps + 1):
            poses.append(interpolatePose(a, b, k / steps))
    return poses


def _joint_space_move(
    q_start: np.ndarray,
    q_end: np.ndarray,
    n_steps: int,
) -> list[np.ndarray]:
    """Return a joint-space straight-line move (``q_start`` -> ``q_end``).

    Args:
        q_start: Starting group joint positions.
        q_end: Ending group joint positions.
        n_steps: Number of interpolation intervals.

    Returns:
        ``n_steps + 1`` group joint positions along the straight line.
    """
    return [
        ((1.0 - i / n_steps) * q_start + (i / n_steps) * q_end).copy()
        for i in range(n_steps + 1)
    ]


def _find_corner_indices(poses: list[np.ndarray], dot_threshold: float = 0.98) -> list[int]:
    """Find the waypoint indices where the tool direction changes sharply."""
    positions = np.vstack([pose[:3, 3] for pose in poses])
    dirs = np.diff(positions, axis=0)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dots = np.sum(dirs[:-1] * dirs[1:], axis=1)
    return [int(idx) + 1 for idx in np.where(dots < dot_threshold)[0]]


def main(
    out: str = "r1pro_cartesian_ik.npz",
    path_plane: str = "+y+z",
    path_size: float = 0.20,
    path_num_passes: int = 5,
    path_spacing: float = 0.005,
    path_frame: str = "torso_link4",
    n_move_steps: int = 50,
    host: str = "localhost",
    port: str = "8000",
):
    """Plan a Cartesian path, solve it in joint space with IK, and export q."""
    if path_plane not in _PATH_PLANE_DIRS:
        print(f"Invalid --path-plane: {path_plane}. Choose from {list(_PATH_PLANE_DIRS.keys())}")
        sys.exit(1)
    u_dir, v_dir = _PATH_PLANE_DIRS[path_plane]

    md = get_model_data()[MODEL]
    group = md.default_joint_group
    tip_frame = md.ee_names[0]

    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    pkg = [
        get_package_share_dir(),
        urdf_dir,
        str(ASSETS_DIR),
        str(ASSETS_DIR / "r1pro_robot_description"),
    ]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    scene = Scene(
        "r1pro_cartesian_ik",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    info = scene.getJointGroupInfo(group)
    joint_names = list(info.joint_names)
    q_home_full = get_home_configuration(scene, md)
    scene.setJointPositions(q_home_full)
    q_home_arm = np.array([q_home_full[i] for i in info.q_indices])

    # Zero configuration: home pose with all arm joints at 0.
    q_zero_arm = np.zeros(len(q_home_arm))

    # --- 1) Cartesian path ---
    print(
        f"\n=== 1) Cartesian lawnmower path "
        f"({path_plane} plane, {path_size} m, {path_num_passes} passes, "
        f"frame {path_frame}) ==="
    )
    waypoints = _build_lawnmower_path(
        scene,
        path_frame,
        tip_frame,
        q_home_full,
        path_size,
        path_num_passes,
        u_dir,
        v_dir,
        _target_rotation(),
    )
    poses = _densify_path(waypoints, path_spacing)
    print(f"  {len(waypoints)} corners -> {len(poses)} dense poses ({path_spacing} m spacing)")

    # --- 2) IK solve, seeding each waypoint with the previous solution ---
    print("\n=== 2) IK solve the path ===")
    ik_options = DlsIkOptions(
        group_name=group,
        max_iters=200,
        max_linear_error_norm=0.001,
        max_angular_error_norm=0.001,
        check_collisions=True,
    )
    ik = DlsIk(scene, ik_options)

    start = JointConfiguration()
    start.positions = q_home_arm
    solution = JointConfiguration()
    qs = []
    for idx, pose in enumerate(poses):
        goal = CartesianConfiguration()
        goal.base_frame = path_frame
        goal.tip_frame = tip_frame
        goal.tform = pose
        if not ik.solveIk(goal, start, solution):
            print(f"  IK failed at waypoint {idx}/{len(poses) - 1}")
            sys.exit(1)
        q_arm = np.array(solution.positions)
        qs.append(q_arm)
        start.positions = q_arm
        scene.setJointPositions(scene.toFullJointPositions(group, q_arm))
    print(f"  Solved {len(qs)} joint waypoints")

    # --- 3) Joint-space approach (zero -> pattern start) and return (pattern end -> zero) ---
    print("\n=== 3) Approach (zero -> start) and return (end -> zero) ===")
    pattern_count = len(qs)
    approach = _joint_space_move(q_zero_arm, qs[0], n_move_steps)
    return_seg = _joint_space_move(qs[-1], q_zero_arm, n_move_steps)
    qs = approach[:-1] + qs + return_seg[1:]
    print(f"  approach {n_move_steps} + pattern {pattern_count} + return {n_move_steps} = {len(qs)} q total")

    # --- 4) Key points (zero, pattern start/end, corners) ---
    world_T_frame = scene.forwardKinematics(q_home_full, path_frame)
    corner_rel = _find_corner_indices(poses)
    key_points = [(0, "zero"), (n_move_steps, "pattern_start")]
    key_points += [
        (n_move_steps + c, f"corner_{k + 1}") for k, c in enumerate(corner_rel)
    ]
    key_points += [(len(qs) - 1 - n_move_steps, "pattern_end"), (len(qs) - 1, "zero_end")]

    key_positions_world = []
    print("\n=== 4) Key points and their q ===")
    print(f"{'idx':>4} {'label':<13} {'tool_pos(torso)':>28}  q[7 joints]")
    for idx, label in key_points:
        q_k = np.asarray(qs[idx])
        p = scene.forwardKinematics(
            scene.toFullJointPositions(group, q_k), tip_frame, path_frame
        )[:3, 3]
        world_pos = (world_T_frame @ np.append(p, 1.0))[:3]
        key_positions_world.append((idx, label, world_pos))
        print(f"{idx:>4} {label:<13} {str(np.round(p, 3)):>28}  {np.round(q_k, 3)}")

    # --- 5) Export ---
    print("\n=== 5) Export ===")
    q_arr = np.vstack([np.asarray(q) for q in qs])
    np.savez(out, joint_names=np.array(joint_names), positions=q_arr)
    print(f"  {q_arr.shape[0]} q x {q_arr.shape[1]} joints -> {out}")

    # --- 6) Visualize in Viser ---
    print("\n=== 6) Visualize in Viser ===")
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg
    )
    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_home_full)

    traj = JointTrajectory()
    traj.joint_names = joint_names
    traj.times = list(range(len(qs)))
    traj.positions = [np.asarray(q) for q in qs]
    traj.velocities = []
    traj.accelerations = []

    reference_positions = np.array(
        [(world_T_frame @ waypoint)[:3, 3] for waypoint in poses]
    )
    visualizePositionTrace(
        viz,
        reference_positions,
        trace_name=f"/reference_path/{tip_frame}",
        waypoint_root=f"/reference_waypoints/{tip_frame}",
        trace_color=(40, 180, 40),
        waypoint_color=(40, 180, 40),
        line_width=4.0,
        waypoint_radius=0.0025,
    )
    visualizeJointTrajectory(
        viz,
        scene,
        traj,
        [tip_frame],
        color=(220, 40, 40),
        name="/actual_path",
    )

    # Key point markers (zero blue, pattern start/end green/purple, corners orange).
    key_colors = {
        "zero": (60, 60, 255),
        "pattern_start": (0, 220, 0),
        "corner": (255, 140, 0),
        "pattern_end": (220, 0, 220),
        "zero_end": (60, 60, 255),
    }
    for idx, label, world_pos in key_positions_world:
        color = key_colors["corner"] if label.startswith("corner") else key_colors[label]
        viz.viewer.scene.add_icosphere(
            f"/keypoints/{label}_{idx}",
            radius=0.02,
            color=color,
            position=world_pos,
        )

    fig = plotJointTrajectory(
        traj,
        scene,
        group_name=group,
        title="R1 Pro Left Arm - Cartesian Path IK Solution",
        positions=True,
    )
    plt.ion()
    plt.show(block=False)
    plt.pause(0.2)

    playback_dt = 2.0
    print(f"Playing back all {len(qs)} q's at {playback_dt} s each. Press Ctrl+C to exit.")
    try:
        while True:
            for q in qs:
                t_start = time.perf_counter()
                viz.display(scene.toFullJointPositions(group, q))
                fig.canvas.flush_events()
                time.sleep(max(0.0, playback_dt - (time.perf_counter() - t_start)))
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
