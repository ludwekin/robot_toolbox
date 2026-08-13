#!/usr/bin/env python3
"""
Plans a lawnmower Cartesian path for the R1 Pro left arm with a fixed
gripper orientation (RPY = [0, -1.57, 0]) and exports the trajectory to .npz.

The trajectory includes: joint-space approach (zero → pattern start) → lawnmower pattern.
The orientation is continuous throughout (no jumps).

The lawnmower pattern is planned with the Cartesian planner in TimeOptimal mode
(which already produces time-parameterized joints).  The approach is time-parameterized
by scaling each step to respect joint velocity limits.  The two trajectories are
merged into a single .npz file containing absolute times, positions, velocities and
accelerations for execution on the real robot or replay in Viser.

Usage:
    PYTHONPATH="" pixi run python example_cartesian_planning_r1pro.py
    PYTHONPATH="" pixi run python example_cartesian_planning_r1pro.py --path-size 0.25 --path-plane y-z
"""

import sys
import time
import tyro
import xacro

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import get_home_configuration, get_model_data, ASSETS_DIR
from robot_toolbox.core import Scene, JointConfiguration, CartesianPath, JointTrajectory
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner,
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePositionTrace,
)

COMMAND_TOPIC = "/motion_target/target_joint_trajectory_arm_left"

_PATH_PLANE_DIRS = {
    "x-y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "x-z": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "y-z": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-y+z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "-y-z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
}

Q_ZERO = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _target_rotation() -> np.ndarray:
    """Return the target rotation matrix for RPY = [0, -1.57, 0]."""
    return pin.rpy.rpyToMatrix(0.0, -np.pi / 2, 0.0)


def make_lawnmower_path(
    scene: Scene,
    base_link: str,
    tip_frames: list[str],
    q_full: np.ndarray,
    path_size: float,
    path_num_passes: int,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    target_rot: np.ndarray,
) -> CartesianPath:
    vertices = []
    for i in range(path_num_passes):
        v = path_size * i / (path_num_passes - 1) if path_num_passes > 1 else 0.0
        u_values = (0.0, path_size) if i % 2 == 0 else (path_size, 0.0)
        for u in u_values:
            vertices.append(u * u_dir + v * v_dir)
    positions = vertices

    tforms = []
    for tip_frame in tip_frames:
        start = scene.forwardKinematics(q_full, tip_frame, base_link)
        waypoints = []
        for offset in positions:
            wp = np.eye(4)
            wp[:3, :3] = target_rot
            wp[:3, 3] = start[:3, 3] + offset
            waypoints.append(wp)
        tforms.append(waypoints)

    base_frames = [base_link] * len(tip_frames)
    return CartesianPath(base_frames, tip_frames, tforms)


def _as_numpy_list(positions: list) -> list[np.ndarray]:
    """Convert a list of Eigen/numpy position vectors to plain numpy arrays."""
    return [np.asarray(p).copy() for p in positions]


def _validate_trajectory_limits(
    scene: Scene,
    group: str,
    traj: JointTrajectory,
) -> tuple[bool, list[int]]:
    """Validate all trajectory waypoints against joint position, velocity, and acceleration limits.

    Args:
        scene: The robot scene.
        group: Joint group name.
        traj: The time-parameterized trajectory to validate.

    Returns:
        (all_valid, violating_indices): True if all waypoints are within limits,
        plus a list of indices that violate joint limits.
    """
    all_valid = True
    violating_indices = []

    info = scene.getJointGroupInfo(group)
    joint_names = info.joint_names

    max_vel = np.hstack(
        [scene.getJointInfo(name).limits.max_velocity for name in joint_names]
    )
    max_acc = np.hstack(
        [scene.getJointInfo(name).limits.max_acceleration for name in joint_names]
    )

    for i in range(len(traj.positions)):
        pos = np.asarray(traj.positions[i])
        q_full = scene.toFullJointPositions(group, pos)
        if not scene.isValidConfiguration(q_full):
            all_valid = False
            violating_indices.append(i)
            continue

        if i < len(traj.velocities):
            vel = np.asarray(traj.velocities[i])
            if np.any(np.abs(vel) > max_vel * 1.001):
                all_valid = False
                if i not in violating_indices:
                    violating_indices.append(i)

        if i < len(traj.accelerations):
            acc = np.asarray(traj.accelerations[i])
            if np.any(np.abs(acc) > max_acc * 1.001):
                all_valid = False
                if i not in violating_indices:
                    violating_indices.append(i)

    return all_valid, violating_indices


def _scale_trajectory_to_limits(
    scene: Scene,
    group: str,
    traj: JointTrajectory,
) -> JointTrajectory:
    """Scale a time-parameterized trajectory so that all joint limits are respected.

    If the trajectory violates velocity or acceleration limits, the time axis is
    stretched so that velocities scale down by 1/k and accelerations by 1/k².
    Positions are kept unchanged.

    Returns a new JointTrajectory with scaled timing (or the original if already valid).
    """
    info = scene.getJointGroupInfo(group)
    joint_names = info.joint_names
    n_joints = len(joint_names)

    max_vel = np.hstack(
        [scene.getJointInfo(name).limits.max_velocity for name in joint_names]
    )
    max_acc = np.hstack(
        [scene.getJointInfo(name).limits.max_acceleration for name in joint_names]
    )

    vel_arr = np.vstack([np.asarray(v) for v in traj.velocities])
    acc_arr = np.vstack([np.asarray(a) for a in traj.accelerations])

    max_vel_ratio = np.max(np.abs(vel_arr) / max_vel)
    max_acc_ratio = np.max(np.abs(acc_arr) / max_acc)

    k_vel = max_vel_ratio if max_vel_ratio > 1.0 else 1.0
    k_acc = np.sqrt(max_acc_ratio) if max_acc_ratio > 1.0 else 1.0
    k = max(k_vel, k_acc)

    if k <= 1.0:
        return traj

    print(f"  Scaling trajectory by {k:.3f}× to respect joint limits")
    print(f"    max velocity ratio: {max_vel_ratio:.3f}, max acceleration ratio: {max_acc_ratio:.3f}")

    new_times = np.array(traj.times) * k
    new_velocities = [np.asarray(v) / k for v in traj.velocities]
    new_accelerations = [np.asarray(a) / (k * k) for a in traj.accelerations]

    scaled = JointTrajectory()
    scaled.joint_names = traj.joint_names
    scaled.times = new_times.tolist()
    scaled.positions = traj.positions
    scaled.velocities = new_velocities
    scaled.accelerations = new_accelerations
    return scaled


def _trajectory_to_arrays(traj: JointTrajectory):
    """Convert a JointTrajectory to numpy arrays suitable for saving in an .npz file."""
    positions = np.vstack([np.asarray(p) for p in traj.positions])
    velocities = (
        np.vstack([np.asarray(v) for v in traj.velocities])
        if traj.velocities
        else np.zeros_like(positions)
    )
    accelerations = (
        np.vstack([np.asarray(a) for a in traj.accelerations])
        if traj.accelerations
        else np.zeros_like(positions)
    )
    times = np.array(traj.times)
    return times, positions, velocities, accelerations


def _load_trajectory_from_npz(path: str) -> JointTrajectory:
    """Reload a trajectory from an .npz file so Viser uses the same source as the robot."""
    data = np.load(path)
    traj = JointTrajectory()
    traj.joint_names = list(data["joint_names"])
    traj.times = data["times"].tolist()
    traj.positions = [data["positions"][i] for i in range(len(data["positions"]))]
    traj.velocities = [data["velocities"][i] for i in range(len(data["velocities"]))]
    traj.accelerations = [data["accelerations"][i] for i in range(len(data["accelerations"]))]
    return traj


def _setup_viser_visualization(
    viz_traj: JointTrajectory,
    scene: Scene,
    group: str,
    urdf_xml: str,
    pkg: list,
    q_zero_full: np.ndarray,
    base_link: str,
    tip_frames: list[str],
    pattern_path: CartesianPath,
    host: str,
    port: str,
):
    """Set up Viser visualization: robot model, reference path, and actual trajectory.

    Args:
        viz_traj: The trajectory to visualize.
        scene: The robot scene.
        group: Joint group name.
        urdf_xml: URDF XML string.
        pkg: Package search paths for URDF resources.
        q_zero_full: Full joint configuration for the zero pose.
        base_link: Base link name.
        tip_frames: End-effector frame names.
        pattern_path: The Cartesian path for the reference trace.
        host: Viser host.
        port: Viser port.

    Returns:
        tuple of (viz, model_pin, collision_model, visual_model) for playback control.
    """
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg
    )
    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_zero_full)

    world_T_base = scene.forwardKinematics(q_zero_full, base_link)
    for i, tip_frame in enumerate(tip_frames):
        reference_positions = np.array(
            [(world_T_base @ waypoint)[:3, 3] for waypoint in pattern_path.tforms[i]]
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
        viz_traj,
        tip_frames,
        color=(220, 40, 40),
        name="/actual_path",
    )

    return viz, model_pin, collision_model, visual_model


def _playback_trajectory(
    viz,
    scene: Scene,
    group: str,
    viz_traj: JointTrajectory,
    dt: float,
):
    """Play back a joint trajectory in Viser at the recorded timing.

    Args:
        viz: Viser visualizer instance.
        scene: The robot scene.
        group: Joint group name.
        viz_traj: The trajectory to play back.
        dt: Control period in seconds.
    """
    print("\nPlaying back full trajectory from .npz (approach → pattern). Ctrl+C to exit.")
    try:
        while True:
            for i in range(len(viz_traj.positions)):
                t_start = time.perf_counter()
                q_play = scene.toFullJointPositions(group, viz_traj.positions[i])
                viz.display(q_play)
                if i + 1 < len(viz_traj.times):
                    sleep_dt = viz_traj.times[i + 1] - viz_traj.times[i]
                else:
                    sleep_dt = dt
                elapsed = time.perf_counter() - t_start
                time.sleep(max(0.0, sleep_dt - elapsed))
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


def main(
    out: str = "r1pro_lawnmower.npz",
    max_linear_speed: float = 0.05,
    max_angular_speed: float = 0.3,
    max_linear_acceleration: float = 0.5,
    max_angular_acceleration: float = 2.0,
    max_position_error: float = 0.02,
    max_orientation_error: float = 0.1,
    velocity_scale: float = 1.0,
    acceleration_scale: float = 1.0,
    dt: float = 0.01,
    path_plane: str = "-y+z",
    path_size: float = 0.20,
    path_num_passes: int = 5,
    host: str = "localhost",
    port: str = "8000",
):
    model = "r1_pro_left"
    md = get_model_data()[model]
    group = md.default_joint_group

    if path_plane not in _PATH_PLANE_DIRS:
        print(f"Invalid --path-plane: {path_plane}. Choose from {list(_PATH_PLANE_DIRS.keys())}")
        sys.exit(1)
    u_dir, v_dir = _PATH_PLANE_DIRS[path_plane]

    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    pkg = [get_package_share_dir(), urdf_dir, str(ASSETS_DIR), str(ASSETS_DIR / "r1pro_robot_description")]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        "r1pro_cartesian_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    base_link = md.base_link
    tip_frames = md.ee_names
    tip_frame = tip_frames[0]
    target_rot = _target_rotation()

    info = scene.getJointGroupInfo(group)
    q_pattern_full = get_home_configuration(scene, md)
    q_zero_full = q_pattern_full.copy()
    for idx, val in zip(info.q_indices, Q_ZERO):
        q_zero_full[idx] = val

    scene.setJointPositions(q_pattern_full)
    pattern_start_pos = scene.forwardKinematics(q_pattern_full, tip_frame, base_link)[:3, 3]
    pose_torso = scene.forwardKinematics(q_pattern_full, tip_frame, "torso_link4")
    z_axis = target_rot[:, 2]
    target_rpy = pin.rpy.matrixToRpy(target_rot)

    scene.setJointPositions(q_zero_full)
    zero_pose_se3 = scene.forwardKinematics(q_zero_full, tip_frame, base_link)
    zero_pos = zero_pose_se3[:3, 3]
    zero_rpy = pin.rpy.matrixToRpy(zero_pose_se3[:3, :3])

    print(f"Zero config      (arm): {np.round(Q_ZERO, 3)}")
    print(f"  FK pos  ({base_link}): [{zero_pos[0]:.3f}, {zero_pos[1]:.3f}, {zero_pos[2]:.3f}]")
    print(f"  FK rpy  ({base_link}): [{zero_rpy[0]:.4f}, {zero_rpy[1]:.4f}, {zero_rpy[2]:.4f}]")
    print(f"Pattern config   (arm): {np.round([q_pattern_full[i] for i in info.q_indices], 3)}")
    print(f"  FK pos  ({base_link}): [{pattern_start_pos[0]:.3f}, {pattern_start_pos[1]:.3f}, {pattern_start_pos[2]:.3f}]")
    print(f"  FK rpy  ({base_link}): target = [{target_rpy[0]:.4f}, {target_rpy[1]:.4f}, {target_rpy[2]:.4f}]")
    print(f"  FK pos  (torso_link4): [{pose_torso[0,3]:.3f}, {pose_torso[1,3]:.3f}, {pose_torso[2,3]:.3f}]")
    print(f"  approach (z): [{z_axis[0]:.3f}, {z_axis[1]:.3f}, {z_axis[2]:.3f}]")

    geometric_options = CartesianPlannerOptions(
        group_name=group,
        dt=dt,
        max_linear_speed=max_linear_speed,
        max_angular_speed=max_angular_speed,
        max_linear_acceleration=max_linear_acceleration,
        max_angular_acceleration=max_angular_acceleration,
        max_position_error=max_position_error,
        max_orientation_error=max_orientation_error,
        velocity_scale=velocity_scale,
        acceleration_scale=acceleration_scale,
        speed_mode=CartesianSpeedMode.TimeOptimal,
    )

    # --- 1) Lawnmower pattern (plan first so we know the exact start joint config) ---
    print(f"\n=== Step 1: Lawnmower ({path_plane} plane, {path_size:.2f} m, {path_num_passes} passes) ===")
    pattern_path = make_lawnmower_path(
        scene,
        base_link,
        tip_frames,
        q_pattern_full,
        path_size=path_size,
        path_num_passes=path_num_passes,
        u_dir=u_dir,
        v_dir=v_dir,
        target_rot=target_rot,
    )

    q_start_pattern = JointConfiguration()
    q_start_pattern.positions = q_pattern_full
    pattern_planner = CartesianPathPlanner(scene, geometric_options)
    t0 = time.time()
    try:
        traj_pattern_raw = pattern_planner.plan(pattern_path, q_start_pattern)
    except RuntimeError as e:
        print(f"  Pattern failed: {e}")
        sys.exit(1)
    elapsed = time.time() - t0
    pattern_positions = _as_numpy_list(traj_pattern_raw.positions)
    print(f"  Pattern geometric path: {len(pattern_positions)} waypoints")
    print(f"  Planned in {elapsed*1e3:.0f} ms")

    # --- 2) Joint-space approach: zero pose → pattern-start pose (continuity guaranteed) ---
    print("\n=== Step 2: Joint-space approach (zero → pattern start) ===")
    n_approach_steps = 50
    q_zero_arm = np.array([q_zero_full[i] for i in info.q_indices])
    q_pattern_arm = np.array(pattern_positions[0])
    joint_names = list(info.joint_names)

    max_joint_vel = np.hstack(
        [scene.getJointInfo(name).limits.max_velocity for name in joint_names]
    )

    approach_positions = []
    for i in range(n_approach_steps + 1):
        t = i / n_approach_steps
        q_interp = (1.0 - t) * q_zero_arm + t * q_pattern_arm
        approach_positions.append(q_interp.copy())

    approach_times = [0.0]
    for i in range(1, len(approach_positions)):
        dq = np.abs(approach_positions[i] - approach_positions[i - 1])
        step_time = np.max(dq / max_joint_vel) * velocity_scale
        step_time = max(step_time, dt)
        approach_times.append(approach_times[-1] + step_time)

    approach_velocities = []
    for i in range(len(approach_positions)):
        if i == 0 or i == len(approach_positions) - 1:
            approach_velocities.append(np.zeros_like(approach_positions[i]))
        else:
            dt_step = approach_times[i + 1] - approach_times[i - 1]
            approach_velocities.append(
                (approach_positions[i + 1] - approach_positions[i - 1]) / dt_step
            )

    approach_accelerations = []
    for i in range(len(approach_positions)):
        if i <= 1 or i >= len(approach_positions) - 2:
            approach_accelerations.append(np.zeros_like(approach_positions[i]))
        else:
            dt1 = approach_times[i] - approach_times[i - 1]
            dt2 = approach_times[i + 1] - approach_times[i]
            approach_accelerations.append(
                (approach_velocities[i + 1] - approach_velocities[i - 1]) / (dt1 + dt2)
            )

    print(f"  Approach timed: {len(approach_positions)} steps, {approach_times[-1]:.2f} s")

    # --- 3) Merge approach + pattern trajectories ---
    print("\n=== Step 3: Merge trajectories ===")
    pattern_times = np.array(traj_pattern_raw.times) + approach_times[-1]

    merged_times = np.concatenate([approach_times, pattern_times[1:]])
    merged_positions = approach_positions + pattern_positions[1:]
    merged_velocities = approach_velocities + [
        np.asarray(v) for v in traj_pattern_raw.velocities[1:]
    ]
    merged_accelerations = approach_accelerations + [
        np.asarray(a) for a in traj_pattern_raw.accelerations[1:]
    ]

    traj_merged = JointTrajectory()
    traj_merged.joint_names = joint_names
    traj_merged.times = merged_times.tolist()
    traj_merged.positions = merged_positions
    traj_merged.velocities = merged_velocities
    traj_merged.accelerations = merged_accelerations

    traj_timed = traj_merged
    print(f"  Merged trajectory: {len(traj_timed.times)} steps, {traj_timed.times[-1]:.2f} s")

    # --- 4) Joint limit validation before execution ---
    print("\n=== Step 4: Joint limit validation ===")
    traj_timed = _scale_trajectory_to_limits(scene, group, traj_timed)
    all_valid, violating_indices = _validate_trajectory_limits(scene, group, traj_timed)
    if all_valid:
        print("  All waypoints are within joint position, velocity, and acceleration limits.")
    else:
        print(f"  WARNING: {len(violating_indices)} waypoint(s) violate joint limits!")
        for idx in violating_indices[:10]:
            q = np.asarray(traj_timed.positions[idx])
            print(f"    Index {idx} (t={traj_timed.times[idx]:.2f}s): {np.round(q, 4)}")
        if len(violating_indices) > 10:
            print(f"    ... and {len(violating_indices) - 10} more violations")
        print("  Aborting execution due to joint limit violations.")
        sys.exit(1)

    # --- 5) Export to .npz (single source of truth) ---
    times_arr, positions_arr, velocities_arr, accelerations_arr = _trajectory_to_arrays(traj_timed)
    peak_v = float(np.max(np.abs(velocities_arr)))

    n_app = len(approach_positions)
    n_pat = len(pattern_positions)
    print(f"\n=== Exported trajectory ===")
    print(f"  Total:     {len(traj_timed.times)} steps, {traj_timed.times[-1]:.1f} s")
    print(f"  Approach:  {n_app} geometric waypoints")
    print(f"  Pattern:   {n_pat} geometric waypoints")
    print(f"  Peak velocity: {peak_v:.3f} rad/s")

    np.savez(
        out,
        times=times_arr,
        positions=positions_arr,
        velocities=velocities_arr,
        accelerations=accelerations_arr,
        dt=np.array(dt),
        joint_names=np.array(joint_names),
        peak_velocity=np.array(peak_v),
    )
    print(f"  Saved to {out}")
    print(f"  Playback topic (JointTrajectory): {COMMAND_TOPIC}")
    print(f"  Publish rate / sample dt: {1.0/dt:.0f} Hz")

    # --- 6) Plot & visualize from the .npz file, not memory variables ---
    print("\n=== Reload trajectory from .npz for Viser ===")
    viz_traj = _load_trajectory_from_npz(out)
    print(f"  Reloaded: {len(viz_traj.times)} steps, {viz_traj.times[-1]:.2f} s")

    plotJointTrajectory(
        viz_traj,
        scene,
        group_name=group,
        title="R1 Pro Left Arm — Cartesian Path Joint Trajectory",
        positions=True,
        velocities=True,
        accelerations=True,
    )

    viz, model_pin, collision_model, visual_model = _setup_viser_visualization(
        viz_traj,
        scene,
        group,
        urdf_xml,
        pkg,
        q_zero_full,
        base_link,
        tip_frames,
        pattern_path,
        host,
        port,
    )

    plt.ion()
    plt.show(block=False)
    plt.pause(0.2)

    _playback_trajectory(viz, scene, group, viz_traj, dt)


if __name__ == "__main__":
    tyro.cli(main)