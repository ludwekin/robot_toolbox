#!/usr/bin/env python3
"""
Template for arbitrary Cartesian robot tasks.

Workflow:
  1. Define target rotation (gripper orientation).
  2. Define waypoint poses for each phase of the task.
  3. Each phase is planned independently via CartesianPathPlanner.
  4. All geometric paths are merged, then time-parameterized by TOPP-RA.
  5. Joint position / velocity / acceleration limits are validated.
  6. Trajectory is exported to .npz (single source of truth for execution
     and Viser playback).

Usage:
    # Default: plan a pick-and-place with the r1_pro_left arm
    PYTHONPATH="" pixi run python template_cartesian_task.py

    # Select a different robot
    PYTHONPATH="" pixi run python template_cartesian_task.py --model franka

    # List available models
    PYTHONPATH="" pixi run python template_cartesian_task.py --list-models
"""

import sys
import time
import tyro
import xacro

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import get_home_configuration, get_model_data
from robot_toolbox.core import Scene, JointConfiguration, CartesianPath, JointPath, JointTrajectory
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner,
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
from robot_toolbox.toppra import PathParameterizerTOPPRA, TOPPRAOptions, SplineFittingMode
from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePositionTrace,
)

# ============================================================================
#  REUSABLE HELPERS  —  copy these into any task script
# ============================================================================


def _as_numpy_list(positions: list) -> list[np.ndarray]:
    """Convert a list of Eigen/numpy position vectors to plain numpy arrays."""
    return [np.asarray(p).copy() for p in positions]


def _insert_hold(
    traj: JointTrajectory,
    hold_duration: float,
    dt: float,
    hold_index: int,
) -> JointTrajectory:
    """Insert a zero-velocity hold into a trajectory after a specific sample index.

    Args:
        traj: The time-parameterized joint trajectory.
        hold_duration: Duration of the hold in seconds.
        dt: Control period in seconds.
        hold_index: The index AFTER which the hold should be inserted.
            This must be a valid index in traj.positions.
    """
    if hold_index < 0 or hold_index >= len(traj.positions):
        raise IndexError(
            f"hold_index {hold_index} out of range [0, {len(traj.positions)})"
        )

    n_hold = max(1, int(round(hold_duration / dt)))

    hold_pos = np.asarray(traj.positions[hold_index]).copy()
    hold_vel = np.zeros_like(hold_pos)
    hold_acc = np.zeros_like(hold_pos)

    result = JointTrajectory()
    result.joint_names = traj.joint_names

    result.times.extend(traj.times[: hold_index + 1])
    result.positions.extend(traj.positions[: hold_index + 1])
    result.velocities.extend(traj.velocities[: hold_index + 1])
    result.accelerations.extend(traj.accelerations[: hold_index + 1])

    t0 = traj.times[hold_index]
    for i in range(1, n_hold + 1):
        result.times.append(t0 + i * dt)
        result.positions.append(hold_pos.copy())
        result.velocities.append(hold_vel.copy())
        result.accelerations.append(hold_acc.copy())

    time_shift = n_hold * dt
    for i in range(hold_index + 1, len(traj.times)):
        result.times.append(traj.times[i] + time_shift)
        result.positions.append(traj.positions[i])
        result.velocities.append(traj.velocities[i])
        result.accelerations.append(traj.accelerations[i])

    return result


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
    reference_path: CartesianPath | None,
    host: str,
    port: str,
):
    """Set up Viser visualization: robot model, optional reference path, and actual trajectory.

    Args:
        viz_traj: The trajectory to visualize.
        scene: The robot scene.
        group: Joint group name.
        urdf_xml: URDF XML string.
        pkg: Package search paths for URDF resources.
        q_zero_full: Full joint configuration for the display pose.
        base_link: Base link name.
        tip_frames: End-effector frame names.
        reference_path: Optional CartesianPath to display as a reference trace.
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

    if reference_path is not None:
        world_T_base = scene.forwardKinematics(q_zero_full, base_link)
        for i, tip_frame in enumerate(tip_frames):
            reference_positions = np.array(
                [(world_T_base @ waypoint)[:3, 3] for waypoint in reference_path.tforms[i]]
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
    """Play back a joint trajectory in Viser at the recorded timing."""
    print("\nPlaying back full trajectory from .npz. Ctrl+C to exit.")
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


def _plan_phase(
    scene: Scene,
    group: str,
    base_link: str,
    tip_frame: str,
    geometric_options: CartesianPlannerOptions,
    waypoints: list[np.ndarray],
    q_start: np.ndarray,
) -> list[np.ndarray]:
    """Plan a single Cartesian phase (list of 4x4 poses) and return the geometric joint path.

    Args:
        scene: The robot scene.
        group: Joint group name.
        base_link: Base link name.
        tip_frame: End-effector frame name.
        geometric_options: Cartesian planner options.
        waypoints: List of 4x4 homogeneous transformation matrices.
        q_start: Full joint configuration at the start of this phase.

    Returns:
        List of joint position arrays (one per geometric waypoint).
    """
    path = CartesianPath([base_link], [tip_frame], [waypoints])
    q_start_cfg = JointConfiguration()
    q_start_cfg.positions = q_start
    planner = CartesianPathPlanner(scene, geometric_options)
    traj_raw = planner.plan(path, q_start_cfg)
    return _as_numpy_list(traj_raw.positions)


def _make_tform(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transformation from a rotation matrix and translation vector."""
    tform = np.eye(4)
    tform[:3, :3] = rot
    tform[:3, 3] = pos
    return tform


# ============================================================================
#  MAIN — modify the waypoint definitions and phase list for your task
# ============================================================================


def main(
    model: str = "r1_pro_left",
    out: str = "cartesian_task.npz",
    max_linear_speed: float = 0.15,
    max_angular_speed: float = 1.0,
    max_linear_acceleration: float = 2.0,
    max_angular_acceleration: float = 8.0,
    max_position_error: float = 0.02,
    max_orientation_error: float = 0.1,
    velocity_scale: float = 1.0,
    acceleration_scale: float = 1.0,
    dt: float = 0.01,
    hold_duration: float = 0.0,
    hold_at_phases: list[int] | None = None,
    host: str = "localhost",
    port: str = "8000",
    list_models: bool = False,
):
    available_models = list(get_model_data().keys())

    if list_models:
        print("Available robot models:")
        for m in available_models:
            print(f"  {m}")
        return

    if model not in available_models:
        print(f"Unknown model '{model}'. Available: {available_models}")
        sys.exit(1)

    md = get_model_data()[model]
    group = md.default_joint_group

    urdf_dir = str(md.urdf_path.parent)
    pkg = [get_package_share_dir(), urdf_dir]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene(
        f"cartesian_task_{model}",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=pkg,
        yaml_config_path=md.yaml_config_path,
    )

    base_link = md.base_link
    tip_frames = md.ee_names
    tip_frame = tip_frames[0]

    # --- Build full configurations ---
    info = scene.getJointGroupInfo(group)
    q_home_full = get_home_configuration(scene, md)

    # ====================================================================
    #  USER MODIFICATION REQUIRED:  target rotation and waypoint poses
    # ====================================================================

    # --- Target rotation (gripper orientation) ---
    # RPY = [0, -pi/2, 0]  →  gripper pointing down in world frame
    target_rot = pin.rpy.rpyToMatrix(0.0, -np.pi / 2, 0.0)

    # Read home pose
    scene.setJointPositions(q_home_full)
    home_pose = scene.forwardKinematics(q_home_full, tip_frame, base_link)
    home_pos = home_pose[:3, 3]

    # --- Define phase waypoints ---
    # Each phase is a list of 4x4 SE(3) matrices.
    # The first waypoint of phase 0 should match the home pose.
    # The first waypoint of every subsequent phase is auto-replaced with
    # the FK of the previous phase's last joint position (ensuring geometric
    # continuity).  Only the *target* waypoints need to be defined.

    # Phase 0: Move from home to a pre-task pose
    phase0_targets = [
        _make_tform(target_rot, home_pos),
        _make_tform(target_rot, home_pos + np.array([0.15, 0.0, -0.10])),
    ]

    # Phase 1: Descend to grasp pose
    phase1_targets = [
        _make_tform(target_rot, home_pos + np.array([0.15, 0.0, -0.25])),
    ]

    # Phase 2: Retreat after grasping
    phase2_targets = [
        _make_tform(target_rot, home_pos + np.array([0.15, 0.0, -0.10])),
    ]

    # Phase 3: Move to place location
    phase3_targets = [
        _make_tform(target_rot, home_pos + np.array([0.05, -0.20, -0.10])),
        _make_tform(target_rot, home_pos + np.array([0.05, -0.20, -0.25])),
    ]

    # --- Collect all phases ---
    # Each entry: (phase_name, target_waypoints_list)
    phases = [
        ("phase0_pre_task", phase0_targets),
        ("phase1_grasp", phase1_targets),
        ("phase2_retreat", phase2_targets),
        ("phase3_place", phase3_targets),
    ]

    # ====================================================================
    #  DO NOT MODIFY BELOW (unless you add/remove phases above)
    # ====================================================================

    # Planner options for geometric-path extraction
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
        speed_mode=CartesianSpeedMode.Bounded,
    )

    # --- Phase-by-phase geometric planning ---
    all_geometric_positions: list[np.ndarray] = []
    phase_boundaries: list[tuple[int, int]] = []  # geometric index ranges for each phase
    q_prev = q_home_full.copy()

    for phase_idx, (phase_name, target_waypoints) in enumerate(phases):
        print(f"\n=== Phase {phase_idx}: {phase_name} ===")

        # Replace first waypoint with the actual current pose (geometric continuity)
        scene.setJointPositions(q_prev)
        actual_start_pose = scene.forwardKinematics(q_prev, tip_frame, base_link)
        start_pos = actual_start_pose[:3, 3]

        waypoints = list(target_waypoints)
        waypoints.insert(0, _make_tform(target_rot, start_pos))

        # Verify first waypoint matches current pose
        first_pos_err = np.linalg.norm(start_pos - waypoints[0][:3, 3])
        assert first_pos_err < 1e-6, f"Phase {phase_idx} start position mismatch: {first_pos_err}"

        try:
            geo_positions = _plan_phase(
                scene, group, base_link, tip_frame,
                geometric_options, waypoints, q_prev,
            )
        except RuntimeError as e:
            print(f"  Phase {phase_idx} ({phase_name}) failed: {e}")
            sys.exit(1)

        phase_start_idx = len(all_geometric_positions)
        all_geometric_positions.extend(geo_positions)
        phase_end_idx = len(all_geometric_positions) - 1
        phase_boundaries.append((phase_start_idx, phase_end_idx))

        print(f"  Phase {phase_idx}: {len(geo_positions)} geometric waypoints")

        # Update q_prev for next phase
        q_prev_full = scene.toFullJointPositions(group, np.asarray(geo_positions[-1]))
        q_prev = q_prev_full.copy()

    # --- Merge and time-parameterize with TOPP-RA ---
    print("\n=== TOPP-RA time parameterization ===")
    joint_names = list(info.joint_names)
    full_path = JointPath()
    full_path.joint_names = joint_names
    full_path.positions = all_geometric_positions

    toppra = PathParameterizerTOPPRA(scene, group)
    try:
        traj_timed = toppra.generate(
            full_path,
            TOPPRAOptions(
                dt=dt,
                mode=SplineFittingMode.LinearBlend,
                velocity_scale=velocity_scale,
                acceleration_scale=acceleration_scale,
            ),
        )
    except RuntimeError as e:
        print(f"  TOPP-RA failed: {e}")
        sys.exit(1)
    print(f"  Dynamic trajectory: {len(traj_timed.times)} steps, {traj_timed.times[-1]:.2f} s")

    # --- Insert holds at requested phase boundaries ---
    if hold_duration > 0.0 and hold_at_phases:
        print(f"\n=== Insert {hold_duration:.1f}s hold(s) ===")
        for phase_idx in sorted(hold_at_phases, reverse=True):
            if phase_idx < 0 or phase_idx >= len(phases):
                print(f"  WARNING: phase {phase_idx} out of range, skipping")
                continue
            # Insert hold AFTER the last waypoint of this phase
            hold_geo_idx = phase_boundaries[phase_idx][1]
            print(f"  Phase {phase_idx}: inserting hold after geometric index {hold_geo_idx}")
            traj_timed = _insert_hold(traj_timed, hold_duration, dt, hold_geo_idx)

    # --- Validate joint limits ---
    print("\n=== Joint limit validation ===")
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

    # --- Export to .npz ---
    times_arr, positions_arr, velocities_arr, accelerations_arr = _trajectory_to_arrays(traj_timed)
    peak_v = float(np.max(np.abs(velocities_arr)))

    print(f"\n=== Exported trajectory ===")
    print(f"  Total:     {len(traj_timed.times)} steps, {traj_timed.times[-1]:.1f} s")
    for phase_idx, (phase_name, _) in enumerate(phases):
        start, end = phase_boundaries[phase_idx]
        print(f"  Phase {phase_idx} ({phase_name}): {end - start + 1} waypoints")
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

    # --- Reload and visualize ---
    print("\n=== Reload trajectory from .npz for Viser ===")
    viz_traj = _load_trajectory_from_npz(out)
    print(f"  Reloaded: {len(viz_traj.times)} steps, {viz_traj.times[-1]:.2f} s")

    plotJointTrajectory(
        viz_traj,
        scene,
        group_name=group,
        title=f"{model} — Cartesian Task Trajectory",
        positions=True,
        velocities=True,
        accelerations=True,
    )

    # Build a reference Cartesian path from all phase targets for Viser
    all_target_tforms = []
    for phase_idx, (_, targets) in enumerate(phases):
        for t in targets:
            all_target_tforms.append(t)
    reference_path = None
    if all_target_tforms:
        reference_path = CartesianPath(
            [base_link] * len(tip_frames),
            tip_frames,
            [all_target_tforms] * len(tip_frames),
        )

    viz, model_pin, collision_model, visual_model = _setup_viser_visualization(
        viz_traj,
        scene,
        group,
        urdf_xml,
        pkg,
        q_home_full,
        base_link,
        tip_frames,
        reference_path,
        host,
        port,
    )

    plt.ion()
    plt.show(block=False)
    plt.pause(0.2)

    _playback_trajectory(viz, scene, group, viz_traj, dt)


if __name__ == "__main__":
    tyro.cli(main)