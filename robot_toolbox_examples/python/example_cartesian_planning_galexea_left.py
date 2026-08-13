#!/usr/bin/env python3
"""
Plans a lawnmower Cartesian path for the Galexea left arm and exports the
trajectory to .npz for real-robot playback.

The trajectory: joint-space approach (zero → pattern) → 2s hold → pattern.
All waypoints share the same end-effector orientation.

Usage:
    PYTHONPATH="" pixi run python example_cartesian_planning_galexea_left.py
    PYTHONPATH="" pixi run python example_cartesian_planning_galexea_left.py --path-size 0.25 --path-plane y-z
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
from robot_toolbox.core import Scene, JointConfiguration, CartesianPath, JointPath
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

VEL_CMD = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
COMMAND_TOPIC = "/motion_target/target_joint_state_arm_left"

_PATH_PLANE_DIRS = {
    "x-y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    "x-z": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "y-z": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-y+z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-y-z": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
}

Q_ZERO = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
Q_PATTERN = [1.17, 1.10, -0.52, -0.77, -1.16, -0.20]


def round_corners(
    vertices: list[np.ndarray], radius: float,
    max_arc_step_deg: float = 1.0, min_arc_length: float = 0.0,
) -> list[np.ndarray]:
    if radius <= 0.0 or len(vertices) < 3:
        return vertices
    out = [vertices[0]]
    for i in range(1, len(vertices) - 1):
        prev_v, corner, next_v = vertices[i - 1], vertices[i], vertices[i + 1]
        in_vec, out_vec = corner - prev_v, next_v - corner
        len_in, len_out = np.linalg.norm(in_vec), np.linalg.norm(out_vec)
        if len_in < 1e-9 or len_out < 1e-9:
            out.append(corner); continue
        d_in, d_out = in_vec / len_in, out_vec / len_out
        deflection = np.arccos(np.clip(d_in @ d_out, -1.0, 1.0))
        if deflection < 1e-6 or deflection > np.pi - 1e-6:
            out.append(corner); continue
        half = 0.5 * deflection
        tangent = min(radius * np.tan(half), 0.5 * len_in, 0.5 * len_out)
        eff_radius = tangent / np.tan(half)
        if eff_radius * deflection < min_arc_length:
            out.append(corner); continue
        center = corner + (d_out - d_in) / np.linalg.norm(d_out - d_in) * (eff_radius / np.cos(half))
        tangent_in = corner - tangent * d_in
        x = (tangent_in - center) / np.linalg.norm(tangent_in - center)
        y = d_in
        num_arc = max(1, int(np.ceil(np.degrees(deflection) / max_arc_step_deg)))
        for k in range(num_arc + 1):
            theta = deflection * k / num_arc
            out.append(center + eff_radius * (x * np.cos(theta) + y * np.sin(theta)))
    out.append(vertices[-1])
    return out


def make_lawnmower_path(
    scene, base_link, tip_frames, q_full, path_size, path_num_passes,
    path_corner_radius, path_corner_arc_step_deg, path_corner_min_arc_length,
    u_dir, v_dir, target_rot,
) -> CartesianPath:
    vertices = []
    for i in range(path_num_passes):
        v = path_size * i / (path_num_passes - 1) if path_num_passes > 1 else 0.0
        u_values = (0.0, path_size) if i % 2 == 0 else (path_size, 0.0)
        for u in u_values:
            vertices.append(u * u_dir + v * v_dir)
    positions = round_corners(vertices, path_corner_radius, path_corner_arc_step_deg, path_corner_min_arc_length)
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
    return CartesianPath([base_link] * len(tip_frames), tip_frames, tforms)


def _segment_velocities(pos, dt):
    v = np.zeros_like(pos)
    if len(pos) > 1:
        v[:-1] = (pos[1:] - pos[:-1]) / dt
        v[-1] = v[-2]
    return v


def main(
    out: str = "galexea_left_lawnmower.npz",
    speed_mode: CartesianSpeedMode = CartesianSpeedMode.TimeOptimal,
    max_linear_speed: float = 0.15, max_angular_speed: float = 1.0,
    max_linear_acceleration: float = 2.0, max_angular_acceleration: float = 8.0,
    max_position_error: float = 0.02, max_orientation_error: float = 0.1,
    velocity_scale: float = 1.0, acceleration_scale: float = 1.0,
    dt: float = 0.01,
    path_plane: str = "y-z", path_size: float = 0.15, path_num_passes: int = 5,
    path_corner_radius: float = 0.0,
    hold_duration: float = 0.0,
    host: str = "localhost", port: str = "8000",
):
    model = "galexea_left"
    md = get_model_data()[model]
    group = md.default_joint_group

    if path_plane not in _PATH_PLANE_DIRS:
        print(f"Invalid --path-plane: {path_plane}"); sys.exit(1)
    u_dir, v_dir = _PATH_PLANE_DIRS[path_plane]

    urdf_dir = str(ASSETS_DIR / "galexea_left_arm_description" / "urdf")
    pkg = [get_package_share_dir(), urdf_dir, str(ASSETS_DIR), str(ASSETS_DIR / "galexea_left_arm_description")]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()

    scene = Scene("galexea_left_cartesian_scene", urdf=urdf_xml, srdf=srdf_xml,
                  package_paths=pkg, yaml_config_path=md.yaml_config_path)

    base_link = md.base_link
    tip_frames = md.ee_names
    tip_frame = tip_frames[0]
    info = scene.getJointGroupInfo(group)
    joint_names = info.joint_names

    # --- Configs ---
    q_home = get_home_configuration(scene, md)
    q_zero_full = q_home.copy()
    for idx, val in zip(info.q_indices, Q_ZERO):
        q_zero_full[idx] = val
    q_pattern_full = q_home.copy()
    for idx, val in zip(info.q_indices, Q_PATTERN):
        q_pattern_full[idx] = val

    scene.setJointPositions(q_pattern_full)
    pattern_pose = scene.forwardKinematics(q_pattern_full, tip_frame, base_link)
    target_rot = np.eye(3)  # RPY [0,0,0]
    pattern_start_pos = pattern_pose[:3, 3]
    pattern_start_pos = pattern_pose[:3, 3]
    z_axis = target_rot[:, 2]
    r = np.arctan2(target_rot[2, 1], target_rot[2, 2])
    p = np.arcsin(-target_rot[2, 0])
    y = np.arctan2(target_rot[1, 0], target_rot[0, 0])

    scene.setJointPositions(q_zero_full)
    zero_pose = scene.forwardKinematics(q_zero_full, tip_frame, base_link)

    print(f"Zero config      (arm): {np.round(Q_ZERO, 3)}")
    print(f"  FK pos: [{zero_pose[0,3]:.3f}, {zero_pose[1,3]:.3f}, {zero_pose[2,3]:.3f}]")
    print(f"Pattern config   (arm): {np.round(Q_PATTERN, 3)}")
    print(f"  FK pos: [{pattern_start_pos[0]:.3f}, {pattern_start_pos[1]:.3f}, {pattern_start_pos[2]:.3f}]")
    print(f"  RPY: [{r:.4f}, {p:.4f}, {y:.4f}]")
    print(f"  approach (z): [{z_axis[0]:.3f}, {z_axis[1]:.3f}, {z_axis[2]:.3f}]")

    # --- 1) Joint-space approach ---
    print("\n=== Step 1: Joint-space approach (zero → pattern start) ===")
    q_zero_arm = np.array(Q_ZERO)
    q_pattern_arm = np.array(Q_PATTERN)
    app_wps = [q_zero_arm * (1.0 - s) + q_pattern_arm * s for s in np.linspace(0, 1, 5)]
    app_jp = JointPath()
    app_jp.joint_names = joint_names
    app_jp.positions = app_wps
    app_toppra = PathParameterizerTOPPRA(scene, group)
    traj_approach = app_toppra.generate(app_jp, TOPPRAOptions(dt=dt, mode=SplineFittingMode.Cubic))
    print(f"  Approach: {len(traj_approach.times)} steps, {traj_approach.times[-1]:.2f} s")

    # --- 2) Hold ---
    print(f"\n=== Step 2: Hold {hold_duration:.1f} s ===")
    num_hold = int(hold_duration / dt) if hold_duration > 0 else 0
    approach_end = np.array(traj_approach.positions[-1])
    hold_positions = np.tile(approach_end, (num_hold, 1))

    # --- 3) Pattern ---
    print(f"\n=== Step 3: Lawnmower ({path_plane} plane, {path_size:.2f} m, {path_num_passes} passes) ===")
    pattern_path = make_lawnmower_path(
        scene, base_link, tip_frames, q_pattern_full,
        path_size, path_num_passes, path_corner_radius, 1.0, max_linear_speed * dt,
        u_dir, v_dir, target_rot,
    )

    options = CartesianPlannerOptions(
        group_name=group, dt=dt,
        max_linear_speed=max_linear_speed, max_angular_speed=max_angular_speed,
        max_linear_acceleration=max_linear_acceleration, max_angular_acceleration=max_angular_acceleration,
        max_position_error=max_position_error, max_orientation_error=max_orientation_error,
        velocity_scale=velocity_scale, acceleration_scale=acceleration_scale,
        speed_mode=speed_mode,
    )
    planner = CartesianPathPlanner(scene, options)

    q_start = JointConfiguration()
    q_start.positions = q_pattern_full
    t0 = time.time()
    try:
        traj_pattern = planner.plan(pattern_path, q_start)
    except RuntimeError as e:
        print(f"  Pattern failed: {e}"); sys.exit(1)
    elapsed = time.time() - t0
    peak_vr, peak_ar = planner.compute_peak_limit_ratios(traj_pattern)
    print(f"  Planned in {elapsed*1e3:.0f} ms")
    print(f"  Samples: {len(traj_pattern.times)}, duration: {traj_pattern.times[-1]:.3f} s")
    print(f"  Path length: {planner.compute_achieved_path_length(traj_pattern, pattern_path):.4f} m")
    print(f"  Peak v / limit: {peak_vr:.2f}  Peak a / limit: {peak_ar:.2f}")

    # --- Concatenate ---
    all_positions = np.vstack([
        np.array(traj_approach.positions), hold_positions, np.array(traj_pattern.positions),
    ])
    all_velocities = np.vstack([
        _segment_velocities(np.array(traj_approach.positions), dt),
        _segment_velocities(hold_positions, dt),
        _segment_velocities(np.array(traj_pattern.positions), dt),
    ])
    peak_v = float(np.max(np.abs(all_velocities)))
    total_steps = len(all_positions)

    n_app, n_pat = len(traj_approach.positions), len(traj_pattern.positions)
    print(f"\n=== Exported trajectory ===")
    print(f"  Total:     {total_steps} steps, {total_steps*dt:.1f} s")
    print(f"  Approach:  {n_app} steps, {traj_approach.times[-1]:.1f} s")
    print(f"  Hold:      {num_hold} steps, {hold_duration:.1f} s")
    print(f"  Pattern:   {n_pat} steps, {traj_pattern.times[-1]:.1f} s")
    print(f"  Peak velocity (FD): {peak_v:.3f} rad/s")

    np.savez(out, positions=all_positions, velocities=all_velocities,
             dt=np.array(dt), joint_names=np.array(joint_names), peak_velocity=np.array(peak_v))
    print(f"  Saved to {out}")
    print(f"  Topic: {COMMAND_TOPIC}")

    # --- Plot & visualize ---
    plotJointTrajectory(traj_pattern, scene, group_name=group,
                        title="Galexea Left Arm — Cartesian Path Joint Trajectory",
                        positions=True, velocities=True)

    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg)
    visual_model = pin.buildGeomFromUrdfString(model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg)
    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_zero_full)

    world_T_base = scene.forwardKinematics(q_pattern_full, base_link)
    for i, tip in enumerate(tip_frames):
        reference_positions = np.array([(world_T_base @ wp)[:3, 3] for wp in pattern_path.tforms[i]])
        visualizePositionTrace(viz, reference_positions, trace_name=f"/reference_path/{tip}",
                               waypoint_root=f"/reference_waypoints/{tip}",
                               trace_color=(40, 180, 40), waypoint_color=(40, 180, 40),
                               line_width=4.0, waypoint_radius=0.0025)
    visualizeJointTrajectory(viz, scene, traj_pattern, tip_frames,
                             color=(220, 40, 40), name="/actual_path")

    plt.ion(); plt.show(block=False); plt.pause(0.2)

    print("\nPlaying back full trajectory. Ctrl+C to exit.")
    try:
        while True:
            for gp in all_positions:
                ts = time.perf_counter()
                viz.display(scene.toFullJointPositions(group, gp))
                time.sleep(max(0.0, dt - (time.perf_counter() - ts)))
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
