#!/usr/bin/env python3
"""End-to-end pipeline: 末端动到目标位姿 + 避障.

将 robot_toolbox 的三个模块串联成一条完整的运动规划流水线:

    ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
    │ 1. Optik IK       │ ──> │ 2. RRT 避障规划   │ ──> │ 3. TOPPRA 时间参数│
    │  位姿 -> 关节角   │     │  关节角 -> 避障路径│     │  路径 -> 时间轨迹 │
    └──────────────────┘     └──────────────────┘     └──────────────────┘

基于 galexea_left 6-DOF 臂: 完整 6D 位姿跟踪, 无冗余优化.
- 起点: 全零位姿 (展开). 目标: SRDF ready 姿态的末端位姿.
- orientation_cost 控制朝向跟踪权重 (默认 0.1).

运行:
    python example_optik_rrt_toppra.py
"""

import sys
import time

import tyro
import xacro

try:
    import coal
except ModuleNotFoundError:
    import hppfcl as coal

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import ASSETS_DIR, ObstacleConfig, get_model_data
from robot_toolbox.core import (
    Box,
    CartesianConfiguration,
    JointConfiguration,
    PathShortcutter,
    PathShortcuttingOptions,
    Scene,
)
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.optik import (
    FrameTask,
    FrameTaskOptions,
    Optik,
    PositionLimit,
    VelocityLimit,
)
from robot_toolbox.rrt import RRT, RRTOptions, visualizeTree
from robot_toolbox.toppra import (
    PathParameterizerTOPPRA,
    SplineFittingMode,
    TOPPRAOptions,
)
from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePath,
)


def main(
    host: str = "localhost",
    port: str = "8000",
    rng_seed: int = 42,
    control_freq: float = 200.0,
    max_ik_iters: int = 1000,
    ik_tolerance: float = 5e-3,
    regularization: float = 1e-3,
    orientation_cost: float = 0.1,
    target_pose: list[float] = [0.3, 0.0, 0.4, 0.0, 0.1, 0.1],
    include_obstacle: bool = False,
    rrt_connect: bool = True,
    rrt_star: bool = False,
    max_planning_time: float = 5.0,
    max_nodes: int = 5000,
    include_shortcutting: bool = True,
    toppra_dt: float = 0.01,
    animate: bool = True,
    save_csv: str = "",
):
    """Run the Optik + RRT + TOPPRA pipeline on the galexea_left model.

    Parameters:
        host: Viser visualizer host.
        port: Viser visualizer port.
        rng_seed: RNG seed for RRT reproducibility.
        control_freq: Optik control-loop frequency (Hz); sets the solver timestep.
        max_ik_iters: Maximum Optik iterations before giving up on convergence.
        ik_tolerance: Convergence threshold on end-effector position error (m).
        regularization: Tikhonov regularization weight for the Optik QP Hessian.
        orientation_cost: Orientation tracking weight (position weight is always 1.0).
        target_pose: Target EE pose [x, y, z, roll, pitch, yaw] (meters + radians),
            in the base_link frame.
        include_obstacle: Add a box obstacle to force RRT to detour.
        rrt_connect: Use bidirectional RRT-Connect.
        rrt_star: Use RRT* (asymptotically optimal).
        max_planning_time: RRT time budget (s).
        max_nodes: RRT node budget.
        include_shortcutting: Smooth the RRT path with the PathShortcutter.
        toppra_dt: Trajectory timestep for TOPP-RA (s).
        animate: Play back the final trajectory in the visualizer.
    """
    # ========================================================================
    # 0. 加载模型与场景
    # ========================================================================
    model_key = "galexea_left"
    model_data = get_model_data().get(model_key)
    if model_data is None:
        print(f"Invalid model requested: {model_key}")
        sys.exit(1)

    package_paths = [get_package_share_dir(), str(ASSETS_DIR), str(model_data.urdf_path.parent)]

    urdf_xml = xacro.process_file(model_data.urdf_path).toxml()
    srdf_xml = xacro.process_file(model_data.srdf_path).toxml()

    scene = Scene(
        "pipeline_scene",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=model_data.yaml_config_path,
    )

    group = model_data.default_joint_group
    group_info = scene.getJointGroupInfo(group)
    q_indices = group_info.q_indices
    arm_joint_names = group_info.joint_names
    ee_name = model_data.ee_names[0]
    base_link = model_data.base_link

    # 冗余的 Pinocchio 模型 (带 mimic) 仅用于可视化.
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=package_paths
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=package_paths
    )

    # ========================================================================
    # 1. 可选障碍物 (默认关闭). 开启后加一个盒子挡在工作区中间迫使 RRT 绕路.
    #    注意: 障碍物位置与 target_pose 耦合, 若起止构型碰到障碍物, RRT 会报
    #    "Start/Goal configuration is in collision"; 此时调整障碍物位置/大小
    #    或 target_pose 即可.
    # ========================================================================
    if include_obstacle:
        obstacle = ObstacleConfig(
            name="wall",
            geom=coal.Box(0.12, 0.20, 0.40),
            parent_frame="universe",
            tform=pin.SE3(np.eye(3), np.array([0.20, 0.0, 0.16])).homogeneous,
            color=np.array([0.0, 0.3, 1.0, 0.5]),
        )
        obstacle.addToScene(scene)
        obstacle.addToPinocchioModels(model_pin, collision_model, visual_model)

    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)

    # 关节最大速度 (VelocityLimit 约束用).
    v_max = np.hstack(
        [scene.getJointInfo(n).limits.max_velocity for n in arm_joint_names]
    )

    # 起点: 全零位姿 (arm 展开, 不坍塌). 注意 joint2/joint3 此时在限位边界,
    # 但仍在闭区间内, 合法.
    q_home = np.zeros(len(model_data.starting_joint_config))

    # ========================================================================
    # 2. Optik: 求解目标位姿对应的关节角 (6-DOF, 完整位姿跟踪, 无冗余优化)
    #    Optik 求解的是关节速度 delta_q, 需迭代积分到收敛.
    # ========================================================================
    print("\n=== Step 1/3: Optik IK (target pose -> joint config) ===")
    dt = 1.0 / control_freq
    optik = Optik(scene, group)
    num_vars = len(optik.v_indices)

    # 目标位姿: 直接指定 (位置 m + 欧拉角 rad), 相对于 base_link 系.
    target_pos = np.array(target_pose[:3])
    target_rot = pin.rpy.rpyToMatrix(*target_pose[3:])
    target_tform = np.eye(4)
    target_tform[:3, :3] = target_rot
    target_tform[:3, 3] = target_pos

    target = CartesianConfiguration()
    target.base_frame = base_link
    target.tip_frame = ee_name
    target.tform = target_tform
    frame_task = FrameTask(
        optik,
        scene,
        target,
        FrameTaskOptions(
            position_cost=1.0,
            orientation_cost=orientation_cost,
            task_gain=1.0,
            lm_damping=0.01,
            priority=1,
        ),
    )

    constraints = [PositionLimit(optik, gain=1.0), VelocityLimit(optik, dt, v_max)]

    tasks = [frame_task]
    delta_q = np.zeros(num_vars)
    delta_q_full = np.zeros(model_pin.nv)

    scene.setJointPositions(q_home)
    converged = False
    err = float("inf")
    t0 = time.time()
    for i in range(max_ik_iters):
        q_current = scene.getCurrentJointPositions()

        # 目标位姿 (世界系) -> base 系, 供 FrameTask 使用.
        world_T_target = np.eye(4)
        world_T_target[:3, :3] = target_rot
        world_T_target[:3, 3] = target_pos
        base_T_world = np.linalg.inv(scene.forwardKinematics(q_current, base_link))
        frame_task.setTargetFrameTransform(base_T_world @ world_T_target)

        try:
            optik.solveIk(scene, tasks, constraints, delta_q, regularization)
        except RuntimeError as e:
            delta_q[:] = 0.0
            print(f"  [warn] Optik solve failed at iter {i}: {e}")

        delta_q_full[:] = 0.0
        delta_q_full[optik.v_indices] = delta_q

        q_current = scene.integrate(q_current, delta_q_full)
        scene.setJointPositions(q_current)

        ee_pos = scene.forwardKinematics(q_current, ee_name)[:3, 3]
        err = np.linalg.norm(ee_pos - target_pos)
        if err < ik_tolerance:
            converged = True
            print(
                f"  Converged in {i + 1} iters ({time.time() - t0:.3f} s),"
                f" pos err = {err * 1000:.2f} mm"
            )
            break

    if not converged:
        print(
            f"  [warn] Did not fully converge"
            f" (err = {err * 1000:.2f} mm); using current config."
        )

    q_goal_arm = scene.getCurrentJointPositions()[q_indices].copy()
    print(f"  Target joint config: {np.round(q_goal_arm, 3).tolist()}")

    # ========================================================================
    # 3. RRT: 在关节空间规划一条避障路径 (home -> 目标关节角)
    # ========================================================================
    print("\n=== Step 2/3: RRT collision-free path planning ===")
    scene.setJointPositions(q_home)

    rrt = RRT(
        scene,
        RRTOptions(
            group_name=group,
            max_nodes=max_nodes,
            max_connection_distance=1.0,
            collision_check_step_size=0.05,
            goal_biasing_probability=0.15,
            max_planning_time=max_planning_time,
            rrt_connect=rrt_connect,
            rrt_star=rrt_star,
            fast_return=True,
        ),
    )
    rrt.setRngSeed(rng_seed)

    start = JointConfiguration()
    start.positions = q_home[q_indices]
    goal = JointConfiguration()
    goal.positions = q_goal_arm

    t0 = time.time()
    try:
        path = rrt.plan(start, goal)
    except RuntimeError as e:
        print(f"  [error] RRT planning failed: {e}")
        print(
            "  Try increasing --max-planning-time or --max-nodes,"
            " or moving the obstacle."
        )
        sys.exit(1)
    print(f"  Path found in {time.time() - t0:.3f} s ({len(path.positions)} waypoints)")

    if include_shortcutting and len(path.positions) > 2:
        print("  Shortcutting path...")
        t0 = time.time()
        shortcutter = PathShortcutter(
            scene,
            PathShortcuttingOptions(
                group_name=group,
                max_step_size=0.05,
                max_iters=100,
            ),
        )
        path = shortcutter.shortcut(path)
        print(f"  Shortcutted in {time.time() - t0:.3f}s, {len(path.positions)} pts")

    # ========================================================================
    # 4. TOPPRA: 给路径加上时间最优参数, 得到可执行轨迹
    # ========================================================================
    print("\n=== Step 3/3: TOPP-RA time-optimal parameterization ===")
    toppra = PathParameterizerTOPPRA(scene, group)
    t0 = time.time()
    traj = toppra.generate(
        path, TOPPRAOptions(dt=toppra_dt, mode=SplineFittingMode.Adaptive)
    )
    print(f"  Trajectory in {time.time() - t0:.3f}s, {len(traj.positions)} samples")

    if save_csv:
        P = np.array(traj.positions)
        times = np.array(traj.times)
        times = times - times[0]
        with open(save_csv, "w") as f:
            f.write("time," + ",".join(f"j{i}" for i in range(1, P.shape[1] + 1)) + "\n")
            for t, q in zip(times, P):
                f.write(f"{t:.4f}," + ",".join(f"{x:.6f}" for x in q) + "\n")
        print(f"  Saved trajectory to {save_csv}")
        print(f"  Playback: python3 trajectory_player.py --csv {save_csv} --arm left --blend 4.0 --speed 1.0")

    # ========================================================================
    # 5. 可视化: 搜索树 + 路径 + 起止标记 + 轨迹动画
    # ========================================================================
    print("\n=== Visualization ===")
    viz.display(q_home)
    visualizeTree(viz, scene, rrt, [ee_name], 0.05)
    visualizePath(viz, scene, path, [ee_name], 0.05, (100, 0, 0), "/pipeline/path")

    # 起点 (绿) / 终点 (红) 末端标记.
    q_start_full = scene.toFullJointPositions(group, start.positions)
    q_end_full = scene.toFullJointPositions(group, q_goal_arm)
    viz.viewer.scene.add_icosphere(
        "/pipeline/start", radius=0.03, color=(0, 200, 0),
        position=scene.forwardKinematics(q_start_full, ee_name)[:3, 3],
    )
    viz.viewer.scene.add_icosphere(
        "/pipeline/goal", radius=0.03, color=(200, 0, 0),
        position=scene.forwardKinematics(q_end_full, ee_name)[:3, 3],
    )

    # 画出关节轨迹曲线.
    plt.figure()
    plt.ion()
    fig = plotJointTrajectory(traj, scene, group_name=group)
    plt.draw()
    plt.pause(0.1)

    if animate:
        print("  Animating trajectory... (Ctrl-C to stop)")
        try:
            while True:
                for q in traj.positions:
                    q_full = scene.toFullJointPositions(group, q)
                    viz.display(q_full)
                    time.sleep(toppra_dt)
        except KeyboardInterrupt:
            print("\n  Done.")

    print("\nKeeping viewer open. Press Ctrl-C to exit.")
    try:
        while True:
            plt.pause(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    tyro.cli(main)
