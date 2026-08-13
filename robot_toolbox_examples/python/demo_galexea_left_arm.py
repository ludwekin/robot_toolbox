#!/usr/bin/env python3
"""
Galexea 左臂笛卡尔路径规划完整 API Demo

场景描述：
  仅使用 galexea_left 手臂，演示笛卡尔路径规划模块的完整功能集。

功能演示：
  1. 多种路径形状生成（直线、L 形、圆弧、螺旋）
  2. Bounded vs TimeOptimal 速度模式对比
  3. 自定义 CartesianPlannerComponents（Optik + FrameTask + 约束）
  4. 轨迹指标计算（路径长度、速度/加速度比）
  5. 路径质量评估（achieved vs reference path）
  6. Viser 3D 可视化 + matplotlib 轨迹绘图

使用方法:
  cd /home/kaka/robot_toolbox/robot_toolbox_examples/python
  pixi run python demo_galexea_left_arm.py

可选参数:
  --shape    路径形状 (straight, l_shape, arc, spiral, all)
  --mode     规划模式 (bounded, timeoptimal, both)
  --no-vis   跳过可视化（仅规划指标）
"""

import sys
import time
import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import ASSETS_DIR, get_model_data
from robot_toolbox.core import (
    CartesianConfiguration,
    CartesianPath,
    JointConfiguration,
    Scene,
)
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner,
    CartesianPlannerComponents,
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
from robot_toolbox.optik import (
    ConfigurationTask,
    ConfigurationTaskOptions,
    FrameTask,
    FrameTaskOptions,
    Optik,
    PositionLimit,
    VelocityLimit,
)
from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePositionTrace,
)


def load_galexea_left():
    """
    加载 galexea_left 手臂的场景与模型配置。

    Returns:
        (scene, model_data) 元组
    """
    model_data = get_model_data()["galexea_left"]
    pkg_paths = [get_package_share_dir(), str(ASSETS_DIR)]

    urdf_content = model_data.urdf_path.read_text()
    srdf_content = model_data.srdf_path.read_text()

    scene = Scene(
        "galexea_left_scene",
        urdf=urdf_content,
        srdf=srdf_content,
        package_paths=pkg_paths,
        yaml_config_path=str(model_data.yaml_config_path),
    )
    return scene, model_data


def make_straight_path(
    scene: Scene, md, q_full: np.ndarray, distance: float = 0.05, steps: int = 5
) -> CartesianPath:
    """
    生成直线路径：沿 X 轴方向移动。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置
        distance: 移动总距离（米）
        steps: 路径点数（含起点）

    Returns:
        CartesianPath 路径
    """
    tip_frame = md.ee_names[0]
    base_frame = md.base_link
    start = scene.forwardKinematics(q_full, tip_frame, base_frame)

    tforms = []
    for i in range(steps):
        pose = start.copy()
        pose[0, 3] += distance * i / (steps - 1)
        tforms.append(np.asfortranarray(pose))

    return CartesianPath([base_frame], [tip_frame], [tforms])


def make_l_shape_path(
    scene: Scene, md, q_full: np.ndarray, x_extent: float = 0.05, z_extent: float = 0.04
) -> CartesianPath:
    """
    生成 L 形路径：先沿 X 轴移动，再沿 Z 轴移动。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置
        x_extent: X 方向移动距离
        z_extent: Z 方向移动距离

    Returns:
        CartesianPath 路径
    """
    tip_frame = md.ee_names[0]
    base_frame = md.base_link
    start = scene.forwardKinematics(q_full, tip_frame, base_frame)

    tforms = []
    seg1_steps = 4
    seg2_steps = 4

    for i in range(seg1_steps + 1):
        pose = start.copy()
        pose[0, 3] += x_extent * i / seg1_steps
        tforms.append(np.asfortranarray(pose))

    for i in range(1, seg2_steps + 1):
        pose = start.copy()
        pose[0, 3] += x_extent
        pose[2, 3] += z_extent * i / seg2_steps
        tforms.append(np.asfortranarray(pose))

    return CartesianPath([base_frame], [tip_frame], [tforms])


def make_arc_path(
    scene: Scene, md, q_full: np.ndarray, radius: float = 0.05, angle: float = np.pi / 2
) -> CartesianPath:
    """
    生成圆弧路径：在 XY 平面内绕 Z 轴旋转。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置
        radius: 圆弧半径
        angle: 扫掠角度（弧度）

    Returns:
        CartesianPath 路径
    """
    tip_frame = md.ee_names[0]
    base_frame = md.base_link
    start = scene.forwardKinematics(q_full, tip_frame, base_frame)

    tforms = []
    steps = 8
    for i in range(steps + 1):
        theta = angle * i / steps
        pose = start.copy()
        pose[0, 3] += radius * np.cos(theta) - radius
        pose[1, 3] += radius * np.sin(theta)
        tforms.append(np.asfortranarray(pose))

    return CartesianPath([base_frame], [tip_frame], [tforms])


def make_spiral_path(
    scene: Scene, md, q_full: np.ndarray, turns: float = 0.75, radius: float = 0.04, z_rise: float = 0.03
) -> CartesianPath:
    """
    生成螺旋路径：绕 Z 轴旋转同时沿 Z 轴上升。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置
        turns: 螺旋圈数
        radius: 螺旋半径
        z_rise: Z 轴总上升量

    Returns:
        CartesianPath 路径
    """
    tip_frame = md.ee_names[0]
    base_frame = md.base_link
    start = scene.forwardKinematics(q_full, tip_frame, base_frame)

    tforms = []
    steps = 20
    for i in range(steps + 1):
        t = i / steps
        theta = 2 * np.pi * turns * t
        pose = start.copy()
        pose[0, 3] += radius * np.cos(theta)
        pose[1, 3] += radius * np.sin(theta)
        pose[2, 3] += z_rise * t
        tforms.append(np.asfortranarray(pose))

    return CartesianPath([base_frame], [tip_frame], [tforms])


def make_s_shape_path(
    scene: Scene, md, q_full: np.ndarray, amplitude: float = 0.03, length: float = 0.06
) -> CartesianPath:
    """
    生成 S 形路径：沿 X 轴移动同时 Y 轴做正弦摆动。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置
        amplitude: Y 轴摆动振幅
        length: X 轴移动总长度

    Returns:
        CartesianPath 路径
    """
    tip_frame = md.ee_names[0]
    base_frame = md.base_link
    start = scene.forwardKinematics(q_full, tip_frame, base_frame)

    tforms = []
    steps = 10
    for i in range(steps + 1):
        t = i / steps
        pose = start.copy()
        pose[0, 3] += length * t
        pose[1, 3] += amplitude * np.sin(2 * np.pi * t)
        tforms.append(np.asfortranarray(pose))

    return CartesianPath([base_frame], [tip_frame], [tforms])


def get_path_generators(scene, md, q_full):
    """
    返回所有路径生成器的字典。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置

    Returns:
        dict[名称, 生成器函数]
    """
    return {
        "straight": lambda: make_straight_path(scene, md, q_full, distance=0.05, steps=5),
        "l_shape": lambda: make_l_shape_path(scene, md, q_full, x_extent=0.04, z_extent=0.03),
        "arc": lambda: make_arc_path(scene, md, q_full, radius=0.045, angle=np.pi * 0.6),
        "spiral": lambda: make_spiral_path(scene, md, q_full, turns=0.5, radius=0.035, z_rise=0.025),
        "s_shape": lambda: make_s_shape_path(scene, md, q_full, amplitude=0.025, length=0.05),
    }


def create_planner(
    scene: Scene,
    md,
    speed_mode: CartesianSpeedMode,
    use_custom_components: bool = False,
) -> CartesianPathPlanner:
    """
    创建笛卡尔路径规划器。

    Args:
        scene: 场景
        md: 模型配置
        speed_mode: 速度模式
        use_custom_components: 是否使用自定义组件

    Returns:
        CartesianPathPlanner 实例
    """
    options = CartesianPlannerOptions(
        group_name=md.default_joint_group,
        dt=0.01,
        max_linear_speed=0.12,
        max_angular_speed=0.5,
        max_linear_acceleration=0.6,
        max_angular_acceleration=2.5,
        max_position_error=0.005,
        max_orientation_error=0.01,
        speed_mode=speed_mode,
        velocity_scale=0.85,
        acceleration_scale=0.85,
    )

    if use_custom_components:
        optik = Optik(scene, md.default_joint_group)

        tip_frame = md.ee_names[0]
        base_frame = md.base_link
        tform = scene.forwardKinematics(
            scene.getCurrentJointPositions(), tip_frame, base_frame
        )
        target = CartesianConfiguration(base_frame, tip_frame, np.asfortranarray(tform))

        frame_task_opts = FrameTaskOptions(
            priority=1,
            position_cost=2.0,
            orientation_cost=1.0,
            task_gain=1.2,
            lm_damping=0.015,
            max_position_error=0.006,
            max_rotation_error=0.02,
        )
        frame_task = FrameTask(optik, scene, target, frame_task_opts)

        config_weights = np.full(optik.num_variables, 0.15)
        config_opts = ConfigurationTaskOptions(priority=2)
        target_q = scene.getCurrentJointPositions()[optik.q_indices]
        config_task = ConfigurationTask(optik, target_q, config_weights, config_opts)

        vel_limits = scene.getVelocityLimitVectors(md.default_joint_group)
        v_max = vel_limits[1] if vel_limits else None
        if v_max is not None:
            v_max_scaled = np.abs(v_max) * 0.75
        else:
            v_max_scaled = np.full(optik.num_variables, 0.5)

        vel_constraint = VelocityLimit(optik, dt=0.01, v_max=v_max_scaled)
        pos_constraint = PositionLimit(optik, gain=1.5)

        components = CartesianPlannerComponents()
        components.optik = optik
        components.tracking_tasks = [frame_task]
        components.extra_tasks = [config_task]
        components.constraints = [vel_constraint, pos_constraint]
        components.barriers = []

        return CartesianPathPlanner(scene, options, components)

    return CartesianPathPlanner(scene, options)


def plan_and_analyze(planner, path, q_start, label=""):
    """
    执行规划并进行完整的指标分析。

    Args:
        planner: 规划器实例
        path: 笛卡尔路径
        q_start: 起始关节配置
        label: 标签文字

    Returns:
        (traj, metrics_dict) 元组
    """
    print(f"\n  [{label}]")
    t0 = time.time()
    try:
        traj = planner.plan(path, q_start)
    except RuntimeError as e:
        print(f"    规划失败: {e}")
        return None, {}

    elapsed = time.time() - t0
    vel_ratio, acc_ratio = planner.compute_peak_limit_ratios(traj)
    path_len = planner.compute_achieved_path_length(traj, path)

    metrics = {
        "planning_time_ms": elapsed * 1e3,
        "duration_s": traj.times[-1],
        "num_samples": len(traj.times),
        "path_length_m": path_len,
        "peak_velocity_ratio": vel_ratio,
        "peak_acceleration_ratio": acc_ratio,
    }

    print(f"    规划耗时: {elapsed * 1e3:.1f} ms")
    print(f"    轨迹时长: {traj.times[-1]:.3f} s | 采样点数: {len(traj.times)}")
    print(f"    路径长度: {path_len:.4f} m")
    print(f"    峰值速度比: {vel_ratio:.2f} | 峰值加速度比: {acc_ratio:.2f}")

    return traj, metrics


def print_comparison_table(results: dict):
    """
    打印不同路径/模式的对比表格。

    Args:
        results: dict[标签, metrics_dict]
    """
    print("\n" + "=" * 90)
    print("指标对比表")
    print("=" * 90)
    header = f"  {'方案':<30s} {'耗时(ms)':>8s} {'时长(s)':>8s} {'路径长(m)':>10s} {'速度比':>7s} {'加速度比':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, m in results.items():
        if m:
            print(
                f"  {label:<30s} {m['planning_time_ms']:8.1f} {m['duration_s']:8.3f} "
                f"{m['path_length_m']:10.4f} {m['peak_velocity_ratio']:7.2f} {m['peak_acceleration_ratio']:8.2f}"
            )
    print("=" * 90)


def visualize_results(scene, md, q_full, path, traj, results_list):
    """
    启动 Viser 可视化 + matplotlib 轨迹图。

    Args:
        scene: 场景
        md: 模型配置
        q_full: 全关节配置
        path: 参考路径
        traj: 规划轨迹
        results_list: 其他结果用于绘图
    """
    print("\n  启动可视化 (Viser localhost:8000)...")
    pkg_paths = [get_package_share_dir(), str(ASSETS_DIR)]

    urdf_content = md.urdf_path.read_text()

    pin_model = pin.buildModelFromXML(urdf_content, mimic=True)
    col_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_content, pin.GeometryType.COLLISION, package_dirs=pkg_paths
    )
    vis_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_content, pin.GeometryType.VISUAL, package_dirs=pkg_paths
    )

    viz = ViserVisualizer(pin_model, col_model, vis_model)
    viz.initViewer(open=True, loadModel=True, host="localhost", port="8000")
    viz.display(q_full)

    base_frame = md.base_link
    tip_frame = md.ee_names[0]
    world_T_base = scene.forwardKinematics(q_full, base_frame)

    ref_positions = np.array(
        [(world_T_base @ wp)[:3, 3] for wp in path.tforms[0]]
    )
    visualizePositionTrace(
        viz,
        ref_positions,
        trace_name=f"/ref_path/{tip_frame}",
        waypoint_root=f"/ref_waypoints/{tip_frame}",
        trace_color=(40, 180, 40),
        waypoint_color=(40, 180, 40),
        line_width=4.0,
        waypoint_radius=0.004,
    )

    visualizeJointTrajectory(
        viz, scene, traj, [tip_frame],
        color=(220, 40, 40),
        name=f"/actual_path/{tip_frame}",
    )

    print("  播放轨迹动画（Ctrl+C 退出）...")
    dt = 0.01
    try:
        while True:
            for positions in traj.positions:
                q_play = scene.toFullJointPositions(md.default_joint_group, positions)
                viz.display(q_play)
                time.sleep(dt)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass

    print("\n  绘制关节轨迹图...")
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 4 * len(results_list)))

        for idx, (label, traj_item) in enumerate(results_list):
            if traj_item is None:
                continue
            plotJointTrajectory(
                traj_item, scene,
                group_name=md.default_joint_group,
                title=label,
                positions=True,
                velocities=True,
            )

        plt.ion()
        plt.show(block=False)
        plt.pause(0.2)
    except Exception as e:
        print(f"  绘图失败: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Galexea 左臂笛卡尔路径规划完整 API Demo"
    )
    parser.add_argument(
        "--shape",
        choices=["straight", "l_shape", "arc", "spiral", "s_shape", "all"],
        default="all",
        help="路径形状",
    )
    parser.add_argument(
        "--mode",
        choices=["bounded", "timeoptimal", "both"],
        default="both",
        help="规划模式",
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="跳过可视化",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Galexea 左臂笛卡尔路径规划完整 API Demo")
    print("=" * 70)

    # ========== 1. 加载场景 ==========
    print("\n[1] 加载 Galexea 左臂...")
    scene, md = load_galexea_left()
    q_full = np.array(md.starting_joint_config)
    scene.setJointPositions(q_full)
    print(f"  模型: {md.urdf_path}")
    print(f"  关节组: {md.default_joint_group}")
    print(f"  末端帧: {md.ee_names}")

    # ========== 2. 生成路径 ==========
    print(f"\n[2] 生成路径 (形状={args.shape})...")
    generators = get_path_generators(scene, md, q_full)

    if args.shape == "all":
        shapes = list(generators.keys())
    else:
        shapes = [args.shape]

    paths = {}
    for shape in shapes:
        path = generators[shape]()
        paths[shape] = path
        tip = md.ee_names[0]
        positions = np.array([wp[:3, 3] for wp in path.tforms[0]])
        distance = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
        print(f"  {shape}: {len(path.tforms[0])} 个路径点, 总长 {distance:.4f} m")

    # ========== 3. 规划 ==========
    q_start = JointConfiguration()
    q_start.positions = q_full

    results = {}
    all_traj_for_viz = []
    selected_path_for_viz = None
    selected_traj_for_viz = None

    modes_to_run = []
    if args.mode == "both":
        modes_to_run = [
            ("Bounded", CartesianSpeedMode.Bounded, False),
            ("TimeOptimal", CartesianSpeedMode.TimeOptimal, False),
            ("Custom+TO", CartesianSpeedMode.TimeOptimal, True),
        ]
    elif args.mode == "bounded":
        modes_to_run = [
            ("Bounded", CartesianSpeedMode.Bounded, False),
        ]
    else:
        modes_to_run = [
            ("TimeOptimal", CartesianSpeedMode.TimeOptimal, False),
            ("Custom+TO", CartesianSpeedMode.TimeOptimal, True),
        ]

    for shape_name, path in paths.items():
        print("\n" + "-" * 70)
        print(f"路径: {shape_name}")
        print("-" * 70)

        for mode_label, speed_mode, use_custom in modes_to_run:
            planner = create_planner(scene, md, speed_mode, use_custom)
            label = f"{shape_name:>10s} + {mode_label}"
            traj, metrics = plan_and_analyze(planner, path, q_start, label)
            results[label] = metrics

            if traj is not None:
                all_traj_for_viz.append((label, traj))
                if selected_path_for_viz is None:
                    selected_path_for_viz = path
                    selected_traj_for_viz = traj

    # ========== 4. 打印对比表 ==========
    print_comparison_table(results)

    # ========== 5. 可视化 ==========
    if not args.no_vis and selected_path_for_viz is not None:
        visualize_results(
            scene, md, q_full,
            selected_path_for_viz,
            selected_traj_for_viz,
            all_traj_for_viz,
        )

    print("\n" + "=" * 70)
    print("Demo 完成！")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n用户中断退出")
        sys.exit(0)