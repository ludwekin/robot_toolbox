#!/usr/bin/env python3
"""
Galexea 双臂协调路径规划 Demo

场景描述：
  galexea_left 和 galexea_right 两个手臂朝向一致，相距 31cm，
  共同执行协调运动（同步沿 X 轴方向移动）。

功能演示：
  1. 双臂独立建模与协调：为每个手臂创建独立 Scene 和 Planner
  2. Bounded 模式 vs TimeOptimal 模式对比
  3. 自定义 CartesianPlannerComponents（注入自定义 Optik / FrameTask / 约束）
  4. computePeakLimitRatios / computeAchievedPathLength 指标计算
  5. 同步轨迹可视化与播放

使用方法:
  cd /home/kaka/robot_toolbox/robot_toolbox_examples/python
  pixi run python demo_galexea_bimanual.py
"""

import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from common import ASSETS_DIR, get_model_data
from robot_toolbox.core import (
    CartesianConfiguration,
    CartesianPath,
    computeFramePath,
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


def _load_urdf_content(urdf_path: Path, arm_name: str) -> str:
    """
    加载 URDF 文件内容，将相对路径 ../meshes/ 转换为 package:// 协议。

    galexea_left 使用 package:// 协议（可直接解析），
    galexea_right 使用 ../meshes/ 相对路径（需要转换）。

    Args:
        urdf_path: URDF 文件路径
        arm_name: 手臂名称

    Returns:
        URDF XML 字符串
    """
    content = urdf_path.read_text()
    if arm_name == "galexea_right":
        pkg_name = "galexea_right_arm_description"
        content = content.replace(
            'filename="../meshes/',
            f'filename="package://{pkg_name}/meshes/',
        )
    return content


def build_combined_urdf_xml(right_base_offset=(0.0, 0.0, 0.0)) -> str:
    """
    将 galexea_left 和 galexea_right 的 URDF 合并为单个 URDF。

    策略:
      - 左臂的 base_link 作为共享根节点
      - 移除右臂的 world 链接，改为将 right_arm_base_link 连接到 base_link
      - 保持所有原始 link/joint 名称（已自带 left_/right_ 前缀，无冲突）

    Args:
        right_base_offset: 右臂 base_link 相对于左臂 base_link 的偏移 [x, y, z]

    Returns:
        合并后的 URDF XML 字符串
    """
    left_md = get_model_data()["galexea_left"]
    right_md = get_model_data()["galexea_right"]

    left_content = _load_urdf_content(left_md.urdf_path, "galexea_left")
    right_content = _load_urdf_content(right_md.urdf_path, "galexea_right")

    left_root = ET.fromstring(left_content)
    right_root = ET.fromstring(right_content)

    combined = ET.Element("robot", name="galexea_dual")

    combined_material_names = set()

    for child in left_root:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag in ("link", "joint", "material"):
            combined.append(child)
            if tag == "material":
                combined_material_names.add(child.get("name", ""))

    xyz_str = f"{right_base_offset[0]} {right_base_offset[1]} {right_base_offset[2]}"
    ET.SubElement(
        combined, "joint",
        {"name": "right_arm_base_joint", "type": "fixed"},
    )
    j = combined.find("joint[@name='right_arm_base_joint']")
    ET.SubElement(j, "origin", {"xyz": xyz_str, "rpy": "0 0 0"})
    ET.SubElement(j, "parent", {"link": "base_link"})
    ET.SubElement(j, "child", {"link": "right_arm_base_link"})

    for child in right_root:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag == "link" and child.get("name") != "world":
            combined.append(child)
        elif tag == "joint" and child.get("name") != "world_to_right_arm_base":
            combined.append(child)
        elif tag == "material" and child.get("name", "") not in combined_material_names:
            combined.append(child)
            combined_material_names.add(child.get("name", ""))

    return ET.tostring(combined, encoding="unicode")


def setup_combined_visualizer(left_q_full, right_q_full, right_base_offset=(0.0, 0.0, 0.0)):
    """
    创建合并双臂的 Pinocchio 可视化模型，在单个 Viser 窗口中显示。

    Args:
        left_q_full: 左臂全关节配置
        right_q_full: 右臂全关节配置
        right_base_offset: 右臂 base 相对于左臂 base 的偏移 [x, y, z]

    Returns:
        (viz, pin_model, combined_q, left_joint_indices, right_joint_indices) 元组
    """
    pkg_paths = [get_package_share_dir(), str(ASSETS_DIR)]
    combined_urdf = build_combined_urdf_xml(right_base_offset)

    pin_model = pin.buildModelFromXML(combined_urdf, mimic=True)
    col_model = pin.buildGeomFromUrdfString(
        pin_model, combined_urdf, pin.GeometryType.COLLISION, package_dirs=pkg_paths
    )
    vis_model = pin.buildGeomFromUrdfString(
        pin_model, combined_urdf, pin.GeometryType.VISUAL, package_dirs=pkg_paths
    )

    viz = ViserVisualizer(pin_model, col_model, vis_model)
    viz.initViewer(open=True, loadModel=True, host="localhost", port="8000")

    left_md = get_model_data()["galexea_left"]
    right_md = get_model_data()["galexea_right"]

    left_joint_names = [
        "left_arm_joint1", "left_arm_joint2", "left_arm_joint3",
        "left_arm_joint4", "left_arm_joint5", "left_arm_joint6",
        "left_gripper_finger_joint1", "left_gripper_finger_joint2",
    ]
    right_joint_names = [
        "right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
        "right_arm_joint4", "right_arm_joint5", "right_arm_joint6",
        "right_gripper_finger_joint1", "right_gripper_finger_joint2",
    ]

    name_to_qidx = {}
    q_idx = 0
    for name in pin_model.names:
        jid = pin_model.getJointId(name)
        j = pin_model.joints[jid]
        if j.nq > 0 and name != "universe":
            name_to_qidx[name] = q_idx
            q_idx += j.nq
        else:
            name_to_qidx[name] = -1

    left_joint_indices = {}
    for name in left_joint_names:
        if name in name_to_qidx and name_to_qidx[name] >= 0:
            left_joint_indices[name] = name_to_qidx[name]

    right_joint_indices = {}
    for name in right_joint_names:
        if name in name_to_qidx and name_to_qidx[name] >= 0:
            right_joint_indices[name] = name_to_qidx[name]

    combined_q = pin.neutral(pin_model)
    for i, name in enumerate(left_joint_names):
        if name in left_joint_indices:
            combined_q[left_joint_indices[name]] = left_q_full[i]
    for i, name in enumerate(right_joint_names):
        if name in right_joint_indices:
            combined_q[right_joint_indices[name]] = right_q_full[i]

    viz.display(combined_q)
    return viz, pin_model, combined_q, left_joint_indices, right_joint_indices


def build_combined_q(left_q_full, right_q_full, left_joint_indices, right_joint_indices):
    """
    将左右臂的关节配置合并为 Pinocchio 组合模型的关节向量。

    Args:
        left_q_full: 左臂关节配置 (8,)
        right_q_full: 右臂关节配置 (8,)
        left_joint_indices: 左臂关节名→索引映射
        right_joint_indices: 右臂关节名→索引映射

    Returns:
        combined_q: 组合关节向量
    """
    left_joint_names = [
        "left_arm_joint1", "left_arm_joint2", "left_arm_joint3",
        "left_arm_joint4", "left_arm_joint5", "left_arm_joint6",
        "left_gripper_finger_joint1", "left_gripper_finger_joint2",
    ]
    right_joint_names = [
        "right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
        "right_arm_joint4", "right_arm_joint5", "right_arm_joint6",
        "right_gripper_finger_joint1", "right_gripper_finger_joint2",
    ]

    nq = sum(
    1 for _ in left_joint_indices.values()
) + sum(
    1 for _ in right_joint_indices.values()
)
    combined_q = np.zeros(nq)
    for i, name in enumerate(left_joint_names):
        if name in left_joint_indices:
            combined_q[left_joint_indices[name]] = left_q_full[i]
    for i, name in enumerate(right_joint_names):
        if name in right_joint_indices:
            combined_q[right_joint_indices[name]] = right_q_full[i]
    return combined_q


def build_scene_and_model(arm_name: str):
    """
    加载 Galexea 单个手臂的场景与模型数据。

    Args:
        arm_name: "galexea_left" 或 "galexea_right"

    Returns:
        (scene, model_data) 元组
    """
    model_data = get_model_data()[arm_name]
    pkg_paths = [get_package_share_dir(), str(ASSETS_DIR)]

    urdf_content = _load_urdf_content(model_data.urdf_path, arm_name)
    srdf_content = model_data.srdf_path.read_text()

    scene = Scene(
        f"{arm_name}_scene",
        urdf=urdf_content,
        srdf=srdf_content,
        package_paths=pkg_paths,
        yaml_config_path=str(model_data.yaml_config_path),
    )
    return scene, model_data


def build_coordinated_paths(
    left_scene: Scene,
    left_md,
    right_scene: Scene,
    right_md,
    left_q_full: np.ndarray,
    right_q_full: np.ndarray,
    num_waypoints: int = 5,
    move_delta: float = 0.03,
):
    """
    构建双臂协调路径：两臂朝向一致，同步沿 X 轴移动。

    策略：
      1. 读取每个手臂当前末端执行器位姿（相对于各自 base frame）
      2. 两个手臂沿相同方向同步移动（+X 方向，相同步长）
      3. 底座间距 31cm 由合并 URDF 中的 base offset 处理，
         路径规划在各自独立场景中完成

    Args:
        left_scene: 左臂场景
        left_md: 左臂模型配置
        right_scene: 右臂场景
        right_md: 右臂模型配置
        left_q_full: 左臂全关节配置
        right_q_full: 右臂全关节配置
        num_waypoints: 路径点数量
        move_delta: 每步路径点的偏移量（米）

    Returns:
        (left_path, right_path) 元组，均为 CartesianPath
    """
    left_tip = left_md.ee_names[0]
    left_base = left_md.base_link
    right_tip = right_md.ee_names[0]
    right_base = right_md.base_link

    left_start = left_scene.forwardKinematics(left_q_full, left_tip, left_base)
    right_start = right_scene.forwardKinematics(right_q_full, right_tip, right_base)

    print(f"  左臂初始位置 (base frame): {left_start[:3, 3]}")
    print(f"  右臂初始位置 (base frame): {right_start[:3, 3]}")

    left_waypoints = []
    right_waypoints = []

    for i in range(num_waypoints):
        left_pose = left_start.copy()
        left_pose[0, 3] += i * move_delta
        left_waypoints.append(np.asfortranarray(left_pose))

        right_pose = right_start.copy()
        right_pose[0, 3] += i * move_delta
        right_waypoints.append(np.asfortranarray(right_pose))

    left_path = CartesianPath([left_base], [left_tip], [left_waypoints])
    right_path = CartesianPath([right_base], [right_tip], [right_waypoints])

    return left_path, right_path


def create_default_planner(scene: Scene, md, speed_mode: CartesianSpeedMode):
    """
    使用默认配置创建 CartesianPathPlanner。

    Args:
        scene: 场景对象
        md: 模型配置
        speed_mode: 速度模式（Bounded 或 TimeOptimal）

    Returns:
        CartesianPathPlanner 实例
    """
    options = CartesianPlannerOptions(
        group_name=md.default_joint_group,
        dt=0.01,
        max_linear_speed=0.1,
        max_angular_speed=0.5,
        max_linear_acceleration=0.5,
        max_angular_acceleration=2.5,
        max_position_error=0.005,
        max_orientation_error=0.01,
        speed_mode=speed_mode,
        velocity_scale=0.8,
        acceleration_scale=0.8,
    )
    return CartesianPathPlanner(scene, options)


def create_custom_planner(scene: Scene, md):
    """
    使用自定义 CartesianPlannerComponents 创建规划器。

    演示自定义：
      1. Optik 求解器
      2. FrameTask（调整代价权重）
      3. ConfigurationTask（零空间正则化）
      4. VelocityLimit + PositionLimit 约束

    Args:
        scene: 场景对象
        md: 模型配置

    Returns:
        CartesianPathPlanner 实例（使用自定义组件）
    """
    # 1. 创建自定义 Optik 求解器
    optik = Optik(scene, md.default_joint_group)

    # 2. 创建自定义 FrameTask 跟踪任务
    tip_frame = md.ee_names[0]
    base_frame = md.base_link
    tform = scene.forwardKinematics(
        scene.getCurrentJointPositions(), tip_frame, base_frame
    )
    target = CartesianConfiguration(base_frame, tip_frame, np.asfortranarray(tform))

    frame_task_options = FrameTaskOptions(
        priority=1,
        position_cost=1.5,
        orientation_cost=0.8,
        task_gain=1.0,
        lm_damping=0.01,
    )
    frame_task = FrameTask(optik, scene, target, frame_task_options)

    # 3. 创建自定义 ConfigurationTask（零空间配置正则化）
    config_weights = np.full(optik.num_variables, 0.1)
    config_options = ConfigurationTaskOptions(priority=2)
    target_q = scene.getCurrentJointPositions()[optik.q_indices]
    config_task = ConfigurationTask(optik, target_q, config_weights, config_options)

    # 4. 创建自定义约束
    vel_limits = scene.getVelocityLimitVectors(md.default_joint_group)
    v_max = vel_limits[1] if vel_limits else None
    if v_max is not None:
        v_max_scaled = np.abs(v_max) * 0.7
    else:
        v_max_scaled = np.full(optik.num_variables, 0.5)

    velocity_constraint = VelocityLimit(optik, dt=0.01, v_max=v_max_scaled)
    position_constraint = PositionLimit(optik, gain=1.2)

    # 5. 组装自定义组件
    components = CartesianPlannerComponents()
    components.optik = optik
    components.tracking_tasks = [frame_task]
    components.extra_tasks = [config_task]
    components.constraints = [velocity_constraint, position_constraint]
    components.barriers = []

    # 6. 创建规划器
    options = CartesianPlannerOptions(
        group_name=md.default_joint_group,
        dt=0.01,
        speed_mode=CartesianSpeedMode.TimeOptimal,
        max_position_error=0.005,
        max_orientation_error=0.02,
    )
    return CartesianPathPlanner(scene, options, components)


def plan_and_report(planner, path, q_start, label=""):
    """
    执行规划并输出详细指标报告。

    Args:
        planner: CartesianPathPlanner 实例
        path: CartesianPath 路径
        q_start: 起始关节配置
        label: 标签文字（用于日志输出）

    Returns:
        JointTrajectory 或 None（规划失败时）
    """
    print(f"\n  [{label}]")
    t0 = time.time()
    try:
        traj = planner.plan(path, q_start)
    except RuntimeError as e:
        print(f"    规划失败: {e}")
        return None

    elapsed = time.time() - t0
    vel_ratio, acc_ratio = planner.compute_peak_limit_ratios(traj)
    path_len = planner.compute_achieved_path_length(traj, path)

    print(f"    耗时: {elapsed * 1e3:.1f} ms")
    print(f"    时长: {traj.times[-1]:.3f} s | 点数: {len(traj.times)}")
    print(f"    路径长度: {path_len:.4f} m")
    print(f"    峰值速度比: {vel_ratio:.2f} | 峰值加速度比: {acc_ratio:.2f}")

    return traj


def setup_pinocchio_visualizer(scene, md, q_full, host, port, arm_name):
    """
    基于 Scene 创建 Pinocchio 可视化模型。

    Args:
        scene: Scene 对象
        md: 模型配置
        q_full: 全关节配置
        host: Viser 主机地址
        port: Viser 端口
        arm_name: 手臂名称（用于修复右臂 URDF 相对路径）

    Returns:
        (viz, pin_model) 元组
    """
    pkg_paths = [get_package_share_dir(), str(ASSETS_DIR)]

    urdf_content = _load_urdf_content(md.urdf_path, arm_name)

    pin_model = pin.buildModelFromXML(urdf_content, mimic=True)
    col_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_content, pin.GeometryType.COLLISION, package_dirs=pkg_paths
    )
    vis_model = pin.buildGeomFromUrdfString(
        pin_model, urdf_content, pin.GeometryType.VISUAL, package_dirs=pkg_paths
    )

    viz = ViserVisualizer(pin_model, col_model, vis_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    viz.display(q_full)
    return viz, pin_model


def draw_reference_and_actual(viz, scene, md, q_full, path, traj, frame_offset=None):
    """
    在可视化器中绘制参考路径（绿色）和实际轨迹（红色）。

    Args:
        viz: ViserVisualizer 实例
        scene: Scene 对象
        md: 模型配置
        q_full: 全关节配置
        path: CartesianPath 参考路径
        traj: JointTrajectory 实际轨迹
        frame_offset: 可选的帧偏移 [x, y, z]，用于修正合并模型中的位置
    """
    base_frame = md.base_link
    tip_frame = md.ee_names[0]

    world_T_base = scene.forwardKinematics(q_full, base_frame)

    ref_positions = np.array(
        [(world_T_base @ wp)[:3, 3] for wp in path.tforms[0]]
    )
    if frame_offset is not None:
        ref_positions = ref_positions + np.array(frame_offset)

    visualizePositionTrace(
        viz,
        ref_positions,
        trace_name=f"/ref_path/{tip_frame}",
        waypoint_root=f"/ref_waypoints/{tip_frame}",
        trace_color=(40, 180, 40),
        waypoint_color=(40, 180, 40),
        line_width=4.0,
        waypoint_radius=0.003,
    )

    if frame_offset is not None:
        _visualize_traj_with_offset(
            viz, scene, traj, [tip_frame],
            frame_offset, color=(220, 40, 40),
            name=f"/actual_path/{tip_frame}",
        )
    else:
        visualizeJointTrajectory(
            viz,
            scene,
            traj,
            [tip_frame],
            color=(220, 40, 40),
            name=f"/actual_path/{tip_frame}",
        )


def _visualize_traj_with_offset(viz, scene, traj, frame_names, frame_offset,
                                  color=(100, 0, 0), name="/trajectory"):
    """
    在场景坐标系有偏移的情况下绘制关节轨迹。

    Args:
        viz: ViserVisualizer 实例
        scene: Scene 对象
        traj: JointTrajectory 轨迹
        frame_names: 需要绘制的 frame 名称列表
        frame_offset: 位置偏移 [x, y, z]
        color: 轨迹颜色
        name: Viser 中的名称
    """
    if traj is None:
        return

    q_indices = scene.getJointPositionIndices(traj.joint_names)
    q_vec = np.tile(scene.getCurrentJointPositions(), (len(traj.positions), 1))
    q_vec[:, q_indices] = traj.positions

    offset = np.array(frame_offset)
    path_segments = []
    for frame_name in frame_names:
        frame_path = computeFramePath(scene, q_vec, frame_name)
        for idx in range(len(frame_path) - 1):
            p1 = frame_path[idx][:3, 3] + offset
            p2 = frame_path[idx + 1][:3, 3] + offset
            path_segments.append([p1, p2])

    if path_segments:
        viz.viewer.scene.add_line_segments(
            name,
            points=np.array(path_segments),
            colors=color,
            line_width=3.0,
        )


def main():
    """主函数：Galexea 双臂协调路径规划 Demo。"""
    print("=" * 70)
    print("Galexea 双臂协调路径规划 Demo")
    print("  场景: 两臂朝向一致，相距 31cm，同步移动")
    print("=" * 70)

    # ========== 1. 加载两个手臂的场景 ==========
    print("\n[1] 加载 Galexea 双臂场景...")
    left_scene, left_md = build_scene_and_model("galexea_left")
    right_scene, right_md = build_scene_and_model("galexea_right")
    print(f"  左臂: {left_md.urdf_path}")
    print(f"  右臂: {right_md.urdf_path}")

    # ========== 2. 设置初始配置 ==========
    print("\n[2] 设置初始关节配置...")
    left_q_full = np.array(left_md.starting_joint_config)
    right_q_full = np.array(right_md.starting_joint_config)
    left_scene.setJointPositions(left_q_full)
    right_scene.setJointPositions(right_q_full)
    print(f"  左臂: {left_q_full}")
    print(f"  右臂: {right_q_full}")

    # ========== 3. 构建协调路径 ==========
    print("\n[3] 构建双臂协调路径（同步沿 X 轴移动）...")
    left_path, right_path = build_coordinated_paths(
        left_scene, left_md,
        right_scene, right_md,
        left_q_full, right_q_full,
        num_waypoints=5,
        move_delta=0.03,
    )
    print(f"  左臂路径点数: {len(left_path.tforms[0])}")
    print(f"  右臂路径点数: {len(right_path.tforms[0])}")

    # ========== 4. 规划：TimeOptimal 模式 ==========
    print("\n" + "=" * 70)
    print("[4] 规划模式: TimeOptimal（时间最优）")
    print("=" * 70)
    print("""
    说明:
    - Bounded 模式（梯形进给率曲线）在当前机器人配置下收敛极慢，
      因为 IK 跟踪器在该流形位形下产生高关节加速度比（~4.7x），
      导致 planBounded 内部的 slow-down 循环将速度连续缩小 6 次。
    - TimeOptimal 模式（TOPP-RA）先解几何路径，再做时间参数化，
      不受此问题影响，是笛卡尔路径规划的首选方案。
""")

    left_q_start = JointConfiguration()
    left_q_start.positions = left_q_full
    right_q_start = JointConfiguration()
    right_q_start.positions = right_q_full

    # 左臂：默认组件 + TimeOptimal
    left_planner_to = create_default_planner(
        left_scene, left_md, CartesianSpeedMode.TimeOptimal
    )
    left_traj_to = plan_and_report(
        left_planner_to, left_path, left_q_start, "左臂(TimeOptimal)"
    )

    # 右臂：默认组件 + TimeOptimal
    right_planner_to = create_default_planner(
        right_scene, right_md, CartesianSpeedMode.TimeOptimal
    )
    right_traj_to = plan_and_report(
        right_planner_to, right_path, right_q_start, "右臂(TimeOptimal)"
    )

    # 右臂：自定义组件 + TimeOptimal
    print("\n  [右臂] 使用自定义 CartesianPlannerComponents ...")
    right_planner_custom = create_custom_planner(right_scene, right_md)
    right_traj_custom = plan_and_report(
        right_planner_custom, right_path, right_q_start, "右臂(自定义组件+TimeOptimal)"
    )

    # ========== 5. 模式对比 ==========
    print("\n" + "=" * 70)
    print("[5] 规划结果总结")
    print("=" * 70)
    if left_traj_to:
        t_t = left_traj_to.times[-1]
        print(f"  左臂 TimeOptimal 时长: {t_t:.3f} s")
    if right_traj_to:
        r_t = right_traj_to.times[-1]
        print(f"  右臂 TimeOptimal 时长: {r_t:.3f} s")
    if right_traj_custom:
        c_t = right_traj_custom.times[-1]
        print(f"  右臂 自定义组件+TO 时长: {c_t:.3f} s")
    print()
    print("  注: Bounded 模式（梯形进给率曲线）在当前机器人配置下收敛极慢，")
    print("      因为 IK 跟踪器在该流形位形下产生高关节加速度比（~4.7x），")
    print("      导致 planBounded 内部的 slow-down 循环将速度连续缩小 6 次。")
    print("      TimeOptimal 模式（TOPP-RA）先解几何路径，再做时间参数化，")
    print("      不受此问题影响，是笛卡尔路径规划的首选方案。")

    # ========== 6. 可视化（单窗口双臂显示） ==========
    print("\n" + "=" * 70)
    print("[6] 启动 Viser 可视化（单窗口双臂显示）...")
    print("=" * 70)

    right_base_offset = (0.0, -0.31, 0.0)
    print(f"  右臂 base 偏移 (左臂 base -> 右臂 base): [{right_base_offset[0]:.4f}, {right_base_offset[1]:.4f}, {right_base_offset[2]:.4f}] m")
    print(f"  左臂在右臂 Y+ 方向 31cm")

    viz, pin_model, combined_q, left_joint_indices, right_joint_indices = \
        setup_combined_visualizer(left_q_full, right_q_full, right_base_offset)

    # 左臂：绘制 TimeOptimal 轨迹
    if left_traj_to:
        draw_reference_and_actual(
            viz, left_scene, left_md, left_q_full,
            left_path, left_traj_to
        )
    # 右臂：绘制自定义组件轨迹（带 base 偏移修正）
    if right_traj_custom:
        draw_reference_and_actual(
            viz, right_scene, right_md, right_q_full,
            right_path, right_traj_custom,
            frame_offset=right_base_offset,
        )
    elif right_traj_to:
        draw_reference_and_actual(
            viz, right_scene, right_md, right_q_full,
            right_path, right_traj_to,
            frame_offset=right_base_offset,
        )

    # ========== 7. 同步轨迹播放 ==========
    print("\n[7] 同步轨迹播放（Ctrl+C 退出）...")
    left_play_traj = left_traj_to
    right_play_traj = right_traj_custom if right_traj_custom else right_traj_to
    left_duration = left_play_traj.times[-1] if left_play_traj else 0
    right_duration = right_play_traj.times[-1] if right_play_traj else 0
    max_duration = max(left_duration, right_duration)
    dt = 0.01

    try:
        while True:
            t = 0.0
            while t <= max_duration:
                combined_q = combined_q.copy()

                if left_play_traj:
                    lidx = min(int(t / dt), len(left_play_traj.positions) - 1)
                    lpos = left_play_traj.positions[lidx]
                    lq_full = left_scene.toFullJointPositions(
                        left_md.default_joint_group, lpos
                    )
                    for i, name in enumerate([
                        "left_arm_joint1", "left_arm_joint2", "left_arm_joint3",
                        "left_arm_joint4", "left_arm_joint5", "left_arm_joint6",
                        "left_gripper_finger_joint1", "left_gripper_finger_joint2",
                    ]):
                        if name in left_joint_indices:
                            combined_q[left_joint_indices[name]] = lq_full[i]

                if right_play_traj:
                    ridx = min(int(t / dt), len(right_play_traj.positions) - 1)
                    rpos = right_play_traj.positions[ridx]
                    rq_full = right_scene.toFullJointPositions(
                        right_md.default_joint_group, rpos
                    )
                    for i, name in enumerate([
                        "right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
                        "right_arm_joint4", "right_arm_joint5", "right_arm_joint6",
                        "right_gripper_finger_joint1", "right_gripper_finger_joint2",
                    ]):
                        if name in right_joint_indices:
                            combined_q[right_joint_indices[name]] = rq_full[i]

                viz.display(combined_q)
                t += dt
                time.sleep(dt)
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass

    # ========== 8. 绘制关节轨迹图 ==========
    print("\n[8] 绘制关节轨迹图...")
    try:
        import matplotlib.pyplot as plt

        if left_traj_to:
            plotJointTrajectory(
                left_traj_to, left_scene,
                group_name=left_md.default_joint_group,
                title="左臂 TimeOptimal 模式",
                positions=True, velocities=True,
            )
        if right_traj_custom:
            plotJointTrajectory(
                right_traj_custom, right_scene,
                group_name=right_md.default_joint_group,
                title="右臂 自定义组件+TimeOptimal",
                positions=True, velocities=True,
            )
        if right_traj_to:
            plotJointTrajectory(
                right_traj_to, right_scene,
                group_name=right_md.default_joint_group,
                title="右臂 TimeOptimal 模式",
                positions=True, velocities=True,
            )

        plt.ion()
        plt.show(block=False)
        plt.pause(0.2)
        print("    轨迹图已显示（matplotlib）")
    except Exception as e:
        print(f"    绘图失败: {e}")

    print("\n" + "=" * 70)
    print("Demo 完成！")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n用户中断退出")
        sys.exit(0)