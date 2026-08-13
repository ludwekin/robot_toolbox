#!/usr/bin/env python3
"""
Galexea 双臂追踪同一空间轨迹 Demo

场景描述：
  galexea_left 和 galexea_right 两个机械臂底座 Y 方向相距 31cm 面对面，
  末端 (gripper_link) 沿自身 X 方向延伸 8cm 作为 TCP。
  左臂 EE RPY=(0,0,-1.57) → X轴指向 -Y (朝向右臂)
  右臂 EE RPY=(0,0, 1.57) → X轴指向 +Y (朝向左臂)
  两臂各在自己 home 位置附近执行 YZ 平面的圆形轨迹（面对面画圆），
  保持安全间距不碰撞。

功能演示：
  1. TCP 偏移计算（gripper_link + 8cm * X_axis）
  2. 公共目标点计算（两 TCP 世界中点，确保两臂可达）
  3. 圆形轨迹生成（世界坐标 YZ 平面）
  4. 双臂同步路径规划（TimeOptimal 模式）
  5. 单窗口双臂同步可视化

使用方法:
  cd /home/kaka/robot_toolbox/robot_toolbox_examples/python
  pixi run python demo_galexea_kiss.py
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
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePositionTrace,
)

# TCP 偏移：gripper_link 沿自身 X 方向延伸 8cm
TCP_OFFSET = 0.08
# 右臂底座相对于左臂底座的偏移（Y 方向 -31cm）
RIGHT_BASE_OFFSET = (0.0, -0.31, 0.0)
# 右臂圆形轨迹在世界的 Y 方向偏移，使其在 +Y 区域绘圆，与左臂 -Y 区域分离
# 不偏移时右圆中心 Y≈-0.033，与左圆中心 Y≈-0.277 同在负半轴，导致臂杆碰撞
RIGHT_CIRCLE_Y_OFFSET = 0.12


def _load_urdf_content(urdf_path, arm_name):
    content = urdf_path.read_text()
    if arm_name == "galexea_left":
        pkg_name = "galexea_left_arm_description"
        content = content.replace(
            'filename="../meshes/',
            f'filename="package://{pkg_name}/meshes/',
        )
    elif arm_name == "galexea_right":
        pkg_name = "galexea_right_arm_description"
        content = content.replace(
            'filename="../meshes/',
            f'filename="package://{pkg_name}/meshes/',
        )
    return content


def build_combined_urdf_xml(right_base_offset=RIGHT_BASE_OFFSET):
    left_md = get_model_data()["galexea_left"]
    right_md = get_model_data()["galexea_right"]

    left_content = _load_urdf_content(left_md.urdf_path, "galexea_left")
    right_content = _load_urdf_content(right_md.urdf_path, "galexea_right")

    left_root = ET.fromstring(left_content)
    right_root = ET.fromstring(right_content)

    combined = ET.Element("robot", name="galexea_dual_shared")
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


def setup_combined_visualizer(left_q_full, right_q_full,
                               right_base_offset=RIGHT_BASE_OFFSET):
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


def build_scene_and_model(arm_name):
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


def create_default_planner(scene, md, speed_mode=CartesianSpeedMode.TimeOptimal):
    options = CartesianPlannerOptions(
        group_name=md.default_joint_group,
        dt=0.01,
        max_linear_speed=0.2,
        max_angular_speed=1.0,
        max_linear_acceleration=0.5,
        max_angular_acceleration=2.5,
        max_position_error=0.02,
        max_orientation_error=0.02,
        speed_mode=speed_mode,
        velocity_scale=0.8,
        acceleration_scale=0.8,
    )
    return CartesianPathPlanner(scene, options)


def plan_and_report(planner, path, q_start, label=""):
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


def compute_tcp_pose(scene, q_full, tip_frame, base_frame):
    """
    计算 TCP 位姿：gripper_link 沿自身 X 方向延伸 TCP_OFFSET。
    返回 TCP 位姿 (4x4 齐次矩阵)，在 base_frame 坐标系下。
    """
    ee_pose = scene.forwardKinematics(q_full, tip_frame, base_frame)
    tcp_pose = ee_pose.copy()
    tcp_pose[:3, 3] += TCP_OFFSET * ee_pose[:3, 0]
    return tcp_pose


def world_to_base_frame(point_world, base_offset):
    """将世界坐标点转换到指定 base 坐标系"""
    return point_world - np.array(base_offset)


def tcp_world_to_ee_pose(tcp_target_world, ee_orient, base_offset):
    """
    将 TCP 世界坐标目标转换为 EE (gripper_link) base 坐标系位姿。
    EE 朝向保持 ee_orient 不变。

    原理:
      tcp = ee_pos + TCP_OFFSET * ee_x_axis
      => ee_pos = tcp - TCP_OFFSET * ee_x_axis
    """
    tcp_base = world_to_base_frame(tcp_target_world, base_offset)
    ee_pos = tcp_base - TCP_OFFSET * ee_orient[:3, 0]
    pose = np.eye(4)
    pose[:3, :3] = ee_orient
    pose[:3, 3] = ee_pos
    return np.asfortranarray(pose)


def get_ee_rpy(ee_orient):
    """从旋转矩阵提取 RPY (roll, pitch, yaw)"""
    yaw = np.arctan2(ee_orient[1, 0], ee_orient[0, 0])
    pitch = np.arctan2(-ee_orient[2, 0], np.sqrt(ee_orient[0, 0]**2 + ee_orient[1, 0]**2))
    roll = np.arctan2(ee_orient[2, 1], ee_orient[2, 2])
    return roll, pitch, yaw


def build_shared_trajectory_paths(
    left_scene, left_md,
    right_scene, right_md,
    left_q_full, right_q_full,
    circle_radius=0.02,
    num_circle_points=12,
):
    """
    构建双臂追踪同一空间轨迹的路径。

    策略：
      1. 左臂 EE RPY=(0,0,-1.57): X轴→-Y, TCP = EE + 8cm*(-Y)
      2. 右臂 EE RPY=(0,0, 1.57): X轴→+Y, TCP = EE + 8cm*(+Y)
      3. 左臂底座在 (0,0,0), 右臂底座在 (0,-0.31,0)
      4. 两臂各在自己 home TCP 位置附近执行 YZ 平面圆形轨迹
      5. 完整路径: home → start_point → circle[1..N-1] → start_point → home

    Returns:
        (left_path, right_path, left_tcp_traj, right_tcp_traj, left_start_world, right_start_world)
    """
    left_tip = left_md.ee_names[0]
    left_base = left_md.base_link
    right_tip = right_md.ee_names[0]
    right_base = right_md.base_link

    left_ee_pose = left_scene.forwardKinematics(left_q_full, left_tip, left_base)
    right_ee_pose = right_scene.forwardKinematics(right_q_full, right_tip, right_base)

    left_tcp = compute_tcp_pose(left_scene, left_q_full, left_tip, left_base)
    right_tcp = compute_tcp_pose(right_scene, right_q_full, right_tip, right_base)

    left_tcp_world = left_tcp[:3, 3].copy()
    right_tcp_world = right_tcp[:3, 3] + np.array(RIGHT_BASE_OFFSET)

    left_ee_orient = left_ee_pose[:3, :3].copy()
    right_ee_orient = right_ee_pose[:3, :3].copy()

    # --- 调试输出 ---
    l_r, l_p, l_y = get_ee_rpy(left_ee_orient)
    r_r, r_p, r_y = get_ee_rpy(right_ee_orient)

    print(f"  === EE 朝向验证 ===")
    print(f"  左臂 EE ({left_tip})")
    print(f"    base 下 pos: {left_ee_pose[:3, 3].round(4)}")
    print(f"    RPY: ({l_r:.4f}, {l_p:.4f}, {l_y:.4f})  (期望: (0, 0, -1.57))")
    print(f"    X轴 (EE base): {left_ee_orient[:, 0].round(4)}")
    print(f"    TCP = EE + 8cm*X: {left_tcp[:3, 3].round(4)}")
    print(f"    TCP (world): {left_tcp_world.round(4)}")

    print(f"  右臂 EE ({right_tip})")
    print(f"    base 下 pos: {right_ee_pose[:3, 3].round(4)}")
    print(f"    RPY: ({r_r:.4f}, {r_p:.4f}, {r_y:.4f})  (期望: (0, 0, 1.57))")
    print(f"    X轴 (EE base): {right_ee_orient[:, 0].round(4)}")
    print(f"    TCP = EE + 8cm*X: {right_tcp[:3, 3].round(4)}")
    print(f"    TCP (world): {right_tcp_world.round(4)}")

    tcp_dist = np.linalg.norm(right_tcp_world - left_tcp_world)
    print(f"  两 TCP 世界距离: {tcp_dist:.4f} m")

    # --- 验证 TCP 计算正确性 ---
    # 从 TCP 反推 EE，验证一致性
    left_ee_from_tcp = tcp_world_to_ee_pose(left_tcp_world, left_ee_orient, (0, 0, 0))
    right_ee_from_tcp = tcp_world_to_ee_pose(right_tcp_world, right_ee_orient, RIGHT_BASE_OFFSET)
    print(f"  === TCP→EE 反推验证 ===")
    print(f"  左臂 EE (反推): pos={left_ee_from_tcp[:3, 3].round(4)}, "
          f"原始 pos={left_ee_pose[:3, 3].round(4)}")
    print(f"  右臂 EE (反推): pos={right_ee_from_tcp[:3, 3].round(4)}, "
          f"原始 pos={right_ee_pose[:3, 3].round(4)}")

    # --- 构建圆形轨迹（世界坐标，YZ 平面） ---
    # 圆心 = home TCP 世界位置 + Y 偏移让右臂在 +Y 区域画圆
    left_center = left_tcp_world.copy()
    right_center = right_tcp_world.copy()
    right_center[1] += RIGHT_CIRCLE_Y_OFFSET

    print(f"  左臂轨迹中心 (home TCP world): {left_center.round(4)}")
    print(f"  右臂轨迹中心 (home TCP world): {right_center.round(4)}")

    left_circle_pts = []
    right_circle_pts = []
    for i in range(num_circle_points):
        angle = 2 * np.pi * i / num_circle_points
        offset = np.array([
            0.0,
            circle_radius * np.cos(angle),
            circle_radius * np.sin(angle),
        ])
        left_circle_pts.append(left_center + offset)
        right_circle_pts.append(right_center + offset)

    left_start_world = left_circle_pts[0].copy()
    right_start_world = right_circle_pts[0].copy()

    print(f"  左臂 start_point (world): {left_start_world.round(4)}")
    print(f"  右臂 start_point (world): {right_start_world.round(4)}")

    LEFT_BASE_OFFSET = (0.0, 0.0, 0.0)
    left_waypoints = []
    right_waypoints = []

    # === 完整路径结构: home → start → circle[1..N-1] → start → home ===

    # 1. home 点 (TCP = home TCP)
    left_waypoints.append(
        tcp_world_to_ee_pose(left_tcp_world, left_ee_orient, LEFT_BASE_OFFSET)
    )
    right_waypoints.append(
        tcp_world_to_ee_pose(right_tcp_world, right_ee_orient, RIGHT_BASE_OFFSET)
    )

    # 2. start_point (TCP = start_point)
    left_waypoints.append(
        tcp_world_to_ee_pose(left_start_world, left_ee_orient, LEFT_BASE_OFFSET)
    )
    right_waypoints.append(
        tcp_world_to_ee_pose(right_start_world, right_ee_orient, RIGHT_BASE_OFFSET)
    )

    # 3. 圆形轨迹 (跳过 start_point, 从 angle=2π/N 开始)
    for pt in left_circle_pts[1:]:
        left_waypoints.append(
            tcp_world_to_ee_pose(pt, left_ee_orient, LEFT_BASE_OFFSET)
        )
    for pt in right_circle_pts[1:]:
        right_waypoints.append(
            tcp_world_to_ee_pose(pt, right_ee_orient, RIGHT_BASE_OFFSET)
        )

    # 4. 返回 start_point
    left_waypoints.append(
        tcp_world_to_ee_pose(left_start_world, left_ee_orient, LEFT_BASE_OFFSET)
    )
    right_waypoints.append(
        tcp_world_to_ee_pose(right_start_world, right_ee_orient, RIGHT_BASE_OFFSET)
    )

    # 5. 返回 home
    left_waypoints.append(
        tcp_world_to_ee_pose(left_tcp_world, left_ee_orient, LEFT_BASE_OFFSET)
    )
    right_waypoints.append(
        tcp_world_to_ee_pose(right_tcp_world, right_ee_orient, RIGHT_BASE_OFFSET)
    )

    left_path = CartesianPath([left_base], [left_tip], [left_waypoints])
    right_path = CartesianPath([right_base], [right_tip], [right_waypoints])

    # 收集 TCP 目标轨迹点 (仅用于调试/可视化)
    left_tcp_traj = (
        [left_tcp_world]
        + [left_start_world]
        + left_circle_pts[1:]
        + [left_start_world]
        + [left_tcp_world]
    )
    right_tcp_traj = (
        [right_tcp_world]
        + [right_start_world]
        + right_circle_pts[1:]
        + [right_start_world]
        + [right_tcp_world]
    )

    print(f"  左臂路径点数: {len(left_waypoints)} (home→start→circle→start→home)")
    print(f"  右臂路径点数: {len(right_waypoints)} (home→start→circle→start→home)")

    return (
        left_path, right_path,
        left_tcp_traj, right_tcp_traj,
        left_start_world, right_start_world,
        left_tcp_world, right_tcp_world,
    )


def main():
    print("=" * 70)
    print("Galexea 双臂追踪同一空间轨迹 Demo")
    print("  场景: 两臂各在自己一侧 home 位置执行 YZ 平面圆形轨迹，")
    print("        面对面画圆，保持安全间距不碰撞")
    print("=" * 70)

    # ========== 1. 加载场景 ==========
    print("\n[1] 加载 Galexea 双臂场景...")
    left_scene, left_md = build_scene_and_model("galexea_left")
    right_scene, right_md = build_scene_and_model("galexea_right")
    print(f"  左臂: {left_md.urdf_path}")
    print(f"  右臂: {right_md.urdf_path}")

    # ========== 2. 设置面对面初始配置 ==========
    # joint1 = -1.57 / 1.57 使 EE RPY = (0,0,-1.57) / (0,0,1.57)
    # X轴分别指向 -Y / +Y，两臂面对面
    print("\n[2] 设置初始关节配置（两臂面对面，EE RPY 验证）...")
    left_q_full = np.array([
        -1.57,          # left_arm_joint1: -90° → EE X轴指向 -Y
        1.0,            # left_arm_joint2: [0, 3.14]
        -1.0,           # left_arm_joint3: [-3.32, 0]
        0.0,            # left_arm_joint4: [-1.57, 1.57]
        0.0,            # left_arm_joint5
        0.0,            # left_arm_joint6
        0.02,           # left_gripper_finger_joint1
        -0.02,          # left_gripper_finger_joint2
    ])
    right_q_full = np.array([
        1.57,           # right_arm_joint1: +90° → EE X轴指向 +Y
        1.0,            # right_arm_joint2
        -1.0,           # right_arm_joint3
        0.0,            # right_arm_joint4
        0.0,            # right_arm_joint5
        0.0,            # right_arm_joint6
        0.02,           # right_gripper_finger_joint1
        -0.02,          # right_gripper_finger_joint2
    ])

    left_scene.setJointPositions(left_q_full)
    right_scene.setJointPositions(right_q_full)

    # 验证 EE 朝向
    left_tip = left_md.ee_names[0]
    left_base = left_md.base_link
    right_tip = right_md.ee_names[0]
    right_base = right_md.base_link

    left_ee_pose = left_scene.forwardKinematics(left_q_full, left_tip, left_base)
    right_ee_pose = right_scene.forwardKinematics(right_q_full, right_tip, right_base)

    l_r, l_p, l_y = get_ee_rpy(left_ee_pose[:3, :3])
    r_r, r_p, r_y = get_ee_rpy(right_ee_pose[:3, :3])

    print(f"  左臂关节: {left_q_full.round(4)}")
    print(f"  左臂 EE RPY: ({l_r:.4f}, {l_p:.4f}, {l_y:.4f})  (期望: 0, 0, -1.57)")
    print(f"  左臂 EE X轴: {left_ee_pose[:3, 0].round(4)}  (期望: 0, -1, 0)")
    print(f"  右臂关节: {right_q_full.round(4)}")
    print(f"  右臂 EE RPY: ({r_r:.4f}, {r_p:.4f}, {r_y:.4f})  (期望: 0, 0, 1.57)")
    print(f"  右臂 EE X轴: {right_ee_pose[:3, 0].round(4)}  (期望: 0, 1, 0)")

    left_tcp = compute_tcp_pose(left_scene, left_q_full, left_tip, left_base)
    right_tcp = compute_tcp_pose(right_scene, right_q_full, right_tip, right_base)
    print(f"  左臂 TCP (base frame): {left_tcp[:3, 3].round(4)}")
    print(f"  右臂 TCP (base frame): {right_tcp[:3, 3].round(4)}")

    # ========== 3. 构建共享轨迹路径 ==========
    print("\n[3] 构建双臂共享轨迹路径...")
    circle_radius = 0.02
    (
        left_path, right_path,
        left_tcp_traj, right_tcp_traj,
        left_start_world, right_start_world,
        left_tcp_world, right_tcp_world,
    ) = build_shared_trajectory_paths(
        left_scene, left_md,
        right_scene, right_md,
        left_q_full, right_q_full,
        circle_radius=circle_radius,
        num_circle_points=12,
    )

    # ========== 4. TimeOptimal 规划 ==========
    print("\n" + "=" * 70)
    print("[4] TimeOptimal 规划")
    print("=" * 70)

    left_q_start = JointConfiguration()
    left_q_start.positions = left_q_full.copy()
    right_q_start = JointConfiguration()
    right_q_start.positions = right_q_full.copy()

    left_planner = create_default_planner(left_scene, left_md)
    left_traj = plan_and_report(left_planner, left_path, left_q_start, "左臂(TimeOptimal)")

    right_planner = create_default_planner(right_scene, right_md)
    right_traj = plan_and_report(right_planner, right_path, right_q_start, "右臂(TimeOptimal)")

    if left_traj is None or right_traj is None:
        print("\n规划失败，退出。")
        sys.exit(1)

    # ========== 5. 规划后验证 + TCP 实际轨迹计算 ==========
    print("\n" + "=" * 70)
    print("[5] 规划后验证：TCP (gripper_link + 8cm) 追踪精度")
    print("=" * 70)

    # --- 计算全轨迹 TCP 实际位置（用于验证和可视化） ---
    print(f"\n  计算全轨迹 TCP 实际位置 (左臂 {len(left_traj.positions)} 点, 右臂 {len(right_traj.positions)} 点)...")
    left_tcp_actual = []
    right_tcp_actual = []
    left_ee_actual_rpy = []
    right_ee_actual_rpy = []

    for i in range(len(left_traj.positions)):
        lq = left_scene.toFullJointPositions(left_md.default_joint_group, left_traj.positions[i])
        left_scene.setJointPositions(lq)
        l_ee = left_scene.forwardKinematics(lq, left_tip, left_base)
        l_tcp = compute_tcp_pose(left_scene, lq, left_tip, left_base)
        left_tcp_actual.append(l_tcp[:3, 3].copy())
        l_r, l_p, l_y = get_ee_rpy(l_ee[:3, :3])
        left_ee_actual_rpy.append([l_r, l_p, l_y])

    for i in range(len(right_traj.positions)):
        rq = right_scene.toFullJointPositions(right_md.default_joint_group, right_traj.positions[i])
        right_scene.setJointPositions(rq)
        r_ee = right_scene.forwardKinematics(rq, right_tip, right_base)
        r_tcp = compute_tcp_pose(right_scene, rq, right_tip, right_base)
        right_tcp_actual.append(r_tcp[:3, 3].copy())
        r_r, r_p, r_y = get_ee_rpy(r_ee[:3, :3])
        right_ee_actual_rpy.append([r_r, r_p, r_y])

    left_tcp_actual = np.array(left_tcp_actual)
    right_tcp_actual = np.array(right_tcp_actual)
    left_ee_actual_rpy = np.array(left_ee_actual_rpy)
    right_ee_actual_rpy = np.array(right_ee_actual_rpy)

    # --- 5a. 起点 (home) 验证 ---
    print(f"\n  --- 起点 (home TCP) 验证 ---")
    left_home_target = left_tcp_world
    left_home_actual = left_tcp_actual[0]
    right_home_target = right_tcp_world
    right_home_actual = right_tcp_actual[0] + np.array(RIGHT_BASE_OFFSET)

    l_start_err = np.linalg.norm(left_home_actual - left_home_target) * 1000
    r_start_err = np.linalg.norm(right_home_actual - right_home_target) * 1000

    l_r, l_p, l_y = left_ee_actual_rpy[0]
    r_r, r_p, r_y = right_ee_actual_rpy[0]

    print(f"    左臂 EE RPY: ({l_r:.4f}, {l_p:.4f}, {l_y:.4f}) (期望: 0, 0, -1.57)")
    print(f"    左臂 TCP 目标: {left_home_target.round(4)}, 实际: {left_home_actual.round(4)}")
    print(f"    左臂起点误差: {l_start_err:.3f} mm")
    print(f"    右臂 EE RPY: ({r_r:.4f}, {r_p:.4f}, {r_y:.4f}) (期望: 0, 0, 1.57)")
    print(f"    右臂 TCP 目标: {right_home_target.round(4)}, 实际: {right_home_actual.round(4)}")
    print(f"    右臂起点误差: {r_start_err:.3f} mm")

    # --- 5b. 终点 (home) 验证 ---
    print(f"\n  --- 终点 (home TCP) 验证 ---")
    left_end_err = np.linalg.norm(left_tcp_actual[-1] - left_home_target) * 1000
    right_end_actual = right_tcp_actual[-1] + np.array(RIGHT_BASE_OFFSET)
    right_end_err = np.linalg.norm(right_end_actual - right_home_target) * 1000
    l_r, l_p, l_y = left_ee_actual_rpy[-1]
    r_r, r_p, r_y = right_ee_actual_rpy[-1]
    print(f"    左臂 EE RPY: ({l_r:.4f}, {l_p:.4f}, {l_y:.4f})")
    print(f"    左臂终点误差: {left_end_err:.3f} mm")
    print(f"    右臂 EE RPY: ({r_r:.4f}, {r_p:.4f}, {r_y:.4f})")
    print(f"    右臂终点误差: {right_end_err:.3f} mm")

    # --- 5c. 运动段验证 ---
    print(f"\n  --- 运动段验证 ---")
    circle_center_left = left_tcp_world
    circle_center_right = right_tcp_world
    right_tcp_actual_world = right_tcp_actual + np.array(RIGHT_BASE_OFFSET)
    # 检查1: 所有TCP点是否在YZ平面 (X ≈ home_X)
    left_max_x_dev = np.max(np.abs(left_tcp_actual[:, 0] - circle_center_left[0])) * 1000
    right_max_x_dev = np.max(np.abs(right_tcp_actual_world[:, 0] - circle_center_right[0])) * 1000

    # 检查2: 圆段 (排除home和start) 半径是否≈circle_radius
    # 圆段: 距离home > 0.005m 且非start点的中间点
    left_r_yz = np.sqrt(np.sum((left_tcp_actual[:, 1:] - circle_center_left[1:])**2, axis=1))
    right_r_yz = np.sqrt(np.sum((right_tcp_actual_world[:, 1:] - circle_center_right[1:])**2, axis=1))
    circle_mask_left = (left_r_yz > 0.015) & (left_r_yz < 0.025)
    circle_mask_right = (right_r_yz > 0.015) & (right_r_yz < 0.025)

    if np.sum(circle_mask_left) > 0:
        left_circle_r_err = np.max(np.abs(left_r_yz[circle_mask_left] - circle_radius)) * 1000
    else:
        left_circle_r_err = 0
    if np.sum(circle_mask_right) > 0:
        right_circle_r_err = np.max(np.abs(right_r_yz[circle_mask_right] - circle_radius)) * 1000
    else:
        right_circle_r_err = 0

    print(f"    左臂 TCP X偏差 (YZ平面内, mm): {left_max_x_dev:.4f}")
    print(f"    左臂 圆段半径偏差 (mm): {left_circle_r_err:.4f} ({np.sum(circle_mask_left)} 点)")
    print(f"    右臂 TCP X偏差 (YZ平面内, mm): {right_max_x_dev:.4f}")
    print(f"    右臂 圆段半径偏差 (mm): {right_circle_r_err:.4f} ({np.sum(circle_mask_right)} 点)")

    # --- 5d. EE 朝向全轨迹偏差 ---
    print(f"\n  --- EE 朝向全轨迹偏差 (rad) ---")
    left_rpy_err = np.abs(left_ee_actual_rpy - np.array([0.0, 0.0, -1.57]))
    right_rpy_err = np.abs(right_ee_actual_rpy - np.array([0.0, 0.0, 1.57]))
    print(f"    左臂 RPY 最大偏差: ({np.max(left_rpy_err[:,0]):.6f}, {np.max(left_rpy_err[:,1]):.6f}, {np.max(left_rpy_err[:,2]):.6f})")
    print(f"    右臂 RPY 最大偏差: ({np.max(right_rpy_err[:,0]):.6f}, {np.max(right_rpy_err[:,1]):.6f}, {np.max(right_rpy_err[:,2]):.6f})")

    # ========== 6. 结果汇总 ==========
    print("\n" + "=" * 70)
    print("[6] 规划结果汇总")
    print("=" * 70)
    print(f"  左臂时长: {left_traj.times[-1]:.3f} s | 点数: {len(left_traj.times)}")
    print(f"  右臂时长: {right_traj.times[-1]:.3f} s | 点数: {len(right_traj.times)}")

    # ========== 7. Viser 可视化 ==========
    print("\n" + "=" * 70)
    print("[7] Viser 可视化：EE 实际路径 + TCP 目标 vs 实际")
    print("=" * 70)

    viz, pin_model, combined_q, left_joint_indices, right_joint_indices = \
        setup_combined_visualizer(left_q_full, right_q_full)

    # --- 7a. EE 实际轨迹 (gripper_link 的运动路径) ---
    visualizeJointTrajectory(
        viz, left_scene, left_traj,
        [left_tip],
        color=(100, 150, 255),
        name="/left_ee_actual",
    )
    visualizeJointTrajectory(
        viz, right_scene, right_traj,
        [right_tip],
        color=(255, 150, 100),
        name="/right_ee_actual",
    )

    # --- 7b. TCP 目标路径 (绿色) ---
    left_tcp_target_world = np.array(left_tcp_traj)
    right_tcp_target_world = np.array([p + np.array(RIGHT_BASE_OFFSET) for p in right_tcp_traj])

    visualizePositionTrace(
        viz, left_tcp_target_world,
        trace_name="/left_tcp_target", waypoint_root="/left_tcp_target_wp",
        trace_color=(40, 200, 40), waypoint_color=(40, 200, 40),
        line_width=4.0, waypoint_radius=0.003, draw_waypoints=True,
    )
    visualizePositionTrace(
        viz, right_tcp_target_world,
        trace_name="/right_tcp_target", waypoint_root="/right_tcp_target_wp",
        trace_color=(40, 200, 40), waypoint_color=(40, 200, 40),
        line_width=4.0, waypoint_radius=0.003, draw_waypoints=True,
    )

    # --- 7c. TCP 实际路径 (红色) ---
    left_tcp_actual_world = left_tcp_actual.copy()
    right_tcp_actual_world = right_tcp_actual + np.array(RIGHT_BASE_OFFSET)

    visualizePositionTrace(
        viz, left_tcp_actual_world,
        trace_name="/left_tcp_actual", waypoint_root="/left_tcp_actual_wp",
        trace_color=(220, 40, 40), waypoint_color=(220, 40, 40),
        line_width=2.0, waypoint_radius=0.002, draw_waypoints=False,
    )
    visualizePositionTrace(
        viz, right_tcp_actual_world,
        trace_name="/right_tcp_actual", waypoint_root="/right_tcp_actual_wp",
        trace_color=(220, 40, 40), waypoint_color=(220, 40, 40),
        line_width=2.0, waypoint_radius=0.002, draw_waypoints=False,
    )

    # --- 7d. Home / Start 点标记 ---
    # Home = TCP 在 home 位置
    # Start = TCP 在 start_point 位置（圆上第一个点）
    for label, pos, color, radius in [
        ("left_home", left_tcp_world, (255, 200, 0), 0.008),
        ("right_home", np.array(right_tcp_world) + np.array(RIGHT_BASE_OFFSET), (255, 200, 0), 0.008),
        ("left_start", left_start_world, (255, 140, 0), 0.006),
        ("right_start", np.array(right_start_world) + np.array(RIGHT_BASE_OFFSET), (255, 140, 0), 0.006),
    ]:
        viz.viewer.scene.add_icosphere(
            f"/{label}", radius=radius, color=color,
            position=pos,
        )

    print(f"    绿色: TCP 目标路径 (带路径点标记)")
    print(f"    红色: TCP 实际追踪轨迹")
    print(f"    蓝/橙色: EE (gripper_link) 实际运动路径")
    print(f"    黄色球: home TCP 位置")
    print(f"    橙色球: start_point TCP 位置")

    # ========== 8. 同步轨迹播放 ==========
    print("\n[8] 同步轨迹播放（Ctrl+C 退出）...")
    left_duration = left_traj.times[-1]
    right_duration = right_traj.times[-1]
    max_duration = max(left_duration, right_duration)
    dt = 0.01

    try:
        while True:
            t = 0.0
            while t <= max_duration:
                combined_q = combined_q.copy()

                lidx = min(int(t / dt), len(left_traj.positions) - 1)
                lpos = left_traj.positions[lidx]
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

                ridx = min(int(t / dt), len(right_traj.positions) - 1)
                rpos = right_traj.positions[ridx]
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

    # ========== 9. 绘制关节轨迹图 ==========
    print("\n[9] 绘制关节轨迹图...")
    try:
        import matplotlib.pyplot as plt

        if left_traj:
            plotJointTrajectory(
                left_traj, left_scene,
                group_name=left_md.default_joint_group,
                title="左臂 TimeOptimal - 共享轨迹",
                positions=True, velocities=True,
            )
        if right_traj:
            plotJointTrajectory(
                right_traj, right_scene,
                group_name=right_md.default_joint_group,
                title="右臂 TimeOptimal - 共享轨迹",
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