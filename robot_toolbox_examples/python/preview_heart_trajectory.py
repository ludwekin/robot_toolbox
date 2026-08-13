#!/usr/bin/env python3
"""
离线预览导出的爱心轨迹，纯本地、不下发任何命令。

输出：
  1. 6 关节位置 × 时间曲线（含限位对比）
  2. 末端 XYZ 笛卡尔轨迹（桌面/墙面位置标记）
  3. 各段关节接近限值的警告

用法：
  pixi run python preview_heart_trajectory.py heart_traj.npz
"""

import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

import tyro
import xacro
import pinocchio as pin

try:
    import coal
except ModuleNotFoundError:
    import hppfcl as coal

from common import get_model_data, ASSETS_DIR
from robot_toolbox.core import Scene
from robot_toolbox.example_models import get_package_share_dir
import my_heart_drawing as M


# 左臂 6 关节的 URDF 限位（弧度）——从 URDF <limit> 节取
JOINT_LIMITS = {
    "left_arm_joint1": (-2.8798, 2.8798),
    "left_arm_joint2": (0.0, 3.1416),
    "left_arm_joint3": (-3.3161, 0.0),
    "left_arm_joint4": (-1.5708, 1.5708),
    "left_arm_joint5": (-1.5708, 1.5708),
    "left_arm_joint6": (-2.8798, 2.8798),
}

TABLE_Z = 0.0       # 桌面顶面 z（世界系）
FINGER_REACH = 0.06  # gripper 手指尖在 tooltip 下方约 6cm
WALL_X = 0.24        # 立面爱心 x 坐标


def build_scene() -> Scene:
    md = get_model_data()["galexea_left"]
    urdf_dir = str(ASSETS_DIR / "galexea_left_arm_description" / "urdf")
    pkg = [get_package_share_dir(), urdf_dir, str(ASSETS_DIR), str(ASSETS_DIR / "galexea_left_arm_description")]
    urdf_xml = M.add_adapter_plate(
        xacro.process_file(md.urdf_path).toxml(), 0.01, 0.14, 0.10
    )
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    scene = Scene(
        "preview", urdf=urdf_xml, srdf=srdf_xml,
        package_paths=pkg, yaml_config_path=md.yaml_config_path,
    )
    return scene


def main(npz: str, plot: bool = True):
    """预览导出的爱心轨迹。

    Args:
        npz: export_heart_trajectory.py 输出的 .npz 文件。
        plot: 是否弹 matplotlib 窗口（Agg 后端存 PNG）。
    """
    data = np.load(npz)
    positions = data["positions"]     # (N, 6)
    dt = float(data["dt"])
    joint_names = list(data["joint_names"])
    N = len(positions)

    print(f"轨迹: {N} 点  dt={dt}s  时长={N*dt:.2f}s  关节: {joint_names}")

    # --- 1. 关节限值检查 ---
    print("\n=== 关节限值检查 ===")
    limits_ok = True
    for j, name in enumerate(joint_names):
        lo, hi = JOINT_LIMITS.get(name, (-999, 999))
        qj = positions[:, j]
        eps = 0.002  # 浮点容差
        lo_viol = np.min(qj) < lo - eps
        hi_viol = np.max(qj) > hi + eps
        near_lo = 100 * (np.min(qj) - lo) / (hi - lo) if hi > lo else 50
        near_hi = 100 * (np.max(qj) - lo) / (hi - lo) if hi > lo else 50
        status = "OK"
        if lo_viol or hi_viol:
            status = "!! 越限"
            limits_ok = False
        elif near_hi > 98 or near_lo < 2:
            status = f"⚠ 近限 [{np.min(qj):.2f}, {np.max(qj):.2f}] vs [{lo:.2f}, {hi:.2f}]"
        print(f"  {name:20s}: [{np.min(qj):.3f}, {np.max(qj):.3f}]  limit [{lo:.2f}, {hi:.2f}]  {status}")
    if limits_ok:
        print("  全部在限位内。")

    # --- 2. 关节位置曲线 ---
    time = np.arange(N) * dt
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    ax = axes[0]
    for j, name in enumerate(joint_names):
        ax.plot(time, positions[:, j], label=name, linewidth=0.8)
    ax.set_ylabel("Joint position (rad)")
    ax.set_title("6-Joint Trajectory Preview")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- 3. 末端笛卡尔路径 ---
    print("\n=== 笛卡尔预览 ===")
    scene = build_scene()
    md = get_model_data()["galexea_left"]
    group = md.default_joint_group
    tip = md.ee_names[0]
    qi = scene.getJointGroupInfo(group).q_indices
    # 取每第 step 点算 FK（太多会慢）
    step = max(1, N // 500)
    idxs = list(range(0, N, step)) + [N - 1]
    xyz = np.zeros((len(idxs), 3))
    q_full = np.zeros(len(scene.getCurrentJointPositions()))
    for k, i in enumerate(idxs):
        q_full[qi] = positions[i]
        xyz[k] = scene.forwardKinematics(q_full, tip)[:3, 3]

    z_min = np.min(xyz[:, 2])
    z_max = np.max(xyz[:, 2])
    print(f"  末端 z: min={z_min:.3f} max={z_max:.3f}  桌面顶 z={TABLE_Z}")
    print(f"  手指尖 z≈{z_min - FINGER_REACH:.3f}  距桌面 {z_min - FINGER_REACH - TABLE_Z:.3f} m")
    if z_min - FINGER_REACH < TABLE_Z:
        print("  ⚠ 手指尖可能低于桌面！")
    else:
        print(f"  ✓ 安全，手指尖距桌面 {z_min - FINGER_REACH - TABLE_Z:.3f} m")

    # 笛卡尔 3-view：XZ / YZ / XY
    ax_xz = axes[1]
    ax_xz.plot(xyz[:, 0], xyz[:, 2], linewidth=0.5, color="red", alpha=0.8)
    ax_xz.axhline(TABLE_Z, color="peru", linewidth=2, linestyle="--", label=f"桌面 z={TABLE_Z}")
    ax_xz.axhline(z_min - FINGER_REACH, color="orange", linewidth=1, linestyle=":", label="手指尖最低")
    ax_xz.axvline(WALL_X, color="steelblue", linewidth=2, linestyle="--", label=f"墙面 x={WALL_X}")
    ax_xz.set_xlabel("X (m)")
    ax_xz.set_ylabel("Z (m)")
    ax_xz.set_title("End-effector Cartesian Path — XZ view")
    ax_xz.legend(fontsize=7)
    ax_xz.grid(True, alpha=0.3)
    ax_xz.set_aspect("equal")

    fig.tight_layout()
    out_png = npz.replace(".npz", "_preview.png")
    fig.savefig(out_png, dpi=150)
    print(f"\n图表已保存: {out_png}")
    plt.close(fig)

    # --- 4. 分段速度汇总 ---
    vel = np.zeros_like(positions)
    vel[:-1] = (positions[1:] - positions[:-1]) / dt
    print(f"\n峰值关节速度: {float(np.max(np.abs(vel))):.3f} rad/s")
    print(f"平均关节速度: {float(np.mean(np.abs(vel))):.3f} rad/s")

    print("\n预览完成。检查以上数值无误后再下发。")


if __name__ == "__main__":
    tyro.cli(main)
