#!/usr/bin/env python3
"""
播放离线规划好的爱心轨迹，下发左臂执行。

协议（厂家 relaxed_ik 范式——稠密 100Hz 流式）：
  每帧同时发 position + velocity（有限差分），臂按 velocity 前馈跟踪 position 流。
  velocity 永不为 0（floor 到安全下限），不触发 0=全速。

注：open_box 范式（先设 cap、再只发 position）适合稀疏路点，100Hz 稠密流式
只能用 relaxed_ik 范式——否则臂跟不上每 10ms 的目标步长。

安全：
  - 开播前从反馈读当前关节角，与轨迹第一点比对（漂了中止）
  - velocity 永不为 0（≥ 0.02 rad/s）
  - Ctrl+C 停止发送，臂停在最后位置

想降速：重新用更小的 --velocity-scale 导出（例如 0.15），不要用 --vel-limit 压。

用法（ROS2 环境）：
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=1
  python3 play_heart_trajectory.py heart_traj.npz
"""

import argparse
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


FEEDBACK_TOPIC = "/hdas/feedback_arm_left"
COMMAND_TOPIC = "/motion_target/target_joint_state_arm_left"
ALIGN_TOLERANCE = 0.15  # rad，允许微小漂移（>0.15≈8°才认为被挪过）
VEL_FLOOR = 0.02        # rad/s，velocity 永不低过此值


class TrajectoryPlayer(Node):
    def __init__(self, positions: np.ndarray, velocities: np.ndarray, dt: float):
        super().__init__("heart_player")
        self.pub = self.create_publisher(JointState, COMMAND_TOPIC, 10)
        self.positions = positions    # (N, 6)
        self.velocities = velocities  # (N, 6)
        self.dt = dt
        self.current_pos = None
        self.sub = self.create_subscription(
            JointState, FEEDBACK_TOPIC, self._feedback_cb, 10
        )

    def _feedback_cb(self, msg: JointState):
        if len(msg.position) >= 6:
            self.current_pos = list(msg.position[:6])

    def wait_for_feedback(self, timeout: float = 5.0) -> list:
        self.get_logger().info("等待当前关节状态 ...")
        start = time.time()
        while self.current_pos is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - start > timeout:
                raise RuntimeError(f"超时：未能从 {FEEDBACK_TOPIC} 读到关节状态")
        return self.current_pos

    def send_target(self, pos: np.ndarray, vel: np.ndarray):
        """每帧同时发 position + velocity（floor 防零）。"""
        msg = JointState()
        msg.position = [float(p) for p in pos]
        # 绝对值 floor：避免 0=全速，同时保留方向
        v = np.array(vel, dtype=float)
        mask = np.abs(v) < VEL_FLOOR
        v[mask] = np.sign(v[mask]) * VEL_FLOOR  # 不改变符号，仅抬到下限
        v[np.abs(v) < 1e-9] = VEL_FLOOR          # 纯零的抬到正
        msg.velocity = [float(x) for x in v]
        self.pub.publish(msg)

    def verify_alignment(self, current: list):
        first = self.positions[0]
        err = np.max(np.abs(np.array(current) - first))
        self.get_logger().info(
            f"起点校验: 当前={np.round(current,4)}  轨迹首点={np.round(first,4)}  偏差={err:.4f} rad"
        )
        if err > ALIGN_TOLERANCE:
            raise RuntimeError(
                f"起点偏差 {err:.3f} rad 超过容忍 {ALIGN_TOLERANCE} rad！\n"
                "请检查：1) 臂是否被挪过 2) 导出时 current_q 是否填对 3) 重新导出"
            )

    def play(self):
        cur = self.wait_for_feedback()
        self.verify_alignment(cur)

        total = len(self.positions)
        self.get_logger().info(
            f"\n{'='*50}\n  开始播放轨迹（relaxed_ik 范式: pos+vel 流式）\n"
            f"  采样点: {total}  时长: {total*self.dt:.1f}s  dt: {self.dt}s\n"
            f"  急停: Ctrl+C\n{'='*50}"
        )

        next_log = 0.0
        for i in range(total):
            t_start = time.perf_counter()
            self.send_target(self.positions[i], self.velocities[i])
            if i / max(total - 1, 1) >= next_log:
                self.get_logger().info(f"  进度 {i}/{total} ({100*i/(total-1):.0f}%)")
                next_log += 0.1
            elapsed = time.perf_counter() - t_start
            time.sleep(max(0.0, self.dt - elapsed))

        self.get_logger().info("播放完成。")


def main():
    parser = argparse.ArgumentParser(
        description="下发爱心轨迹到左臂（relaxed_ik 范式：position+velocity 流式）"
    )
    parser.add_argument("npz", help="export_heart_trajectory.py 输出的 npz 文件")
    parser.add_argument("--dry-run", action="store_true",
                        help="只校验不下发：检查起点对齐、打印首尾帧、检查步长，不 pub")
    args = parser.parse_args()

    data = np.load(args.npz)
    positions = data["positions"]     # (N, 6)
    velocities = data["velocities"]   # (N, 6)
    dt = float(data["dt"])
    peak_v = float(data["peak_velocity"])
    joint_names = list(data["joint_names"])

    max_v = float(np.max(np.abs(velocities)))
    print(
        f"轨迹信息: {len(positions)} 点  dt={dt}s  时长={len(positions)*dt:.1f}s\n"
        f"关节: {joint_names}\n"
        f"峰值速度: {peak_v:.3f} rad/s  下发 velocity floor: {VEL_FLOOR} rad/s\n"
        f"模式: {'DRY-RUN (不下发)' if args.dry_run else 'REAL (将下发)'}"
    )
    if max_v > 5.0:
        print(f"⚠ 异常高速 {max_v:.1f} rad/s！中止。")
        return 1

    if args.dry_run:
        return dry_run(positions, velocities, dt, joint_names)

    rclpy.init()
    player = TrajectoryPlayer(positions, velocities, dt)
    try:
        player.play()
    except KeyboardInterrupt:
        player.get_logger().info("急停——已停止下发。臂应保持最后位姿。")
    except RuntimeError as e:
        player.get_logger().error(str(e))
        return 1
    finally:
        player.destroy_node()
        rclpy.shutdown()
    return 0


def dry_run(positions, velocities, dt, joint_names):
    """离线校验：读反馈→比对起点→打印首尾帧→检查步长→不 pub。"""
    import rclpy
    rclpy.init()
    node = None
    try:
        node = rclpy.create_node("heart_dry_run")
        sub = node.create_subscription(
            JointState, FEEDBACK_TOPIC,
            lambda msg: setattr(node, "_fb", msg), 10
        )
        node.get_logger().info("等待当前关节状态 ...")
        start = time.time()
        while not hasattr(node, "_fb") and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.time() - start > 5.0:
                print("超时：未能从反馈读到关节状态（臂没开机？）")
                return 1
        fb = node._fb
        cur = list(fb.position[:6]) if len(fb.position) >= 6 else None
        if cur is None:
            print("反馈关节数不足")
            return 1
        first = positions[0]
        err = np.max(np.abs(np.array(cur) - first))
        print(f"\n起点校验: 当前={np.round(cur,4)}  轨迹首点={np.round(first,4)}  偏差={err:.4f} rad")
        if err > ALIGN_TOLERANCE:
            print(f"⚠ 偏差 {err:.3f} > {ALIGN_TOLERANCE} rad！请重新导出。")
            return 1
        print("✓ 起点对齐 OK\n")

        # 首帧
        print("=== 前 5 帧 ===")
        for i in range(min(5, len(positions))):
            print(f"  [{i:4d}] pos={np.round(positions[i],4)}  vel={np.round(velocities[i],4)}")
        # 尾帧
        print(f"...  ({len(positions)} 帧) ...")
        print("=== 末 5 帧 ===")
        for i in range(max(0, len(positions)-5), len(positions)):
            print(f"  [{i:4d}] pos={np.round(positions[i],4)}  vel={np.round(velocities[i],4)}")

        # 步长检查：异常大步长
        steps = np.abs(np.diff(positions, axis=0))
        max_step = np.max(steps)
        print(f"\n步长(per {dt}s): max={max_step:.4f} rad  (±{max_step/dt:.1f} rad/s)")
        if max_step > 0.5:
            print("⚠ 有步长 >0.5 rad，可能跳变！")
        else:
            print("✓ 步长正常")

        # 速度 floor 确认
        zero_vels = np.sum(np.max(np.abs(velocities), axis=1) < VEL_FLOOR * 0.5)
        print(f"速度 < {VEL_FLOOR*0.5:.2f} 的帧: {zero_vels}/{len(positions)}（已 floor 到 {VEL_FLOOR}）")

        print("\nDRY-RUN 通过 ✓  可放心下发。")
        return 0
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
