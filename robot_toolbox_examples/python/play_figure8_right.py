#!/usr/bin/env python3
"""
把离线规划好的 8 字轨迹用 **MIT 控制**范式流式下发到 galexea_right。

MIT 控制语义（与厂家 relaxed_ik 流式一致）：
    τ = kp·(q_des − q) + kd·(dq_des − dq) + τ_ff
每帧同时下发 q_des(position) + dq_des(velocity 前馈，由位置有限差分得到)。
kp/kd 在机械臂侧已配置，本节点只负责"喂"轨迹；velocity 永不取 0（floor），
避免 0=全速的陷阱。

安全：
  - 开播前从反馈读当前关节角，与轨迹首点比对（漂多了中止）
  - 逐帧发 position+velocity，Ctrl+C 停发，臂停在最后位置

用法（ROS2 环境）：
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=1
  python3 play_figure8_right.py figure8_right.npz            # 真机下发
  python3 play_figure8_right.py figure8_right.npz --dry-run  # 只校验不下发
"""
import argparse
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

FEEDBACK_TOPIC = "/hdas/feedback_arm_right"
COMMAND_TOPIC = "/motion_target/target_joint_state_arm_right"
ALIGN_TOLERANCE = 0.15  # rad，>≈8° 才认为臂被挪过
VEL_FLOOR = 0.02        # rad/s，velocity 永不低于此值


class Figure8Player(Node):
    def __init__(self, positions: np.ndarray, velocities: np.ndarray, dt: float):
        super().__init__("figure8_player_right")
        self.pub = self.create_publisher(JointState, COMMAND_TOPIC, 10)
        self.positions = positions
        self.velocities = velocities
        self.dt = dt
        self.current_pos = None
        self.sub = self.create_subscription(
            JointState, FEEDBACK_TOPIC, self._feedback_cb, 10
        )

    def _feedback_cb(self, msg: JointState):
        if len(msg.position) >= 6:
            self.current_pos = list(msg.position[:6])

    def wait_for_feedback(self, timeout: float = 5.0):
        self.get_logger().info("等待当前右臂关节状态 ...")
        start = time.time()
        while self.current_pos is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - start > timeout:
                raise RuntimeError(f"超时：未能从 {FEEDBACK_TOPIC} 读到关节状态")
        return self.current_pos

    def send_target(self, pos: np.ndarray, vel: np.ndarray):
        """每帧发 position + velocity（MIT 前馈），velocity 绝对值 floor 防零。"""
        msg = JointState()
        msg.position = [float(p) for p in pos]
        v = np.array(vel, dtype=float)
        mask = np.abs(v) < VEL_FLOOR
        v[mask] = np.sign(v[mask]) * VEL_FLOOR
        v[np.abs(v) < 1e-9] = VEL_FLOOR
        msg.velocity = [float(x) for x in v]
        self.pub.publish(msg)

    def verify_alignment(self, current):
        first = self.positions[0]
        err = float(np.max(np.abs(np.array(current) - first)))
        self.get_logger().info(
            f"起点校验: 当前={np.round(current,4)}  首点={np.round(first,4)}  偏差={err:.4f} rad"
        )
        if err > ALIGN_TOLERANCE:
            raise RuntimeError(
                f"起点偏差 {err:.3f} rad > {ALIGN_TOLERANCE} rad！\n"
                "请检查：1) 臂是否被挪过 2) 导出时 current-q 是否填对 3) 重新导出"
            )

    def play(self):
        cur = self.wait_for_feedback()
        self.verify_alignment(cur)
        total = len(self.positions)
        self.get_logger().info(
            f"\n{'='*50}\n  开始播放 8 字（MIT 流式: pos+vel）\n"
            f"  采样点: {total}  时长: {total*self.dt:.1f}s  dt: {self.dt}s\n"
            f"  急停: Ctrl+C\n{'='*50}"
        )
        next_log = 0.0
        for i in range(total):
            ts = time.perf_counter()
            self.send_target(self.positions[i], self.velocities[i])
            if i / max(total - 1, 1) >= next_log:
                self.get_logger().info(f"  进度 {i}/{total} ({100*i/(total-1):.0f}%)")
                next_log += 0.1
            time.sleep(max(0.0, self.dt - (time.perf_counter() - ts)))
        self.get_logger().info("播放完成。")


def dry_run(positions, velocities, dt):
    """离线校验：读反馈→比对起点→打印首尾帧→检查步长，不 pub。"""
    rclpy.init()
    node = None
    try:
        node = rclpy.create_node("figure8_dry_run_right")
        node.create_subscription(
            JointState, FEEDBACK_TOPIC, lambda msg: setattr(node, "_fb", msg), 10
        )
        node.get_logger().info("等待当前右臂关节状态 ...")
        start = time.time()
        while not hasattr(node, "_fb") and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.time() - start > 5.0:
                print("超时：未能读到反馈（臂没开机？）")
                return 1
        cur = list(node._fb.position[:6])
        first = positions[0]
        err = float(np.max(np.abs(np.array(cur) - first)))
        print(f"\n起点校验: 当前={np.round(cur,4)}  首点={np.round(first,4)}  偏差={err:.4f} rad")
        if err > ALIGN_TOLERANCE:
            print(f"⚠ 偏差 {err:.3f} > {ALIGN_TOLERANCE} rad！请重新导出。")
            return 1
        print("✓ 起点对齐 OK\n")
        print("=== 前 3 帧 ===")
        for i in range(min(3, len(positions))):
            print(f"  [{i}] pos={np.round(positions[i],4)}  vel={np.round(velocities[i],4)}")
        steps = np.abs(np.diff(positions, axis=0))
        max_step = float(np.max(steps))
        print(f"\n步长(per {dt}s): max={max_step:.4f} rad (±{max_step/dt:.1f} rad/s)")
        print("✓ 步长正常" if max_step <= 0.5 else "⚠ 有步长 >0.5 rad，可能跳变！")
        print("\nDRY-RUN 通过 ✓  可放心下发。")
        return 0
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()


def main():
    p = argparse.ArgumentParser(description="下发 8 字轨迹到右臂（MIT 控制流式）")
    p.add_argument("npz", help="my_figure8_right.py 导出的 npz")
    p.add_argument("--dry-run", action="store_true", help="只校验不下发")
    args = p.parse_args()

    data = np.load(args.npz)
    positions = data["positions"]
    velocities = data["velocities"]
    dt = float(data["dt"])
    peak_v = float(data["peak_velocity"])
    joint_names = list(data["joint_names"])

    max_v = float(np.max(np.abs(velocities)))
    print(
        f"轨迹: {len(positions)} 点  dt={dt}s  时长={len(positions)*dt:.1f}s\n"
        f"关节: {joint_names}\n"
        f"峰值速度: {peak_v:.3f} rad/s  vel floor: {VEL_FLOOR} rad/s\n"
        f"模式: {'DRY-RUN' if args.dry_run else 'REAL(将下发)'}"
    )
    if max_v > 5.0:
        print(f"⚠ 异常高速 {max_v:.1f} rad/s！中止。")
        return 1

    if args.dry_run:
        return dry_run(positions, velocities, dt)

    rclpy.init()
    player = Figure8Player(positions, velocities, dt)
    try:
        player.play()
    except KeyboardInterrupt:
        player.get_logger().info("急停——已停止下发。臂保持最后位姿。")
    except RuntimeError as e:
        player.get_logger().error(str(e))
        return 1
    finally:
        player.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    main()
