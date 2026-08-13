#!/usr/bin/env python3
"""
诊断探针：确认 /motion_target/target_joint_state_arm_left 的 velocity 语义。

厂家 open_box demo 的范式：
  1. 发一条只有 velocity 的消息 → 设速度上限（vel_limit）
  2. 发只有 position 的消息 → 机械臂以 ≤ vel_limit 的速度平滑走过去

本探针用极小位移（0.03 rad ≈ 1.7°）做一次安全验证，不会让臂乱冲。
运行前确保急停在手！

用法（在 ROS2 环境里运行）：
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=1
  python3 probe_arm_left.py --vel-limit 0.2 --delta 0.03
"""

import argparse
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


FEEDBACK_TOPIC = "/hdas/feedback_arm_left"
COMMAND_TOPIC = "/motion_target/target_joint_state_arm_left"


class ProbeNode(Node):
    def __init__(self, vel_limit: float = 0.2, delta: float = 0.03):
        super().__init__("heart_probe")
        self.pub = self.create_publisher(JointState, COMMAND_TOPIC, 10)
        self.current_pos = None
        self.sub = self.create_subscription(
            JointState, FEEDBACK_TOPIC, self._feedback_cb, 10
        )
        self.vel_limit = vel_limit
        self.delta = delta

    def _feedback_cb(self, msg: JointState):
        if len(msg.position) >= 6:
            self.current_pos = list(msg.position[:6])

    def wait_for_feedback(self, timeout: float = 5.0) -> list:
        self.get_logger().info("等待当前关节状态 ...")
        start = time.time()
        while self.current_pos is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - start > timeout:
                raise RuntimeError("超时：未能从 %s 读到关节状态" % FEEDBACK_TOPIC)
        self.get_logger().info(f"当前关节: {[round(v,4) for v in self.current_pos]}")
        return self.current_pos

    def send_vel_limit(self):
        """只发 velocity（设速度上限），不发 position。"""
        msg = JointState()
        n = len(self.current_pos) if self.current_pos else 6
        msg.velocity = [float(self.vel_limit)] * n
        self.pub.publish(msg)
        self.get_logger().info(f"vel_limit 已设: {self.vel_limit} rad/s × {n} 关节")

    def send_position(self, position: list):
        """只发 position（不设 velocity），依赖已设好的 vel_limit。"""
        msg = JointState()
        msg.position = [float(p) for p in position]
        self.pub.publish(msg)
        self.get_logger().info(f"位置目标: {[round(p,4) for p in msg.position]}")

    def probe(self):
        cur = self.wait_for_feedback()
        msg = (
            "=" * 55 + "\n"
            "  开 始 探 针 测 试\n"
            f"  joint1 将移动 {self.delta:.3f} rad，vel_limit = {self.vel_limit:.2f} rad/s\n"
            "  观察：臂是否平滑移动、是否在目标处停下\n"
            "  如异常——急停！\n" + "=" * 55
        )
        self.get_logger().info(msg)
        time.sleep(1.0)

        # 1. 设速度上限
        self.send_vel_limit()
        time.sleep(0.2)

        # 2. 发一个很小的位移目标
        target = cur.copy()
        target[0] += self.delta
        self.send_position(target)
        time.sleep(1.0)

        # 3. 退回原位
        self.send_position(cur)
        time.sleep(1.0)

        self.get_logger().info("探针完成。若臂平滑到位且停下来则 open_box 范式可用。")


def main():
    parser = argparse.ArgumentParser(description="诊断探针：确认 velocity 语义")
    parser.add_argument("--vel-limit", type=float, default=0.2, help="速度上限 rad/s（默认 0.2）")
    parser.add_argument("--delta", type=float, default=0.03, help="joint1 位移量 rad（默认 0.03）")
    args = parser.parse_args()

    rclpy.init()
    probe = ProbeNode(vel_limit=args.vel_limit, delta=args.delta)
    try:
        probe.probe()
    except KeyboardInterrupt:
        probe.get_logger().info("急停")
    finally:
        probe.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
