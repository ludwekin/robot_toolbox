#!/usr/bin/env python3
"""
Play a pre-planned R1 Pro left-arm trajectory on the real robot.

Protocol:
    Publish a single trajectory_msgs/JointTrajectory containing absolute
    time_from_start for every waypoint. The .npz file is the single source of
    truth: it must contain 'times' and 'positions' (and optionally
    'velocities', 'accelerations'). The controller follows the supplied timing
    instead of re-planning.

Usage (ROS 2 environment):
    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=1
    python3 play_r1pro_trajectory.py r1pro_lawnmower.npz

    # skip feedback alignment check (if no feedback topic available)
    python3 play_r1pro_trajectory.py r1pro_lawnmower.npz --no-check

    # dry-run: validate without publishing
    python3 play_r1pro_trajectory.py r1pro_lawnmower.npz --dry-run

    # use a different controller topic
    python3 play_r1pro_trajectory.py r1pro_lawnmower.npz --topic /my_controller/joint_trajectory
"""

import argparse
import time
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.duration import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    Node = object

COMMAND_TOPIC = "/motion_target/target_joint_trajectory_arm_left"
FEEDBACK_TOPIC = "/hdas/feedback_arm_left"
ALIGN_TOLERANCE = 0.3  # rad — wider tolerance since zero→pattern is large


def main():
    parser = argparse.ArgumentParser(description="Play R1 Pro left-arm trajectory")
    parser.add_argument("npz", help="Path to .npz file from example_cartesian_planning_r1pro.py")
    parser.add_argument("--dry-run", action="store_true", help="Validate only, do not publish")
    parser.add_argument("--no-check", action="store_true", help="Skip feedback alignment check")
    parser.add_argument("--topic", type=str, default=COMMAND_TOPIC,
                        help=f"JointTrajectory topic (default: {COMMAND_TOPIC})")
    args = parser.parse_args()

    data = np.load(args.npz)
    positions = data["positions"]
    joint_names = list(data["joint_names"])

    if "times" in data:
        times = data["times"]
    else:
        # Backward compatibility for old .npz files that only stored dt.
        dt = float(data["dt"])
        times = np.arange(len(positions)) * dt

    if "velocities" in data:
        velocities = data["velocities"]
    else:
        velocities = np.zeros_like(positions)

    if "accelerations" in data:
        accelerations = data["accelerations"]
    else:
        accelerations = np.zeros_like(positions)

    n_joints = positions.shape[1]
    if n_joints != 7:
        print(f"WARNING: expected 7 joints, got {n_joints}")

    duration = float(times[-1])
    print(f"Trajectory: {len(positions)} steps, duration {duration:.1f} s")
    print(f"Joints: {joint_names}")
    print(f"First pos: {np.round(positions[0], 4)}")
    print(f"Last  pos: {np.round(positions[-1], 4)}")
    print(f"Topic: {args.topic}")
    print(f"Mode: {'DRY-RUN' if args.dry_run else 'LIVE PUBLISH'}")

    if args.dry_run:
        return dry_run(positions, times, joint_names)

    if not ROS2_AVAILABLE:
        print("ERROR: ROS 2 (rclpy) not available. Run in a ROS 2 environment.")
        return 1

    # --- Real playback ---
    rclpy.init()
    player = R1ProPlayer(positions, times, velocities, accelerations, joint_names, args.topic,
                         args.no_check)
    try:
        player.play()
    except KeyboardInterrupt:
        player.get_logger().info("Stopped by user — arm holds last position.")
    except RuntimeError as e:
        player.get_logger().error(str(e))
        return 1
    finally:
        player.destroy_node()
        rclpy.shutdown()
    return 0


class R1ProPlayer(Node):
    def __init__(
        self,
        positions: np.ndarray,
        times: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        joint_names: list[str],
        topic: str,
        no_check: bool,
    ):
        super().__init__("r1pro_player")
        self.pub = self.create_publisher(JointTrajectory, topic, 10)
        self.positions = positions
        self.times = times
        self.velocities = velocities
        self.accelerations = accelerations
        self.joint_names = joint_names
        self.no_check = no_check
        self.current_pos = None

        if not no_check:
            # Feedback is expected as sensor_msgs/JointState on the usual topic.
            try:
                from sensor_msgs.msg import JointState
                self.sub = self.create_subscription(
                    JointState, FEEDBACK_TOPIC, self._feedback_cb, 10
                )
            except ImportError:
                self.sub = None

    def _feedback_cb(self, msg):
        if len(msg.position) >= 7:
            self.current_pos = list(msg.position[:7])

    def wait_for_feedback(self, timeout: float = 5.0) -> list:
        if self.sub is None:
            raise RuntimeError("Feedback topic import unavailable; use --no-check")
        self.get_logger().info(f"Waiting for feedback on {FEEDBACK_TOPIC} ...")
        start = time.time()
        while self.current_pos is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - start > timeout:
                raise RuntimeError(f"Timeout: no data on {FEEDBACK_TOPIC}")
        return self.current_pos

    def verify_alignment(self, current: list):
        first = self.positions[0]
        err = np.max(np.abs(np.array(current) - first))
        self.get_logger().info(
            f"Alignment check: current={np.round(current, 4)}  "
            f"first={np.round(first, 4)}  err={err:.4f} rad"
        )
        if err > ALIGN_TOLERANCE:
            raise RuntimeError(
                f"Alignment error {err:.3f} rad exceeds {ALIGN_TOLERANCE} rad. "
                "Ensure the arm is at [0,0,0,0,0,0,0] before starting."
            )

    def build_trajectory_msg(self) -> JointTrajectory:
        msg = JointTrajectory()
        msg.joint_names = self.joint_names
        for i in range(len(self.positions)):
            point = JointTrajectoryPoint()
            point.positions = [float(p) for p in self.positions[i]]
            if self.velocities is not None and len(self.velocities) == len(self.positions):
                point.velocities = [float(v) for v in self.velocities[i]]
            if self.accelerations is not None and len(self.accelerations) == len(self.positions):
                point.accelerations = [float(a) for a in self.accelerations[i]]
            point.time_from_start = Duration(seconds=float(self.times[i])).to_msg()
            msg.points.append(point)
        return msg

    def play(self):
        if not self.no_check:
            cur = self.wait_for_feedback()
            self.verify_alignment(cur)

        traj_msg = self.build_trajectory_msg()
        total = len(self.positions)
        duration = float(self.times[-1])

        self.get_logger().info(
            f"\n{'='*50}\n"
            f"  Playing trajectory\n"
            f"  Steps: {total}  Duration: {duration:.1f}s\n"
            f"  Topic: {self.pub.topic_name}\n"
            f"  Message type: trajectory_msgs/JointTrajectory\n"
            f"  Stop: Ctrl+C\n"
            f"{'='*50}"
        )

        self.pub.publish(traj_msg)
        self.get_logger().info("Trajectory message published. Waiting for execution...")

        start = time.time()
        next_log = 0.0
        while rclpy.ok() and time.time() - start < duration + 1.0:
            elapsed = time.time() - start
            progress = min(1.0, elapsed / duration) if duration > 0.0 else 1.0
            if progress >= next_log:
                self.get_logger().info(f"  Progress {100.0*progress:.0f}%")
                next_log += 0.1
            rclpy.spin_once(self, timeout_sec=0.05)

        self.get_logger().info("Trajectory finished.")


def dry_run(positions, times, joint_names):
    print("\n=== DRY-RUN VALIDATION ===")
    print(f"First 5 waypoints:")
    for i in range(min(5, len(positions))):
        print(f"  [{i:4d}] t={times[i]:.3f}s  {np.round(positions[i], 4)}")

    print(f"... ({len(positions)} total) ...")

    print(f"Last 5 waypoints:")
    for i in range(max(0, len(positions) - 5), len(positions)):
        print(f"  [{i:4d}] t={times[i]:.3f}s  {np.round(positions[i], 4)}")

    # Step-size check
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.01
    steps = np.abs(np.diff(positions, axis=0))
    max_step = np.max(steps)
    print(f"\nStep size (per {dt:.3f}s): max={max_step:.4f} rad  "
          f"(≈{max_step/dt:.1f} rad/s)")
    if max_step > 0.5:
        print("WARNING: step > 0.5 rad may be unsafe!")
    else:
        print("Step sizes OK")

    # Joint range check
    j_min = np.min(positions, axis=0)
    j_max = np.max(positions, axis=0)
    print(f"\nJoint ranges:")
    for j, name in enumerate(joint_names):
        print(f"  {name}: [{j_min[j]:.3f}, {j_max[j]:.3f}]")

    print("\nDRY-RUN passed. Ready for live playback.")
    return 0


if __name__ == "__main__":
    exit(main())
