#!/usr/bin/env python3
"""
Play the R1 Pro task-constructor demo trajectory on the real robot via MIT mode.

The real arm is driven by an MIT-mode controller: at a fixed control rate
(100 Hz) we publish a `MotorControl` message with the desired joint positions
(`p_des`), desired velocities (`v_des`, feedforward for the PD damping term),
stiffness/damping (`kp`, `kd`) and zero feedforward torque (`t_ff`).

The trajectory comes from the `.npz` exported by task_demo_r1pro.py (9 joints:
7 left-arm + 2 left-gripper). Only the 7 left-arm joints are commanded.

Usage (ROS 2 environment):
    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=1
    python3 play_task_demo_r1pro_mit.py r1pro_pick_place.npz
    python3 play_task_demo_r1pro_mit.py r1pro_pick_place.npz --kp 2.4 --kd 4.8
    python3 play_task_demo_r1pro_mit.py r1pro_pick_place.npz --no-check   # skip feedback alignment
    python3 play_task_demo_r1pro_mit.py r1pro_pick_place.npz --dry-run   # validate, don't publish
    python3 play_task_demo_r1pro_mit.py r1pro_pick_place.npz --zero-vel  # send v_des=0
"""

import argparse
import time

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from hdas_msg.msg import MotorControl
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    MotorControl = None
    Node = object

COMMAND_TOPIC = "/motion_control/control_arm_left"
FEEDBACK_TOPIC = "/hdas/feedback_arm_left"
CONTROL_DT = 0.01          # 100 Hz
ALIGN_TOLERANCE = 0.3      # rad

ARM_JOINTS = [f"left_arm_joint{i}" for i in range(1, 8)]


def split_arm_arrays(data: np.lib.npyio.NpzFile):
    """Extract the 7 left-arm joints (in ARM_JOINTS order) from the task npz."""
    names = [str(n) for n in data["joint_names"]]
    cols = [names.index(j) for j in ARM_JOINTS]

    positions = np.asarray(data["positions"])[:, cols]
    velocities = (
        np.asarray(data["velocities"])[:, cols]
        if "velocities" in data
        else np.zeros_like(positions)
    )
    if "times" in data:
        times = np.asarray(data["times"])
    else:
        dt = float(data["dt"])
        times = np.arange(len(positions)) * dt
    return times, positions, velocities


def main():
    parser = argparse.ArgumentParser(description="Play R1 Pro demo via MIT mode")
    parser.add_argument("npz", help="Path to .npz from task_demo_r1pro.py")
    parser.add_argument("--kp", type=float, default=1.0, help="MIT stiffness (default 1.0)")
    parser.add_argument("--kd", type=float, default=1.0, help="MIT damping (default 1.0)")
    parser.add_argument("--topic", type=str, default=COMMAND_TOPIC,
                        help=f"MotorControl topic (default: {COMMAND_TOPIC})")
    parser.add_argument("--max-time", type=float, default=None,
                        help="Play only up to this trajectory time (s), e.g. the first segment")
    parser.add_argument("--dry-run", action="store_true", help="Validate only, do not publish")
    parser.add_argument("--no-check", action="store_true", help="Skip feedback alignment check")
    parser.add_argument("--zero-vel", action="store_true",
                        help="Send v_des=0 (pure position servo) instead of planned velocities")
    parser.add_argument("--hold-after", action="store_true",
                        help="Keep commanding the final pose after the trajectory ends")
    args = parser.parse_args()

    data = np.load(args.npz)
    times, positions, velocities = split_arm_arrays(data)
    joint_names = list(ARM_JOINTS)
    n_joints = positions.shape[1]
    if n_joints != 7:
        print(f"WARNING: expected 7 arm joints, got {n_joints}")
        return 1

    duration = float(times[-1])
    play_duration = min(duration, args.max_time) if args.max_time else duration
    print(f"Trajectory: {len(positions)} steps, duration {duration:.1f} s")
    if args.max_time:
        print(f"Playing only the first {play_duration:.2f} s (--max-time)")
    print(f"Joints: {joint_names}")
    print(f"First pos: {np.round(positions[0], 4)}")
    print(f"Last  pos: {np.round(positions[-1], 4)}")
    print(f"Topic: {args.topic}")
    print(f"kp={args.kp}, kd={args.kd}, v_des={'planned' if not args.zero_vel else 'zero'}")
    print(f"Mode: {'DRY-RUN' if args.dry_run else 'LIVE MIT PUBLISH'}")

    for name, val in (("kp", args.kp), ("kd", args.kd)):
        if 0.0 < val < 1.0:
            print(f"WARNING: {name}={val} truncates to 0 in the A2 int16 encoding (stiffness 0)!")

    if args.dry_run:
        return dry_run(positions, velocities, times, joint_names, play_duration)

    if not ROS2_AVAILABLE:
        print("ERROR: ROS 2 (rclpy + hdas_msg) not available. Run in a ROS 2 environment.")
        return 1

    rclpy.init()
    player = R1ProMITPlayer(
        positions, velocities, times, joint_names, args.topic,
        args.kp, args.kd, args.no_check, args.zero_vel, args.hold_after,
        play_duration,
    )
    try:
        player.play()
    except KeyboardInterrupt:
        player.get_logger().info("Stopped by user.")
    except RuntimeError as e:
        player.get_logger().error(str(e))
        return 1
    finally:
        player.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


class R1ProMITPlayer(Node):
    def __init__(self, positions, velocities, times, joint_names, topic,
                 kp, kd, no_check, zero_vel, hold_after, play_duration):
        super().__init__("r1pro_mit_player")
        self.positions = positions
        self.velocities = velocities
        self.times = times
        self.duration = float(times[-1])
        self.play_duration = float(play_duration)
        self.joint_names = joint_names
        self.kp = [float(kp)] * len(joint_names)
        self.kd = [float(kd)] * len(joint_names)
        self.zero_vel = zero_vel
        self.hold_after = hold_after
        self.no_check = no_check
        self.current_pos = None

        self.pub = self.create_publisher(MotorControl, topic, 10)
        if not no_check:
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
        err = float(np.max(np.abs(np.array(current) - first)))
        self.get_logger().info(
            f"Alignment check: current={np.round(current, 4)}  "
            f"first={np.round(first, 4)}  err={err:.4f} rad"
        )
        if err > ALIGN_TOLERANCE:
            raise RuntimeError(
                f"Alignment error {err:.3f} rad exceeds {ALIGN_TOLERANCE} rad. "
                "Ensure the arm is at the first waypoint before starting."
            )

    def sample(self, t: float):
        """Linear interpolation of (position, velocity) at trajectory time t."""
        if t <= 0.0:
            return self.positions[0], self.velocities[0]
        if t >= self.duration:
            return self.positions[-1], np.zeros_like(self.positions[-1])
        idx = np.searchsorted(self.times, t) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        t0, t1 = self.times[idx], self.times[idx + 1]
        frac = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        p = self.positions[idx] * (1 - frac) + self.positions[idx + 1] * frac
        v = self.velocities[idx] * (1 - frac) + self.velocities[idx + 1] * frac
        return p, v

    def tick(self, elapsed):
        t = max(0.0, elapsed)
        if t >= self.play_duration:
            if not self.hold_after:
                return False
            t = self.play_duration
        p, v = self.sample(t)
        if self.zero_vel:
            v = np.zeros_like(v)
        msg = MotorControl()
        msg.p_des = [float(x) for x in p]
        msg.v_des = [float(x) for x in v]
        msg.kp = list(self.kp)
        msg.kd = list(self.kd)
        msg.t_ff = [0.0] * len(p)
        self.pub.publish(msg)
        return True

    def play(self):
        if not self.no_check:
            cur = self.wait_for_feedback()
            self.verify_alignment(cur)

        self.get_logger().info(
            f"\n{'='*52}\n"
            f"  MIT trajectory playback @ {1/CONTROL_DT:.0f} Hz\n"
            f"  Steps: {len(self.positions)}  Full: {self.duration:.1f}s  "
            f"Playing: {self.play_duration:.1f}s\n"
            f"  Topic: {self.pub.topic_name}  kp={self.kp[0]} kd={self.kd[0]}\n"
            f"  Hold after: {self.hold_after}  Stop: Ctrl+C\n"
            f"{'='*52}"
        )

        start = time.perf_counter()
        next_log = 0.0
        done = False
        while rclpy.ok():
            elapsed = time.perf_counter() - start
            progress = min(1.0, elapsed / self.play_duration) if self.play_duration > 0 else 1.0
            if progress >= next_log:
                self.get_logger().info(f"  Progress {100.0*progress:.0f}%")
                next_log += 0.1
            if not self.tick(elapsed):
                done = True
                break
            rclpy.spin_once(self, timeout_sec=0.0)
            # 100 Hz pacing
            time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - start - elapsed)))

        if done:
            self.get_logger().info("Trajectory finished.")
            if self.hold_after:
                self.get_logger().info("Holding final pose. Ctrl+C to release.")
                while rclpy.ok():
                    self.tick(self.play_duration)
                    rclpy.spin_once(self, timeout_sec=0.0)
                    time.sleep(CONTROL_DT)
        else:
            self.get_logger().info("Stopped by user — arm may relax if not holding.")


def dry_run(positions, velocities, times, joint_names, play_duration=None):
    print("\n=== DRY-RUN VALIDATION ===")
    cutoff = play_duration if play_duration is not None else float(times[-1])
    n = max(1, int(np.searchsorted(times, cutoff)))
    print(f"Playing first {cutoff:.2f} s ({n} steps)")
    print(f"First 5 waypoints:")
    for i in range(min(5, len(positions))):
        print(f"  [{i:4d}] t={times[i]:.3f}s  p={np.round(positions[i], 4)}")
    print(f"...")
    for i in range(max(0, n - 5), n):
        print(f"  [{i:4d}] t={times[i]:.3f}s  p={np.round(positions[i], 4)}")
    print(f"  [end]  t={times[min(n - 1, len(times) - 1)]:.3f}s  p={np.round(positions[min(n - 1, len(positions) - 1)], 4)}")

    dt = float(times[1] - times[0]) if len(times) > 1 else CONTROL_DT
    steps = np.abs(np.diff(positions[:n], axis=0))
    max_step = np.max(steps)
    print(f"\nStep size (per {dt:.3f}s): max={max_step:.4f} rad "
          f"(≈{max_step / dt:.2f} rad/s)")
    if max_step / dt > 1.0:
        print("WARNING: step velocity > 1.0 rad/s may exceed the joint limit!")
    else:
        print("Step sizes OK")

    print("\nDRY-RUN passed. Ready for live playback.")
    return 0


if __name__ == "__main__":
    exit(main())
