"""Planners (solvers) used by motion stages.

These wrap the robot_toolbox Cartesian planner and provide a simple
joint-space interpolator.  A planner is created per stage (holding the
shared :class:`robot_toolbox.core.Scene`) and returns *geometric* joint
paths, which the task framework later time-parameterizes with TOPP-RA.
"""

from __future__ import annotations

import numpy as np

from robot_toolbox.core import (
    Scene,
    JointConfiguration,
    CartesianPath,
    JointTrajectory,
)
from robot_toolbox.cartesian_planning import (
    CartesianPathPlanner,
    CartesianPlannerOptions,
    CartesianSpeedMode,
)


class CartesianPlanner:
    """Plans a Cartesian path (list of SE(3) poses) for the tip frame.

    Args:
        scene: The robot scene.
        group: Joint group name.
        base_link: Base frame for the Cartesian path.
        tip_frame: End-effector frame for the Cartesian path.
        options: :class:`CartesianPlannerOptions`; the ``speed_mode`` selects
            the tracing strategy.  Only the traced *positions* are used by the
            framework (timing is re-computed with TOPP-RA over the whole task).
    """

    def __init__(
        self,
        scene: Scene,
        group: str,
        base_link: str,
        tip_frame: str,
        options: CartesianPlannerOptions | None = None,
    ):
        self.scene = scene
        self.group = group
        self.base_link = base_link
        self.tip_frame = tip_frame
        self.options = options or CartesianPlannerOptions(group_name=group)

    def plan(
        self,
        waypoints: list[np.ndarray],
        q_start_full: np.ndarray,
    ) -> JointTrajectory:
        """Trace ``waypoints`` (list of 4x4 poses) from ``q_start_full``.

        Returns the time-parameterized :class:`JointTrajectory` produced by
        the Cartesian planner (group-space joint positions).
        """
        self.options.group_name = self.group
        path = CartesianPath(
            [self.base_link],
            [self.tip_frame],
            [list(waypoints)],
        )
        q_start = JointConfiguration()
        q_start.positions = np.asarray(q_start_full)
        planner = CartesianPathPlanner(self.scene, self.options)
        return planner.plan(path, q_start)


def _as_numpy_list(positions) -> list[np.ndarray]:
    return [np.asarray(p).copy() for p in positions]


class JointInterpolationPlanner:
    """Linear joint-space interpolation between two group configurations."""

    def __init__(self, num_steps: int = 20):
        self.num_steps = int(num_steps)

    def plan(self, q_start: np.ndarray, q_end: np.ndarray) -> list[np.ndarray]:
        """Interpolate from ``q_start`` to ``q_end`` (group space)."""
        q_start = np.asarray(q_start, dtype=float)
        q_end = np.asarray(q_end, dtype=float)
        n = max(2, self.num_steps)
        steps = np.linspace(0.0, 1.0, n)
        return [q_start * (1.0 - s) + q_end * s for s in steps]
