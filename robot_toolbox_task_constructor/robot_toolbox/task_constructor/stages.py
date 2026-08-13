"""Concrete stages for composing robot tasks.

Stages map an incoming :class:`core.InterfaceState` to one or more
:class:`core.StageSolution`s.  Motion stages emit a *geometric* joint-space
:class:`core.SubTrajectory`; timing is added later by TOPP-RA over the whole
task, so stages do not need to agree on a velocity profile.

Example task:
    task.add(stages.CurrentState("current"))
    task.add(stages.MoveTo("pre_approach", target=t_pre, max_linear_speed=0.2))
    task.add(stages.MoveTo("grasp", target=t_grasp))
    task.add(stages.Hold("hold", duration=0.5))
    task.add(stages.MoveToJoint("home", q_home))
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pinocchio as pin

from robot_toolbox.cartesian_planning import (
    CartesianPlannerOptions,
    CartesianSpeedMode,
)
from robot_toolbox.core import Box, Cylinder, Sphere

from .core import InterfaceState, Stage, StageSolution, SubTrajectory
from .planners import CartesianPlanner, JointInterpolationPlanner


# ============================================================================
#  POSE HELPERS
# ============================================================================


def make_tform(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a 3x3 rotation + position."""
    tform = np.eye(4)
    tform[:3, :3] = rotation
    tform[:3, 3] = np.asarray(position)
    return tform


def rpy_tform(rpy: Sequence[float], position: Sequence[float]) -> np.ndarray:
    """Build a 4x4 transform from RPY angles (rad) and a position."""
    return make_tform(pin.rpy.rpyToMatrix(*rpy), position)


def offset_tform(tform: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Return ``tform`` with its translation shifted by world-frame ``delta``."""
    out = np.asarray(tform).copy()
    out[:3, 3] += np.asarray(delta)
    return out


# ============================================================================
#  STATE PROVIDERS
# ============================================================================


class CurrentState(Stage):
    """Generator: the starting state of the task.

    Args:
        name: Stage name.
        config: Optional explicit full joint configuration; defaults to the
            task's initial configuration.
    """

    def __init__(self, name: str = "current state", config: np.ndarray | None = None):
        super().__init__(name)
        self.config = config

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        q = (
            np.asarray(self.config, dtype=float).copy()
            if self.config is not None
            else start.q.copy()
        )
        end = InterfaceState(start.scene, q)
        return [StageSolution(start, end, None, cost=0.0, comment=self.name)]


class FixedState(CurrentState):
    """Generator: an explicitly fixed starting configuration."""

    def __init__(self, name: str, config: np.ndarray):
        super().__init__(name, config=config)


# ============================================================================
#  MOTION STAGES
# ============================================================================


class _MotionStage(Stage):
    """Base for stages that emit a timed SubTrajectory."""

    def _default_options(self, **kwargs) -> CartesianPlannerOptions:
        opts = CartesianPlannerOptions(
            group_name=self.group,
            dt=self.task.dt,
            speed_mode=CartesianSpeedMode.Bounded,
        )
        for key, value in kwargs.items():
            if value is not None and hasattr(opts, key):
                setattr(opts, key, value)
        return opts

    def _toppra(self, positions: list[np.ndarray]):
        """Time-parameterize a geometric joint path with TOPP-RA (Hermite)."""
        from robot_toolbox.core import JointPath
        from robot_toolbox.toppra import (
            PathParameterizerTOPPRA,
            TOPPRAOptions,
            SplineFittingMode,
        )

        if len(positions) < 2:
            return self._identity_trajectory(positions)

        path = JointPath()
        path.joint_names = self.task.joint_names
        path.positions = positions
        toppra = PathParameterizerTOPPRA(self.scene, self.group)
        return toppra.generate(
            path,
            TOPPRAOptions(
                dt=self.task.dt,
                mode=SplineFittingMode.Hermite,
                velocity_scale=self.task.velocity_scale,
                acceleration_scale=self.task.acceleration_scale,
            ),
        )

    @staticmethod
    def _identity_trajectory(positions):
        from robot_toolbox.core import JointTrajectory

        traj = JointTrajectory()
        pos = np.asarray(positions[0]) if positions else None
        if pos is None:
            return traj
        traj.times = [0.0]
        traj.positions = [pos]
        traj.velocities = [np.zeros_like(pos)]
        traj.accelerations = [np.zeros_like(pos)]
        return traj

    def _cartesian(
        self,
        waypoints: list[np.ndarray],
        start: InterfaceState,
        options: CartesianPlannerOptions,
    ) -> list[StageSolution]:
        planner = CartesianPlanner(
            start.scene, self.group, self.base_link, self.tip_frame, options
        )
        try:
            traj = planner.plan(waypoints, start.q)
        except RuntimeError as exc:
            print(f"    !! {self.name}: Cartesian planning failed: {exc}")
            return []
        return self._finish(start, traj)

    def _finish(self, start: InterfaceState, traj) -> list[StageSolution]:
        if traj is None or len(traj.positions) == 0:
            return []
        sub = SubTrajectory.from_joint_trajectory(traj, comment=self.name)
        end = InterfaceState(
            start.scene,
            start.full_from_group(self.group, traj.positions[-1]),
        )
        return [
            StageSolution(start, end, sub, cost=sub.length, comment=self.name)
        ]


class MoveToJoint(_MotionStage):
    """Joint-space interpolation to a target joint configuration.

    Args:
        name: Stage name.
        target: Target configuration as a full joint array (``model.nq``),
            a group-space array, or a ``{joint_name: value}`` mapping
            (unspecified joints keep their start value).
        num_steps: Number of interpolation steps.
    """

    def __init__(
        self,
        name: str,
        target,
        num_steps: int = 20,
    ):
        super().__init__(name)
        self.target = target
        self.num_steps = num_steps

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        info = start.scene.getJointGroupInfo(self.group)
        q_start = start.group_positions(self.group)
        q_target = self._resolve_target(start, info, q_start)
        if q_target is None:
            return []

        interp = JointInterpolationPlanner(self.num_steps)
        positions = interp.plan(q_start, q_target)
        traj = self._toppra(positions)
        return self._finish(start, traj)

    def _resolve_target(self, start, info, q_start):
        t = self.target
        if isinstance(t, Mapping):
            name_to_idx = {n: i for i, n in enumerate(info.joint_names)}
            q = q_start.copy()
            for joint, value in t.items():
                if joint not in name_to_idx:
                    print(f"    !! {self.name}: unknown joint {joint!r}")
                    return None
                q[name_to_idx[joint]] = value
            return q
        t = np.asarray(t, dtype=float)
        if t.size == start.q.size:
            return np.array([t[i] for i in info.q_indices])
        if t.size == len(info.joint_names):
            return t.copy()
        print(
            f"    !! {self.name}: target has {t.size} values, expected "
            f"{len(info.joint_names)} (group) or {start.q.size} (full)"
        )
        return None


class MoveToJointRRT(MoveToJoint):
    """Collision-free joint-space move to a target configuration via RRT.

    Unlike :class:`MoveToJoint` (straight joint-space interpolation), the
    path is searched with an RRT planner in the joint group's configuration
    space, so it can route around obstacles (mirrors the MoveIt Task
    Constructor ``Connect`` + sampling planner).
    """

    def __init__(
        self,
        name: str,
        target,
        max_nodes: int = 5000,
        max_connection_distance: float = 0.5,
        collision_check_step_size: float = 0.02,
        rrt_connect: bool = True,
        goal_biasing_probability: float = 0.15,
        max_planning_time: float = 0.0,
        rng_seed: int | None = None,
    ):
        super().__init__(name, target)
        self.max_nodes = int(max_nodes)
        self.max_connection_distance = float(max_connection_distance)
        self.collision_check_step_size = float(collision_check_step_size)
        self.rrt_connect = bool(rrt_connect)
        self.goal_biasing_probability = float(goal_biasing_probability)
        self.max_planning_time = float(max_planning_time)
        self.rng_seed = rng_seed

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        info = start.scene.getJointGroupInfo(self.group)
        q_start = start.group_positions(self.group)
        q_target = self._resolve_target(start, info, q_start)
        if q_target is None:
            return []

        from robot_toolbox.core import JointConfiguration

        start_jc = JointConfiguration()
        start_jc.positions = np.asarray(q_start)
        goal_jc = JointConfiguration()
        goal_jc.positions = np.asarray(q_target)

        # The RRT planner expands group configurations to the full model using
        # the scene's stored joint positions.  Mirror the start state so the
        # collision checks see the joints this task does not move (e.g. an
        # already-open gripper), then restore the scene state afterwards.
        saved_q = start.scene.getCurrentJointPositions().copy()
        start.scene.setJointPositions(start.q)

        try:
            traj = self._plan_collision_free(start, start_jc, goal_jc)
        finally:
            start.scene.setJointPositions(saved_q)

        if traj is None:
            print(f"    !! {self.name}: no collision-free RRT path found")
            return []
        return self._finish(start, traj)

    def _plan_collision_free(self, start, start_jc, goal_jc):
        """Run RRT (with shortcutting), time-parameterize and validate.

        RRT is randomized, so several seeds are tried until the resulting
        time-parameterized trajectory is collision-free and within joint
        limits.
        """
        from robot_toolbox.rrt import RRT, RRTOptions

        scene = start.scene
        seeds = [self.rng_seed] if self.rng_seed is not None else []
        seeds += [s for s in (0, 1, 2, 3, 4, 5, 6, 7) if s not in seeds]
        for seed in seeds:
            rrt = RRT(
                scene,
                RRTOptions(
                    group_name=self.group,
                    max_nodes=self.max_nodes,
                    max_connection_distance=self.max_connection_distance,
                    collision_check_step_size=self.collision_check_step_size,
                    rrt_connect=self.rrt_connect,
                    goal_biasing_probability=self.goal_biasing_probability,
                    max_planning_time=self.max_planning_time,
                ),
            )
            rrt.setRngSeed(seed)
            try:
                path = rrt.plan(start_jc, goal_jc)
            except RuntimeError:
                continue
            if not path.positions:
                continue
            path = self._shortcut(scene, path)
            # A cubic spline over the shortcut waypoints stays inside the
            # collision-checked corridor and avoids the acceleration spikes that
            # a Hermite fit over a densified polygon produces.
            traj = self._time_parameterize(scene, path)
            if self._is_valid(scene, traj):
                return traj
        return None

    def _time_parameterize(self, scene, path):
        from robot_toolbox.core import JointPath
        from robot_toolbox.toppra import (
            PathParameterizerTOPPRA,
            TOPPRAOptions,
            SplineFittingMode,
        )

        jp = JointPath()
        jp.joint_names = self.task.joint_names
        jp.positions = [np.asarray(p, dtype=float) for p in path.positions]
        return PathParameterizerTOPPRA(scene, self.group).generate(
            jp,
            TOPPRAOptions(
                dt=self.task.dt,
                mode=SplineFittingMode.Cubic,
                velocity_scale=self.task.velocity_scale,
                acceleration_scale=self.task.acceleration_scale,
            ),
        )

    def _is_valid(self, scene, traj) -> bool:
        """Check the time-parameterized trajectory is collision-free and within
        joint position limits (the scene reflects the start state here)."""
        import numpy as np

        lower, upper = scene.getPositionLimitVectors(self.group)
        group_idx = scene.getJointGroupInfo(self.group).q_indices
        q_ref = scene.getCurrentJointPositions()
        for pos in traj.positions:
            q = q_ref.copy()
            q[group_idx] = np.asarray(pos)
            if scene.hasCollisions(q):
                return False
            if np.any(pos < lower - 1e-3) or np.any(pos > upper + 1e-3):
                return False
        return True

    def _shortcut(self, scene, path):
        from robot_toolbox.core import PathShortcutter, PathShortcuttingOptions

        opts = PathShortcuttingOptions(
            group_name=self.group,
            max_step_size=self.collision_check_step_size,
            max_iters=200,
        )
        return PathShortcutter(scene, opts).shortcut(path)


class MoveTo(_MotionStage):
    """Cartesian move of the tip frame to a single target pose.

    The current end-effector pose is prepended as the first waypoint so the
    motion is geometrically continuous (orientation is blended in).

    Args:
        name: Stage name.
        target: 4x4 target pose of ``tip_frame`` in ``base_link``.
        planner_options: Optional :class:`CartesianPlannerOptions`.
        **kwargs: Shorthand overrides for planner options (e.g.
            ``max_linear_speed=0.2``, ``speed_mode=CartesianSpeedMode.TimeOptimal``).
    """

    def __init__(
        self,
        name: str,
        target: np.ndarray,
        planner_options: CartesianPlannerOptions | None = None,
        **kwargs,
    ):
        super().__init__(name)
        self.target = np.asarray(target, dtype=float)
        self.planner_options = planner_options
        self.kwargs = kwargs

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        current = start.forwardKinematics(self.tip_frame, self.base_link)
        waypoints = [current, self.target]
        options = (
            self.planner_options
            if self.planner_options is not None
            else self._default_options(**self.kwargs)
        )
        return self._cartesian(waypoints, start, options)


# Backwards-compatible alias
MoveToPose = MoveTo


class MoveThroughPoses(_MotionStage):
    """Cartesian move of the tip frame through a list of target poses.

    Args:
        name: Stage name.
        waypoints: List of 4x4 poses of ``tip_frame`` in ``base_link``.
        planner_options: Optional :class:`CartesianPlannerOptions`.
        **kwargs: Shorthand overrides for planner options.
    """

    def __init__(
        self,
        name: str,
        waypoints: Sequence[np.ndarray],
        planner_options: CartesianPlannerOptions | None = None,
        **kwargs,
    ):
        super().__init__(name)
        self.waypoints = [np.asarray(w, dtype=float) for w in waypoints]
        self.planner_options = planner_options
        self.kwargs = kwargs

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        current = start.forwardKinematics(self.tip_frame, self.base_link)
        waypoints = [current] + self.waypoints
        options = (
            self.planner_options
            if self.planner_options is not None
            else self._default_options(**self.kwargs)
        )
        return self._cartesian(waypoints, start, options)


class MoveRelative(_MotionStage):
    """Cartesian linear offset of the tip frame in the world frame.

    Keeps the current orientation; only the position is shifted.

    Args:
        name: Stage name.
        offset: 3-vector translation (world frame, metres).
        planner_options: Optional :class:`CartesianPlannerOptions`.
        **kwargs: Shorthand overrides for planner options.
    """

    def __init__(
        self,
        name: str,
        offset: Sequence[float],
        planner_options: CartesianPlannerOptions | None = None,
        **kwargs,
    ):
        super().__init__(name)
        self.offset = np.asarray(offset, dtype=float)
        self.planner_options = planner_options
        self.kwargs = kwargs

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        current = start.forwardKinematics(self.tip_frame, self.base_link)
        target = offset_tform(current, self.offset)
        waypoints = [current, target]
        options = (
            self.planner_options
            if self.planner_options is not None
            else self._default_options(**self.kwargs)
        )
        return self._cartesian(waypoints, start, options)


class Hold(Stage):
    """Insert a zero-velocity hold after the previous stage's motion."""

    def __init__(self, name: str = "hold", duration: float = 0.5):
        super().__init__(name)
        self.duration = float(duration)

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        return [
            StageSolution(
                start,
                start.copy(),
                None,
                cost=0.0,
                comment=self.name,
                hold_duration=self.duration,
            )
        ]


# ============================================================================
#  GRIPPER
# ============================================================================


def _srdf_group_states(task) -> dict[str, dict[str, dict[str, float]]]:
    """Parse ``{group: {state_name: {joint: value}}}`` from the SRDF."""
    import xml.etree.ElementTree as ET

    if not task.srdf_xml:
        return {}
    root = ET.fromstring(task.srdf_xml)
    states: dict[str, dict[str, dict[str, float]]] = {}
    for gs in root.iter("group_state"):
        group = gs.get("group")
        name = gs.get("name")
        values = {j.get("name"): float(j.get("value")) for j in gs.iter("joint")}
        states.setdefault(group, {})[name] = values
    return states


def _find_gripper_group(stage) -> str:
    """Auto-detect the gripper joint group for ``stage``'s task.

    Tries ``<prefix>_gripper`` (prefix of the task's arm group, e.g.
    ``left_arm`` -> ``left_gripper``), then ``gripper``, then
    ``<task_group>_gripper``.
    """
    task = stage.task
    scene = task.scene
    base = task.group
    if base.endswith("_arm"):
        base = base[: -len("_arm")]
    candidates = []
    candidates.append(f"{base}_gripper" if base else "gripper")
    if "gripper" not in candidates:
        candidates.append("gripper")
    candidates.append(f"{task.group}_gripper")
    for cand in candidates:
        try:
            scene.getJointGroupInfo(cand)
            return cand
        except Exception:
            continue
    raise ValueError(
        f"{stage.name}: cannot auto-detect a gripper joint group for task group "
        f"{task.group!r}; pass joint_group explicitly."
    )


def _resolve_gripper_preset(stage, group: str, name: str):
    """Resolve an ``'open'`` / ``'close'``-style preset to ``{joint: value}``."""
    if name in stage.presets:
        return dict(stage.presets[name])
    group_states = _srdf_group_states(stage.task).get(group, {})
    for candidate in (name, f"{group}_{name}"):
        if candidate in group_states:
            return dict(group_states[candidate])
    for state_name, values in group_states.items():
        if name in state_name:
            return dict(values)
    return None


def _smooth_gripper_sub(
    joint_names,
    q0: np.ndarray,
    q1: np.ndarray,
    duration: float,
    wait: float,
    dt: float,
    comment: str,
) -> SubTrajectory:
    """Smooth (smoothstep) timed segment moving the gripper joints."""
    n = max(2, int(round(duration / dt)))
    u = np.linspace(0.0, 1.0, n)
    s = 3.0 * u**2 - 2.0 * u**3
    ds = 6.0 * u - 6.0 * u**2
    dds = 6.0 - 12.0 * u
    delta = np.asarray(q1) - np.asarray(q0)
    times = (u * duration).tolist()

    positions = [np.asarray(q0) + si * delta for si in s]
    velocities = [dsi / duration * delta for dsi in ds]
    accelerations = [ddsi / duration**2 * delta for ddsi in dds]

    if wait and wait > 0.0:
        n_hold = max(1, int(round(wait / dt)))
        t_last = times[-1]
        for k in range(1, n_hold + 1):
            times.append(t_last + k * dt)
            positions.append(np.asarray(q1).copy())
            velocities.append(np.zeros_like(q1))
            accelerations.append(np.zeros_like(q1))

    return SubTrajectory(
        joint_names,
        times=times,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        comment=comment,
    )


class Gripper(Stage):
    """Command the gripper joints to an open / close / custom target.

    Targets are resolved from SRDF group states (``'open'`` / ``'close'``),
    an explicit ``{joint_name: value}`` mapping, or a group-space array. The
    motion is emitted as a smooth timed segment, so the gripper appears in
    the merged/exported trajectory alongside the arm joints.

    Example:
        task.add(stages.Gripper("open_gripper", "open", duration=0.5))
        task.add(stages.Gripper("close_gripper", "close", wait=0.3))

    Args:
        name: Stage name.
        target: ``'open'``, ``'close'``, a ``{joint_name: value}`` mapping,
            or a group-space array of gripper joint positions.
        duration: Motion time (s). If ``None`` it is derived from
            ``max_velocity`` / ``max_acceleration``.
        wait: Additional time to hold the gripper at the target (s).
        joint_group: Gripper joint group; auto-detected if not given.
        presets: Optional ``{name: {joint: value}}`` mapping consulted before
            the SRDF group states when resolving string targets.
        max_velocity: Peak joint velocity used to derive ``duration`` (rad/s).
        max_acceleration: Peak joint acceleration (rad/s^2).
    """

    def __init__(
        self,
        name: str,
        target,
        duration: float | None = 0.5,
        wait: float = 0.0,
        joint_group: str | None = None,
        presets: Mapping[str, Mapping[str, float]] | None = None,
        max_velocity: float = 0.5,
        max_acceleration: float = 2.0,
    ):
        super().__init__(name)
        self.target = target
        self.duration = None if duration is None else float(duration)
        self.wait = float(wait)
        self.joint_group = joint_group
        self.presets = dict(presets or {})
        self.max_velocity = float(max_velocity)
        self.max_acceleration = float(max_acceleration)

    def _resolve_target(self, start: InterfaceState, group: str) -> np.ndarray:
        info = start.scene.getJointGroupInfo(group)
        names = info.joint_names
        target = self.target
        if isinstance(target, str):
            values = _resolve_gripper_preset(self, group, target)
            if values is None:
                raise ValueError(
                    f"{self.name}: no gripper preset {target!r} for group {group!r}"
                )
            target = values
        if isinstance(target, Mapping):
            name_to_idx = {n: i for i, n in enumerate(names)}
            q = start.group_positions(group).copy()
            for joint, value in target.items():
                if joint not in name_to_idx:
                    raise ValueError(f"{self.name}: unknown joint {joint!r}")
                q[name_to_idx[joint]] = float(value)
            return q
        t = np.asarray(target, dtype=float)
        if t.size == len(names):
            return t.copy()
        if t.size == start.q.size:
            return np.array([t[i] for i in info.q_indices])
        raise ValueError(
            f"{self.name}: target has {t.size} values, expected "
            f"{len(names)} (group) or {start.q.size} (full)"
        )

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        group = self.joint_group or _find_gripper_group(self)
        info = start.scene.getJointGroupInfo(group)
        q0 = start.group_positions(group)
        q1 = self._resolve_target(start, group)

        if np.allclose(q0, q1, atol=1e-6):
            return [
                StageSolution(
                    start,
                    start.copy(),
                    None,
                    cost=0.0,
                    comment="gripper already at target",
                )
            ]

        duration = self.duration
        if duration is None or duration <= 0.0:
            delta = float(np.max(np.abs(q1 - q0)))
            duration = max(
                1.5 * delta / self.max_velocity,
                float(np.sqrt(6.0 * delta / self.max_acceleration)),
                0.05,
            )

        sub = _smooth_gripper_sub(
            info.joint_names,
            q0,
            q1,
            duration=duration,
            wait=self.wait,
            dt=self.task.dt,
            comment=self.name,
        )
        end = InterfaceState(start.scene, start.full_from_group(group, q1))
        return [StageSolution(start, end, sub, cost=sub.length, comment=self.name)]


# ============================================================================
#  PLANNING SCENE STAGES
# ============================================================================


class ModifyPlanningScene(Stage):
    """Mutate the shared planning scene (add/remove/relocate geometry).

    Use the class factories to build a stage, e.g.::

        task.add(stages.ModifyPlanningScene.add_box(
            "add_object", "universe", [0.1, 0.05, 0.03],
            position=[0.3, 0.0, 0.25]))
    """

    def __init__(self, name: str, fn: Callable, description: str = ""):
        super().__init__(name)
        self.fn = fn
        self.description = description or name

    def plan(self, start: InterfaceState) -> list[StageSolution]:
        self.fn(start.scene)
        return [
            StageSolution(
                start,
                start.copy(),
                None,
                cost=0.0,
                comment=self.description,
            )
        ]

    # -- factories ----------------------------------------------------------
    @staticmethod
    def add_box(
        name: str,
        parent_frame: str,
        size: Sequence[float],
        position: Sequence[float],
        rotation: np.ndarray | None = None,
        color: Sequence[float] = (0.3, 0.6, 1.0, 0.5),
        geom_name: str | None = None,
    ) -> "ModifyPlanningScene":
        geom_name = geom_name or name
        tform = np.eye(4)
        if rotation is not None:
            tform[:3, :3] = rotation
        tform[:3, 3] = np.asarray(position)
        size = np.asarray(size)

        def add(scene):
            try:
                scene.removeGeometry(geom_name)
            except RuntimeError:
                pass
            scene.addBoxGeometry(
                geom_name, parent_frame, Box(*size), tform, np.asarray(color)
            )

        return ModifyPlanningScene(name, add, f"add box {geom_name}")

    @staticmethod
    def add_cylinder(
        name: str,
        parent_frame: str,
        radius: float,
        length: float,
        position: Sequence[float],
        rotation: np.ndarray | None = None,
        color: Sequence[float] = (0.9, 0.3, 0.2, 0.5),
        geom_name: str | None = None,
    ) -> "ModifyPlanningScene":
        geom_name = geom_name or name
        tform = np.eye(4)
        if rotation is not None:
            tform[:3, :3] = rotation
        tform[:3, 3] = np.asarray(position)

        def add(scene):
            try:
                scene.removeGeometry(geom_name)
            except RuntimeError:
                pass
            scene.addCylinderGeometry(
                geom_name, parent_frame, Cylinder(radius, length), tform, np.asarray(color)
            )

        return ModifyPlanningScene(name, add, f"add cylinder {geom_name}")

    @staticmethod
    def add_sphere(
        name: str,
        parent_frame: str,
        radius: float,
        position: Sequence[float],
        color: Sequence[float] = (1.0, 0.3, 0.3, 0.5),
        geom_name: str | None = None,
    ) -> "ModifyPlanningScene":
        geom_name = geom_name or name
        tform = np.eye(4)
        tform[:3, 3] = np.asarray(position)

        def add(scene):
            try:
                scene.removeGeometry(geom_name)
            except RuntimeError:
                pass
            scene.addSphereGeometry(
                geom_name, parent_frame, Sphere(radius), tform, np.asarray(color)
            )

        return ModifyPlanningScene(name, add, f"add sphere {geom_name}")

    @staticmethod
    def set_collisions(
        name: str,
        geom_name: str,
        body_names: Sequence[str],
        enabled: bool,
    ) -> "ModifyPlanningScene":
        """Enable/disable collision *checking* between ``geom_name`` and bodies.

        ``enabled=True`` turns the collision pairs on (the gripper must not
        touch the body); ``enabled=False`` turns them off so the gripper may
        touch it.  Mirrors the MoveIt Task Constructor ``allowCollisions``
        (``enabled=False``) / ``forbidCollisions`` (``enabled=True``) stages.
        """

        def fn(scene):
            for body in body_names:
                scene.setCollisions(geom_name, body, bool(enabled))

        action = "forbid" if enabled else "allow"
        return ModifyPlanningScene(
            name, fn, f"{action} collision ({geom_name}, {len(body_names)} body)"
        )

    @staticmethod
    def remove(
        name: str,
        geom_name: str,
    ) -> "ModifyPlanningScene":
        def remove(scene):
            scene.removeGeometry(geom_name)

        return ModifyPlanningScene(name, remove, f"remove {geom_name}")

    @staticmethod
    def relocate(
        name: str,
        geom_name: str,
        parent_frame: str,
        tform: np.ndarray,
    ) -> "ModifyPlanningScene":
        """Move an existing scene geometry to a new parent-frame placement.

        Mirrors the MoveIt Task Constructor ``attachObject`` stage by
        relocating the picked object so it follows the gripper conceptually
        (the geometry itself is just re-placed in the shared scene).
        """

        def fn(scene):
            scene.updateGeometryPlacement(geom_name, parent_frame, np.asarray(tform))

        return ModifyPlanningScene(name, fn, f"relocate {geom_name}")
