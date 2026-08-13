"""Core task-constructor types: states, stages, containers and the Task.

This is a lightweight pure-Python re-imagining of the MoveIt Task
Constructor design adapted to robot_toolbox:

* :class:`InterfaceState` is the "world model" handed from stage to stage.
* :class:`Stage` produces :class:`StageSolution`s (one or several) from a
  start state.
* Containers (:class:`SerialContainer`, :class:`FallbacksContainer`,
  :class:`AlternativesContainer`) compose stages into a tree.
* :class:`Task` is the root serial container; :meth:`Task.plan` runs the
  whole tree and produces :class:`TaskSolution`s, each holding a merged
  geometric joint-space path that can be time-parameterized, validated,
  exported and visualized.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from robot_toolbox.core import JointPath


# ============================================================================
#  STATE
# ============================================================================


class InterfaceState:
    """The robot state handed from one stage to the next.

    Holds a full joint configuration (model.nq) and a reference to the
    shared :class:`robot_toolbox.core.Scene`, which is used for forward
    kinematics and joint-group conversions.
    """

    __slots__ = ("scene", "q")

    def __init__(self, scene, q_full: np.ndarray):
        self.scene = scene
        self.q = np.asarray(q_full, dtype=float).copy()

    def copy(self) -> "InterfaceState":
        return InterfaceState(self.scene, self.q)

    def forwardKinematics(self, frame: str, base: str = "") -> np.ndarray:
        """4x4 transform of ``frame`` in ``base`` at this state."""
        return self.scene.forwardKinematics(self.q, frame, base)

    def group_positions(self, group: str) -> np.ndarray:
        """The joint positions of ``group`` extracted from the full state."""
        info = self.scene.getJointGroupInfo(group)
        return np.array([self.q[i] for i in info.q_indices])

    def full_from_group(self, group: str, q_group: np.ndarray) -> np.ndarray:
        """The full state with ``group`` joints replaced by ``q_group``."""
        info = self.scene.getJointGroupInfo(group)
        q = self.q.copy()
        q[info.q_indices] = np.asarray(q_group)
        return q

    def __repr__(self) -> str:
        return f"<InterfaceState q={np.round(self.q, 3).tolist()}>"


# ============================================================================
#  STAGE OUTPUT
# ============================================================================


class SubTrajectory:
    """A *time-parameterized* joint-space segment produced by a stage.

    Stores absolute sample times plus positions / velocities / accelerations
    in ``joint_names`` order.  A stage with no motion produces empty arrays.
    """

    def __init__(
        self,
        joint_names: Sequence[str],
        times: Sequence[float] | None = None,
        positions: Sequence[np.ndarray] | None = None,
        velocities: Sequence[np.ndarray] | None = None,
        accelerations: Sequence[np.ndarray] | None = None,
        comment: str = "",
    ):
        self.joint_names = list(joint_names)
        self.times = list(times) if times is not None else []
        self.positions = [np.asarray(p).copy() for p in (positions or [])]
        self.velocities = (
            [np.asarray(v).copy() for v in velocities] if velocities else []
        )
        self.accelerations = (
            [np.asarray(a).copy() for a in accelerations] if accelerations else []
        )
        self.comment = comment

    @classmethod
    def from_joint_trajectory(cls, traj, comment: str = "") -> "SubTrajectory":
        return cls(
            traj.joint_names,
            times=traj.times,
            positions=traj.positions,
            velocities=traj.velocities,
            accelerations=traj.accelerations,
            comment=comment,
        )

    @classmethod
    def from_positions(
        cls,
        joint_names: Sequence[str],
        positions: Sequence[np.ndarray],
        comment: str = "",
    ) -> "SubTrajectory":
        return cls(joint_names, positions=positions, comment=comment)

    @property
    def is_identity(self) -> bool:
        return len(self.positions) == 0

    @property
    def is_timed(self) -> bool:
        return len(self.times) == len(self.positions)

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if self.times else 0.0

    @property
    def start_position(self) -> np.ndarray | None:
        return self.positions[0] if self.positions else None

    @property
    def end_position(self) -> np.ndarray | None:
        return self.positions[-1] if self.positions else None

    @property
    def length(self) -> float:
        """Configuration-space path length (used as the stage cost)."""
        if len(self.positions) < 2:
            return 0.0
        return float(
            sum(
                np.linalg.norm(np.asarray(a) - np.asarray(b))
                for a, b in zip(self.positions[:-1], self.positions[1:])
            )
        )

    def to_joint_trajectory(self) -> JointTrajectory:
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        traj.times = self.times
        traj.positions = self.positions
        traj.velocities = self.velocities
        traj.accelerations = self.accelerations
        return traj

    def __repr__(self) -> str:
        return (
            f"<SubTrajectory {self.comment or ''}: "
            f"{len(self.positions)} samples, {self.duration:.2f} s>"
        )


class StageSolution:
    """The output of one stage for one incoming start state."""

    def __init__(
        self,
        start: InterfaceState,
        end: InterfaceState,
        trajectory: SubTrajectory | None,
        cost: float = 0.0,
        comment: str = "",
        hold_duration: float = 0.0,
    ):
        self.start = start
        self.end = end
        self.trajectory = trajectory
        self.cost = float(cost)
        self.comment = comment
        self.hold_duration = float(hold_duration)

    @property
    def is_success(self) -> bool:
        return self.end is not None

    def __repr__(self) -> str:
        return f"<StageSolution {self.comment}: cost={self.cost:.4f}>"


# ============================================================================
#  STAGE
# ============================================================================


class Stage:
    """Base class for all stages.

    Subclasses implement :meth:`plan`, which turns an incoming
    :class:`InterfaceState` into one or more :class:`StageSolution`s.
    Generator stages (e.g. :class:`CurrentState`) ignore the incoming
    state and produce the starting state(s) of the task.
    """

    def __init__(self, name: str):
        self.name = name
        self._task = None

    # -- task context -------------------------------------------------------
    @property
    def task(self):
        return self._task

    def set_task(self, task) -> None:
        self._task = task

    @property
    def scene(self):
        return self._task.scene if self._task is not None else None

    @property
    def group(self) -> str:
        return self._task.group if self._task is not None else ""

    @property
    def base_link(self) -> str:
        return self._task.base_link if self._task is not None else ""

    @property
    def tip_frames(self) -> list[str]:
        return self._task.tip_frames if self._task is not None else []

    @property
    def tip_frame(self) -> str:
        frames = self.tip_frames
        return frames[0] if frames else ""

    # -- planning -----------------------------------------------------------
    def plan(self, start: InterfaceState) -> list[StageSolution]:
        """Produce solutions from an incoming start state."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement plan()"
        )

    def _apply(self, results: list["ExecResult"]) -> list["ExecResult"]:
        """Map a list of incoming execution results to outgoing results."""
        out = []
        for r in results:
            solutions = self.plan(r.end_state) or []
            for sol in solutions:
                if sol.end is None:
                    continue
                out.append(r.spawn(self, sol))
        return out

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"


# ============================================================================
#  CONTAINERS
# ============================================================================


class ContainerBase(Stage):
    """Base class for stages that own children."""

    def __init__(self, name: str, children: Iterable[Stage] | None = None):
        super().__init__(name)
        self._children: list[Stage] = []
        for child in children or ():
            self.add(child)

    def add(self, stage: Stage) -> Stage:
        """Append a child stage; returns it for chaining."""
        self._children.append(stage)
        stage.set_task(self._task if self._task is not None else self)
        return stage

    def set_task(self, task) -> None:
        self._task = task
        for child in self._children:
            child.set_task(task)

    def __getitem__(self, name: str) -> Stage:
        for child in self._children:
            if child.name == name:
                return child
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        try:
            self[name]
            return True
        except KeyError:
            return False

    def __iter__(self):
        return iter(self._children)

    def __len__(self) -> int:
        return len(self._children)


class SerialContainer(ContainerBase):
    """Runs children one after another; the end state of one feeds the next."""

    def _apply(self, results: list["ExecResult"]) -> list["ExecResult"]:
        for child in self._children:
            results = child._apply(results)
            if not results:
                return []
        return results


class FallbacksContainer(ContainerBase):
    """Tries children in order; keeps the first child that yields results."""

    def _apply(self, results: list["ExecResult"]) -> list["ExecResult"]:
        for child in self._children:
            out = child._apply(results)
            if out:
                return out
        return []


class AlternativesContainer(ContainerBase):
    """Tries every child; all successful results become branches."""

    def _apply(self, results: list["ExecResult"]) -> list["ExecResult"]:
        out: list[ExecResult] = []
        for child in self._children:
            out.extend(child._apply(results))
        return out


class ExecResult:
    """Internal bookkeeping while propagating through the stage tree."""

    __slots__ = ("end_state", "segments", "cost")

    def __init__(
        self,
        end_state: InterfaceState,
        segments: list[tuple[Stage, StageSolution]],
        cost: float,
    ):
        self.end_state = end_state
        self.segments = segments
        self.cost = float(cost)

    def spawn(self, stage: Stage, solution: StageSolution) -> "ExecResult":
        segments = list(self.segments)
        segments.append((stage, solution))
        return ExecResult(solution.end, segments, self.cost + solution.cost)


# ============================================================================
#  TASK SOLUTION
# ============================================================================


class TaskSolution:
    """A full solution of a :class:`Task`: one merged time-parameterized path."""

    def __init__(self, task: "Task", exec_result: ExecResult):
        self.task = task
        self.end_state = exec_result.end_state
        self.cost = exec_result.cost
        self.segments: list[tuple[Stage, StageSolution]] = exec_result.segments
        self.joint_names = task.joint_names
        self._merged: JointTrajectory | None = None
        self._boundaries: dict[str, int] = {}

    # -- merging ------------------------------------------------------------
    def merged_trajectory(self) -> JointTrajectory:
        """Concatenate the (timed) stage segments into one trajectory.

        Subsequent segments are shifted in time to start exactly where the
        previous one ended (their duplicated first sample is dropped), and
        :class:`stages.Hold` plateaus are inserted at the right boundaries.
        """
        if self._merged is not None:
            return self._merged

        from . import trajectory as _traj

        self._merged, self._boundaries = _traj.merge_timed(self)
        return self._merged

    @property
    def boundaries(self) -> dict[str, int]:
        if self._merged is None:
            self.merged_trajectory()
        return self._boundaries

    @property
    def num_waypoints(self) -> int:
        return len(self.merged_trajectory().positions)

    def to_joint_path(self) -> JointPath:
        from . import trajectory as _traj

        merged = self.merged_trajectory()
        path = JointPath()
        path.joint_names = merged.joint_names
        path.positions = merged.positions
        return path

    # -- post-processing ----------------------------------------------------
    def timed(self, options=None):
        """Time-parameterize this solution (merged trajectory)."""
        return self.merged_trajectory()

    def export(self, path: str, **kwargs):
        """Validate and export to ``.npz``."""
        from . import trajectory as _traj

        return _traj.export(self, path, **kwargs)

    def plot(self, **kwargs):
        from . import visualization as _viz

        return _viz.plot(self, **kwargs)

    def visualize(self, **kwargs):
        from . import visualization as _viz

        return _viz.visualize(self, **kwargs)

    def playback(self, **kwargs):
        from . import visualization as _viz

        return _viz.playback(self, **kwargs)

    def summary(self) -> None:
        """Print per-stage waypoint / cost information."""
        from . import trajectory as _traj

        _traj.summarize(self)

    def __repr__(self) -> str:
        return (
            f"<TaskSolution cost={self.cost:.4f} "
            f"samples={self.num_waypoints} stages={len(self.segments)}>"
        )


# ============================================================================
#  TASK
# ============================================================================


def _build_scene(name: str, model_data):
    """Build a robot_toolbox Scene from a ``RobotModelConfig``.

    Uses the same URDF/SRDF package resolution as the examples.
    Returns ``(scene, urdf_xml, srdf_xml, package_paths)``.
    """
    import xacro
    from pathlib import Path

    from robot_toolbox.core import Scene
    from robot_toolbox.example_models import get_package_share_dir

    urdf_xml = xacro.process_file(model_data.urdf_path).toxml()
    srdf_xml = xacro.process_file(model_data.srdf_path).toxml()

    urdf_dir = model_data.urdf_path.parent
    pkg = [get_package_share_dir(), str(urdf_dir), str(urdf_dir.parent)]
    # Ancestor directories of the URDF are package:// roots (e.g. the
    # ``<assets>/<pkg>/urdf/...`` layout in this repository). Pinocchio tries
    # each candidate until a ``package://<name>`` resolves, so extra entries
    # are harmless. This keeps the installed package independent of its own
    # ``__file__`` location.
    for ancestor in model_data.urdf_path.resolve().parents[1:4]:
        if str(ancestor) not in pkg:
            pkg.append(str(ancestor))
    scene = Scene(
        name,
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=pkg,
        yaml_config_path=model_data.yaml_config_path,
    )
    return scene, urdf_xml, srdf_xml, pkg


class Task(SerialContainer):
    """A complete robot task: a serial container of stages.

    ``Task`` is also the execution context: it owns the :class:`Scene`,
    the joint group, the end-effector frames and the initial configuration.
    Calling :meth:`plan` runs the stage tree and stores the resulting
    :class:`TaskSolution`\ s (best-first) in ``solutions``.

    Examples:
        task = Task(model_data=md, name="demo")
        task.add(stages.CurrentState("current"))
        task.add(stages.MoveTo("goal", target=pose))
        task.plan()

    Args:
        model_data: A ``RobotModelConfig`` (as returned by
            ``common.get_model_data()``).  Mutually exclusive with ``scene``.
        scene: A pre-built :class:`robot_toolbox.core.Scene`.  Mutually
            exclusive with ``model_data``.
        name: Task name.
        group: Joint group name.  Defaults to ``model_data.default_joint_group``.
        base_link: Base frame for Cartesian planning.  Defaults to
            ``model_data.base_link``.
        tip_frames: End-effector frame names.  Defaults to
            ``model_data.ee_names``.
        initial_config: Full starting joint configuration.  Defaults to the
            model's ``starting_joint_config``.
        dt: Control / output sample period (s).
        velocity_scale: Global velocity scale factor for TOPP-RA.
        acceleration_scale: Global acceleration scale factor for TOPP-RA.
    """

    def __init__(
        self,
        model_data=None,
        scene=None,
        name: str = "task",
        group: str = "",
        base_link: str = "",
        tip_frames: Sequence[str] | None = None,
        initial_config: np.ndarray | None = None,
        dt: float = 0.01,
        velocity_scale: float = 1.0,
        acceleration_scale: float = 1.0,
    ):
        super().__init__(name)
        if model_data is None and scene is None:
            raise ValueError("Task requires either model_data or scene")

        self._scene = scene
        self._model_data = model_data
        self._group = group or (model_data.default_joint_group if model_data else "")
        self._base_link = base_link or (model_data.base_link if model_data else "")
        self._tip_frames = list(tip_frames or (model_data.ee_names if model_data else []))
        self.dt = float(dt)
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)

        self.initial_config = (
            np.asarray(initial_config, dtype=float).copy()
            if initial_config is not None
            else None
        )
        self._solutions: list[TaskSolution] = []
        self.result: TaskSolution | None = None
        self.urdf_xml: str | None = None
        self.srdf_xml: str | None = None
        self.package_paths: list[str] = []

    # -- scene ---------------------------------------------------------------
    @property
    def scene(self):
        if self._scene is None:
            scene, urdf_xml, srdf_xml, pkg = _build_scene(
                f"{self.name}_scene", self._model_data
            )
            self._scene = scene
            self.urdf_xml = urdf_xml
            self.srdf_xml = srdf_xml
            self.package_paths = pkg
        return self._scene

    @property
    def model_data(self):
        return self._model_data

    @property
    def group(self) -> str:
        return self._group

    @group.setter
    def group(self, value: str) -> None:
        self._group = value

    @property
    def base_link(self) -> str:
        return self._base_link

    @base_link.setter
    def base_link(self, value: str) -> None:
        self._base_link = value

    @property
    def tip_frames(self) -> list[str]:
        return list(self._tip_frames)

    @tip_frames.setter
    def tip_frames(self, value) -> None:
        self._tip_frames = list(value)

    @property
    def joint_names(self) -> list[str]:
        return self.scene.getJointGroupInfo(self.group).joint_names

    def home_configuration(self) -> np.ndarray:
        """Full starting configuration for the model."""
        if self.initial_config is not None:
            return self.initial_config.copy()
        if self._model_data is not None:
            q_home = np.asarray(self._model_data.starting_joint_config)
            if len(q_home) == self.scene.getCurrentJointPositions().size:
                return q_home.copy()
        return self.scene.getCurrentJointPositions().copy()

    # -- planning ------------------------------------------------------------
    def plan(self):
        """Run the stage tree and produce best-first :class:`TaskSolution`\\ s."""
        scene = self.scene
        initial = InterfaceState(scene, self.home_configuration())
        results: list[ExecResult] = [ExecResult(initial, [], 0.0)]

        print(f"\n=== Task: {self.name} ===")
        print(f"  model: {self._model_data and type(self._model_data).__name__ or 'scene'}")
        print(f"  group: {self.group}, tip: {self.tip_frames}")

        for child in self._children:
            n_before = len(results)
            results = child._apply(results)
            n_after = len(results)
            print(
                f"  stage {child.name!r}: {n_before} state(s) -> "
                f"{n_after} solution(s)"
            )
            if not results:
                print(f"  !! Task aborted: no solutions after stage {child.name!r}")
                break

        self._solutions = [TaskSolution(self, r) for r in results]
        self._solutions.sort(key=lambda s: s.cost)
        self.result = self._solutions[0] if self._solutions else None

        if self._solutions:
            print(
                f"  OK: {len(self._solutions)} solution(s); "
                f"best cost={self.result.cost:.4f} "
                f"({self.result.num_waypoints} geometric waypoints)"
            )
        else:
            print("  FAILED: no valid solutions.")
        return self

    @property
    def solutions(self) -> list[TaskSolution]:
        return self._solutions

    def __getitem__(self, name: str) -> Stage:
        for child in self._children:
            if child.name == name:
                return child
        raise KeyError(name)
