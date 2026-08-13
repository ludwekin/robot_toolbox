"""Post-processing for task solutions: segment merging, holds, export.

Each stage produces a *time-parameterized* segment (:class:`SubTrajectory`).
This module concatenates those segments into one continuous trajectory
(continuity-preserving, holds inserted), validates joint limits and exports
the result to ``.npz`` — the single source of truth used both for real-robot
execution and Viser replay.
"""

from __future__ import annotations

import numpy as np

from robot_toolbox.core import JointPath, JointTrajectory
from robot_toolbox.toppra import (
    PathParameterizerTOPPRA,
    TOPPRAOptions,
    SplineFittingMode,
)

from .core import TaskSolution


# ============================================================================
#  MERGING
# ============================================================================


def _union_joint_names(task, segments) -> list[str]:
    """Merged joint order: the task group's joints, then any joints that
    other motion stages move (e.g. the gripper), in first-seen order."""
    union = list(task.joint_names)
    for stage, sol in segments:
        sub = sol.trajectory
        if sub is None or sub.is_identity:
            continue
        for name in sub.joint_names:
            if name not in union:
                union.append(name)
    return union


def _joint_q_index(scene, name: str) -> int:
    """Full-configuration index of a single-DOF joint."""
    idx = scene.getJointPositionIndices([name])
    if len(idx) != 1:
        raise ValueError(f"joint {name!r} has {len(idx)} position DOF; cannot merge")
    return int(idx[0])


def _expand_positions(
    p_raw, sub_joint_names, sol, union, name_to_col, name_to_qidx
) -> np.ndarray:
    """Map a group-space segment's positions into the union joint space.

    Joints not part of the segment keep the value they had in the segment's
    start state (carried through the InterfaceState chain).
    """
    ref = np.array([sol.start.q[name_to_qidx[j]] for j in union])
    cols = np.array([name_to_col[j] for j in sub_joint_names], dtype=int)
    out = np.empty((len(p_raw), len(union)))
    for i, x in enumerate(p_raw):
        row = ref.copy()
        row[cols] = np.asarray(x)
        out[i] = row
    return out


def _expand_derivatives(d_raw, sub_joint_names, union, name_to_col) -> np.ndarray:
    """Map a group-space segment's velocities/accelerations into the union
    joint space; joints outside the segment are stationary (zero)."""
    cols = np.array([name_to_col[j] for j in sub_joint_names], dtype=int)
    out = np.zeros((len(d_raw), len(union)))
    out[:, cols] = np.asarray(d_raw)
    return out


def _time_parameterize_segment(
    solution: TaskSolution,
    joint_names: list[str],
    positions: list[np.ndarray],
    dt: float,
):
    """Time-parameterize a geometric-only segment with TOPP-RA."""
    path = JointPath()
    path.joint_names = joint_names
    path.positions = positions
    toppra = PathParameterizerTOPPRA(solution.task.scene, solution.task.group)
    opts = TOPPRAOptions(
        dt=dt,
        mode=SplineFittingMode.Hermite,
        velocity_scale=solution.task.velocity_scale,
        acceleration_scale=solution.task.acceleration_scale,
    )
    traj = toppra.generate(path, opts)
    return np.asarray(traj.times), list(traj.positions), list(traj.velocities), list(traj.accelerations)


def _linear_time(positions: list[np.ndarray], dt: float):
    """Safety-net timing for untimed segments of unknown joint groups."""
    n = len(positions)
    if n < 2:
        zero = [np.zeros_like(positions[0])] if positions else []
        return np.array([0.0]), list(positions), zero, list(zero)
    times = np.arange(n) * dt
    velocities = [np.zeros_like(positions[0])]
    for i in range(1, n):
        velocities.append((np.asarray(positions[i]) - np.asarray(positions[i - 1])) / dt)
    accelerations = [np.zeros_like(positions[0])] * n
    return times, list(positions), velocities, accelerations


def merge_timed(solution: TaskSolution):
    """Concatenate timed stage segments into one ``JointTrajectory``.

    Segments may live in different joint groups (e.g. the arm and the
    gripper); they are merged into a common "union" joint space so the
    exported trajectory commands every joint the task moves.

    Returns ``(trajectory, boundaries)`` where ``boundaries`` maps each
    motion stage's name to the sample index where its segment ends.
    """
    task = solution.task
    dt = task.dt
    union = _union_joint_names(task, solution.segments)
    scene = task.scene
    name_to_col = {n: i for i, n in enumerate(union)}
    name_to_qidx = {n: _joint_q_index(scene, n) for n in union}

    mt: list[float] = []
    mp: list[np.ndarray] = []
    mv: list[np.ndarray] = []
    ma: list[np.ndarray] = []
    boundaries: dict[str, int] = {}
    offset = 0.0

    for stage, sol in solution.segments:
        sub = sol.trajectory
        if sub is None or sub.is_identity:
            continue

        p_raw = list(sub.positions)
        if len(sub.times) != len(p_raw):
            if sub.joint_names == task.joint_names:
                t, p_raw, v_raw, a_raw = _time_parameterize_segment(
                    solution, sub.joint_names, p_raw, dt
                )
            else:
                t, p_raw, v_raw, a_raw = _linear_time(p_raw, dt)
        else:
            t = np.asarray(sub.times, dtype=float)
            v_raw = list(sub.velocities) if sub.velocities else None
            a_raw = list(sub.accelerations) if sub.accelerations else None

        if not p_raw:
            continue

        p = _expand_positions(p_raw, sub.joint_names, sol, union, name_to_col, name_to_qidx)
        v = _expand_derivatives(v_raw, sub.joint_names, union, name_to_col) if v_raw else np.zeros_like(p)
        a = _expand_derivatives(a_raw, sub.joint_names, union, name_to_col) if a_raw else np.zeros_like(p)

        # Drop the duplicated first sample if it coincides with the previous end.
        if mp and np.linalg.norm(p[0] - mp[-1]) < 1e-6:
            t, p, v, a = t[1:], p[1:], v[1:], a[1:]
        if len(p) == 0:
            continue

        if not mt:
            t = t - t[0]
        else:
            t = t + (offset - t[0])

        mt.extend(t.tolist())
        mp.extend([r for r in p])
        mv.extend([r for r in v])
        ma.extend([r for r in a])
        offset = float(mt[-1])
        boundaries[stage.name] = len(mp) - 1

    traj = JointTrajectory()
    traj.joint_names = list(union)
    traj.times = mt
    traj.positions = mp
    traj.velocities = mv
    traj.accelerations = ma

    traj = insert_holds(traj, solution, dt, boundaries)
    return traj, boundaries


def _compute_boundaries(solution: TaskSolution) -> dict[str, int]:
    """Sample index where each motion stage's segment ends (no merging).

    Mirrors ``merge_timed``: segments are expanded to the union joint space
    so the duplicated-first-sample test is consistent across joint groups.
    """
    task = solution.task
    union = _union_joint_names(task, solution.segments)
    scene = task.scene
    name_to_col = {n: i for i, n in enumerate(union)}
    name_to_qidx = {n: _joint_q_index(scene, n) for n in union}

    boundaries: dict[str, int] = {}
    count = 0
    prev_end = None
    for stage, sol in solution.segments:
        sub = sol.trajectory
        if sub is None or sub.is_identity:
            continue
        p = _expand_positions(
            list(sub.positions), sub.joint_names, sol, union, name_to_col, name_to_qidx
        )
        n = len(p)
        if count and prev_end is not None and np.linalg.norm(p[0] - prev_end) < 1e-6:
            n -= 1
        if n <= 0:
            continue
        count += n
        prev_end = p[-1]
        boundaries[stage.name] = count - 1
    return boundaries


# ============================================================================
#  HOLDS
# ============================================================================


def insert_holds(
    traj: JointTrajectory,
    solution: TaskSolution,
    dt: float,
    boundaries: dict[str, int] | None = None,
) -> JointTrajectory:
    """Insert zero-velocity holds at the boundaries requested by Hold stages."""
    if boundaries is None:
        boundaries = _compute_boundaries(solution)
    result = traj
    hold_points = _collect_holds(solution)
    for stage_name, duration in reversed(hold_points):
        index = boundaries.get(stage_name)
        if index is None or index < 0:
            continue
        result = _insert_hold(result, duration, dt, index)
    return result


def _collect_holds(solution: TaskSolution) -> list[tuple[str, float]]:
    """Return [(previous_stage_name, duration)] for every Hold stage."""
    holds = []
    last_motion = ""
    for stage, sol in solution.segments:
        if sol.hold_duration and sol.hold_duration > 0.0:
            holds.append((last_motion, sol.hold_duration))
        elif sol.trajectory is not None and not sol.trajectory.is_identity:
            last_motion = stage.name
    return holds


def _insert_hold(
    traj: JointTrajectory,
    hold_duration: float,
    dt: float,
    hold_index: int,
) -> JointTrajectory:
    """Insert a zero-velocity hold after sample ``hold_index``."""
    if hold_index < 0 or hold_index >= len(traj.positions):
        return traj

    n_hold = max(1, int(round(hold_duration / dt)))
    hold_pos = np.asarray(traj.positions[hold_index]).copy()
    hold_vel = np.zeros_like(hold_pos)
    hold_acc = np.zeros_like(hold_pos)

    # NOTE: JointTrajectory getters return copies, so build plain lists and
    # assign them wholesale rather than extending in place.
    times = list(traj.times[: hold_index + 1])
    positions = list(traj.positions[: hold_index + 1])
    velocities = list(traj.velocities[: hold_index + 1])
    accelerations = list(traj.accelerations[: hold_index + 1])

    t0 = traj.times[hold_index]
    for i in range(1, n_hold + 1):
        times.append(t0 + i * dt)
        positions.append(hold_pos.copy())
        velocities.append(hold_vel.copy())
        accelerations.append(hold_acc.copy())

    time_shift = n_hold * dt
    for i in range(hold_index + 1, len(traj.times)):
        times.append(traj.times[i] + time_shift)
        positions.append(traj.positions[i])
        velocities.append(traj.velocities[i])
        accelerations.append(traj.accelerations[i])

    result = JointTrajectory()
    result.joint_names = list(traj.joint_names)
    result.times = times
    result.positions = positions
    result.velocities = velocities
    result.accelerations = accelerations
    return result


# ============================================================================
#  VALIDATION
# ============================================================================


def _joint_limit_vectors(scene, joint_names: list[str]):
    """Per-joint velocity and acceleration limits for the merged joints."""
    max_vel = np.hstack(
        [scene.getJointInfo(n).limits.max_velocity for n in joint_names]
    )
    max_acc = np.hstack(
        [scene.getJointInfo(n).limits.max_acceleration for n in joint_names]
    )
    return max_vel, max_acc


def _rows_to_full(scene, joint_names: list[str], rows: np.ndarray, reference_full) -> np.ndarray:
    """Map merged (union-space) rows back to full configurations."""
    idx = scene.getJointPositionIndices(joint_names)
    if rows.ndim == 1:
        q = reference_full.copy()
        q[idx] = rows
        return q
    out = np.repeat(reference_full[None, :], len(rows), axis=0)
    out[:, idx] = rows
    return out


def expand_to_full(scene, joint_names, row, reference_full) -> np.ndarray:
    """Map a merged (union-space) row to a full joint configuration.

    ``reference_full`` supplies the value of joints the task does not move
    (e.g. the base or the other arm); typically the task's home config.
    """
    return _rows_to_full(scene, list(joint_names), np.asarray(row), np.asarray(reference_full))


def validate_limits(solution: TaskSolution, traj: JointTrajectory) -> tuple[bool, list[int]]:
    """Validate all waypoints against joint position/velocity/acceleration limits.

    Returns ``(all_valid, violating_indices)``.
    """
    scene = solution.task.scene
    joint_names = list(traj.joint_names)
    q_full_ref = solution.task.home_configuration()
    max_vel, max_acc = _joint_limit_vectors(scene, joint_names)

    all_valid = True
    violating = []

    # Cache the C++ property lists once — each JointTrajectory getter call
    # re-extracts the full list from the C++ layer (~1 ms/call), so accessing
    # them per-iteration over thousands of waypoints dominates runtime.
    positions = traj.positions
    velocities = traj.velocities
    accelerations = traj.accelerations

    for i in range(len(positions)):
        pos = np.asarray(positions[i])
        q_full = _rows_to_full(scene, joint_names, pos, q_full_ref)
        if not scene.isValidConfiguration(q_full):
            all_valid = False
            violating.append(i)
            continue
        if i < len(velocities):
            vel = np.asarray(velocities[i])
            if np.any(np.abs(vel) > max_vel * 1.001):
                all_valid = False
                if i not in violating:
                    violating.append(i)
        if i < len(accelerations):
            acc = np.asarray(accelerations[i])
            if np.any(np.abs(acc) > max_acc * 1.001):
                all_valid = False
                if i not in violating:
                    violating.append(i)
    return all_valid, violating


def scale_to_limits(solution: TaskSolution, traj: JointTrajectory) -> JointTrajectory:
    """Stretch the time axis so velocity/acceleration limits are respected.

    Returns the original trajectory if it already satisfies the limits.
    """
    scene = solution.task.scene
    joint_names = list(traj.joint_names)
    max_vel, max_acc = _joint_limit_vectors(scene, joint_names)

    vel_arr = np.vstack([np.asarray(v) for v in traj.velocities])
    acc_arr = np.vstack([np.asarray(a) for a in traj.accelerations])

    max_vel_ratio = float(np.max(np.abs(vel_arr) / max_vel))
    max_acc_ratio = float(np.max(np.abs(acc_arr) / max_acc))
    k_vel = max_vel_ratio if max_vel_ratio > 1.0 else 1.0
    k_acc = np.sqrt(max_acc_ratio) if max_acc_ratio > 1.0 else 1.0
    k = max(k_vel, k_acc)
    if k <= 1.0:
        return traj

    print(f"  Scaling trajectory by {k:.3f}x to respect joint limits")
    scaled = JointTrajectory()
    scaled.joint_names = traj.joint_names
    scaled.times = (np.array(traj.times) * k).tolist()
    scaled.positions = traj.positions
    scaled.velocities = [np.asarray(v) / k for v in traj.velocities]
    scaled.accelerations = [np.asarray(a) / (k * k) for a in traj.accelerations]
    return scaled


# ============================================================================
#  NPZ I/O
# ============================================================================


def trajectory_to_arrays(traj: JointTrajectory):
    """Convert a JointTrajectory to ``(times, positions, velocities, accels)``."""
    positions = np.vstack([np.asarray(p) for p in traj.positions])
    velocities = (
        np.vstack([np.asarray(v) for v in traj.velocities])
        if traj.velocities
        else np.zeros_like(positions)
    )
    accelerations = (
        np.vstack([np.asarray(a) for a in traj.accelerations])
        if traj.accelerations
        else np.zeros_like(positions)
    )
    return np.array(traj.times), positions, velocities, accelerations


def save_trajectory_npz(path: str, traj: JointTrajectory, dt: float) -> None:
    """Save a time-parameterized trajectory to ``.npz``."""
    times, positions, velocities, accelerations = trajectory_to_arrays(traj)
    peak_v = float(np.max(np.abs(velocities))) if velocities.size else 0.0
    np.savez(
        path,
        times=times,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        dt=np.array(dt),
        joint_names=np.array(traj.joint_names),
        peak_velocity=np.array(peak_v),
    )


def load_trajectory_from_npz(path: str) -> JointTrajectory:
    """Reload a trajectory saved by :func:`save_trajectory_npz`."""
    data = np.load(path)
    traj = JointTrajectory()
    traj.joint_names = list(data["joint_names"])
    traj.times = data["times"].tolist()
    traj.positions = [data["positions"][i] for i in range(len(data["positions"]))]
    traj.velocities = [data["velocities"][i] for i in range(len(data["velocities"]))]
    traj.accelerations = [
        data["accelerations"][i] for i in range(len(data["accelerations"]))
    ]
    return traj


# ============================================================================
#  HIGH-LEVEL FLOW
# ============================================================================


def export(
    solution: TaskSolution,
    path: str,
    validate: bool = True,
    abort_on_violation: bool = True,
    **kwargs,
) -> JointTrajectory:
    """Merge, optionally validate, and export ``solution`` to ``.npz``.

    Args:
        solution: The task solution to export.
        path: Output ``.npz`` path.
        validate: Validate joint limits (and scale to satisfy them).
        abort_on_violation: Exit if validation fails even after scaling.
        **kwargs: Unused; kept for API compatibility.

    Returns:
        The merged trajectory (also used for plotting/replay).
    """
    traj = solution.merged_trajectory()

    print(f"\n=== Merged trajectory ===")
    print(f"  {len(traj.times)} steps, {traj.times[-1]:.2f} s")

    if validate:
        print("=== Joint limit validation ===")
        traj = scale_to_limits(solution, traj)
        all_valid, violating = validate_limits(solution, traj)
        if all_valid:
            print("  All waypoints within joint position/velocity/acceleration limits.")
        else:
            print(f"  WARNING: {len(violating)} waypoint(s) violate joint limits!")
            for idx in violating[:10]:
                print(f"    Index {idx} (t={traj.times[idx]:.2f}s)")
            if len(violating) > 10:
                print(f"    ... and {len(violating) - 10} more")
            if abort_on_violation:
                import sys

                print("  Aborting due to joint limit violations.")
                sys.exit(1)

    save_trajectory_npz(path, traj, solution.task.dt)
    _, positions, velocities, _ = trajectory_to_arrays(traj)
    print(f"=== Exported trajectory ===")
    print(f"  Total: {len(traj.times)} steps, {traj.times[-1]:.1f} s")
    print(f"  Peak velocity: {float(np.max(np.abs(velocities))):.3f} rad/s")
    print(f"  Saved to {path}")
    return traj


def summarize(solution: TaskSolution) -> None:
    """Print per-stage information for a solution."""
    print(f"\n=== Solution summary (cost={solution.cost:.4f}) ===")
    for stage, sol in solution.segments:
        sub = sol.trajectory
        if sub is None or sub.is_identity:
            detail = ""
            if sol.hold_duration:
                detail = f" (hold {sol.hold_duration:.2f}s)"
            elif sol.comment:
                detail = f" ({sol.comment})"
            print(f"  {stage.name:<24s} no motion{detail}")
        else:
            print(
                f"  {stage.name:<24s} {len(sub.positions):>5d} samples "
                f"({sub.duration:6.2f}s)"
            )
