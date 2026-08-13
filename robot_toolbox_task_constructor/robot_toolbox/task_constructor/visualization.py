"""Visualization for task solutions: matplotlib plots and Viser replay.

Reuses the helper functions from the robot_toolbox examples: the reference
target poses are shown in green, the planned trajectory in red.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

from robot_toolbox.visualization import (
    plotJointTrajectory,
    visualizeJointTrajectory,
    visualizePositionTrace,
)

from .core import TaskSolution
from .trajectory import load_trajectory_from_npz


# ============================================================================
#  REFERENCE PATH
# ============================================================================


def _reference_tforms(solution: TaskSolution) -> list[np.ndarray]:
    """World-frame target poses contributed by the task's motion stages."""
    task = solution.task
    scene = task.scene
    world_T_base = scene.forwardKinematics(task.home_configuration(), task.base_link)
    tforms = []
    for stage, _ in solution.segments:
        targets = getattr(stage, "waypoints", None)
        if targets is None:
            target = getattr(stage, "target", None)
            if target is not None:
                targets = [target]
        if not targets:
            continue
        for t in targets:
            t = np.asarray(t)
            if t.shape == (4, 4):
                tforms.append(world_T_base @ t)
    return tforms


# ============================================================================
#  PLOT
# ============================================================================


def plot(
    solution: TaskSolution,
    traj=None,
    positions: bool = True,
    velocities: bool = True,
    accelerations: bool = True,
    title: str | None = None,
    show: bool = True,
):
    """Plot the time-parameterized joint trajectory of ``solution``.

    Returns the trajectory that was plotted (time-parameterized on demand).
    """
    if traj is None:
        traj = solution.merged_trajectory()
    task = solution.task
    plotJointTrajectory(
        traj,
        task.scene,
        group_name=task.group,
        title=title or f"{task.name} — joint trajectory",
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )
    if show:
        plt.ion()
        plt.show(block=False)
        plt.pause(0.2)
    return traj


# ============================================================================
#  VISER
# ============================================================================


def _build_pin_models(solution: TaskSolution):
    task = solution.task
    urdf_xml, _, pkg = task.urdf_xml, task.srdf_xml, task.package_paths
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg
    )
    visual_model = pin.buildGeomFromUrdfString(
        model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg
    )
    return model_pin, collision_model, visual_model


def _load_scene_geometry(viz, model_pin, scene_geometry):
    """Render user-defined table/object geometry in the Viser viewer.

    ``scene_geometry`` is a list of dicts, one per body::

        {"name": str, "type": "box" | "cylinder", "size": [..],
         "tform": 4x4, "color": RGBA}
    """
    if not scene_geometry:
        return
    try:
        import coal
    except ImportError:
        import hppfcl as coal
    universe_id = model_pin.getFrameId("universe")
    for spec in scene_geometry:
        name = spec["name"]
        size = np.asarray(spec["size"], dtype=float)
        gtype = spec.get("type")
        if gtype == "box":
            # coal.Box takes full extents; the viewer multiplies halfSide by 2.
            geom = coal.Box(size[0], size[1], size[2])
        elif gtype == "cylinder":
            # coal.Cylinder(radius, full_length); the viewer doubles halfLength.
            geom = coal.Cylinder(size[0], size[1])
        else:
            continue
        tform = np.asarray(spec["tform"], dtype=float)
        gobj = pin.GeometryObject(name, universe_id, pin.SE3(tform), geom)
        gobj.meshColor = np.asarray(spec.get("color", (0.8, 0.8, 0.8, 0.7)), dtype=float)
        viz.loadViewerGeometryObject(gobj, prefix="/scene")
        # loadViewerGeometryObject creates the node at the origin; apply the
        # requested placement explicitly.
        node = viz.frames[f"/scene/{name}"]
        node.position = tform[:3, 3]
        node.wxyz = pin.Quaternion(tform[:3, :3]).coeffs()[[3, 0, 1, 2]]


def _maybe_relocate_scene(viz, solution, scene_geometry, idx, q_play):
    """Animate "attached" scene geometry (the picked object) during playback.

    A geometry spec with an ``attach`` dict follows the end-effector from the
    grasp stage until it is released at the place stage::

        {"attach": {"at_stage": "grasp object", "release_stage": "lower object",
                    "offset": [0, 0, -0.06], "tform": place_tform}}

    Before the grasp it stays at its spawned ``tform``; after the release it
    stays at ``attach["tform"]``; in between it tracks the hand so the object
    visibly moves with the gripper.
    """
    task = solution.task
    scene = task.scene
    bounds = solution.boundaries
    for spec in scene_geometry or []:
        attach = spec.get("attach")
        if not attach:
            continue
        node = viz.frames.get(f"/scene/{spec['name']}")
        if node is None:
            continue
        grasp_idx = bounds.get(attach["at_stage"], float("inf"))
        release_idx = bounds.get(attach["release_stage"], float("inf"))
        if idx < grasp_idx:
            tform = np.asarray(spec["tform"], dtype=float)
        elif idx >= release_idx:
            tform = np.asarray(attach["tform"], dtype=float)
        else:
            # Grasped: the object sits at a fixed offset behind the hand frame.
            T_hand = scene.forwardKinematics(q_play, task.tip_frame, "base_link")
            tform = T_hand @ np.append(np.asarray(attach["offset"], dtype=float), 1.0)
            node.position = tform[:3]
            continue  # keep the object's own (axis-aligned) orientation
        node.position = tform[:3, 3]
        node.wxyz = pin.Quaternion(tform[:3, :3]).coeffs()[[3, 0, 1, 2]]


def visualize(
    solution: TaskSolution,
    traj=None,
    host: str = "localhost",
    port: str = "8000",
    show_reference: bool = True,
    name_prefix: str = "/actual_path",
    load_from: str | None = None,
    scene_geometry: list | None = None,
):
    """Open a Viser viewer showing the reference path and planned trajectory.

    Args:
        solution: The task solution.
        traj: Optional pre-computed trajectory; computed if not given.
        host: Viser host.
        port: Viser port.
        show_reference: Draw green reference target poses.
        name_prefix: Viser node prefix for the actual path.
        load_from: Optional ``.npz`` path to replay instead of the in-memory
            trajectory (keeps execution and visualization identical).
        scene_geometry: Optional list of ``{name, type, size, tform, color}``
            dicts describing table/object geometry to render in the viewer.

    Returns:
        ``(viz, traj)`` for use with :func:`playback`.
    """
    task = solution.task
    if traj is None:
        traj = load_trajectory_from_npz(load_from) if load_from else solution.merged_trajectory()

    model_pin, collision_model, visual_model = _build_pin_models(solution)
    viz = ViserVisualizer(model_pin, collision_model, visual_model)
    viz.initViewer(open=True, loadModel=True, host=host, port=port)
    _load_scene_geometry(viz, model_pin, scene_geometry)
    viz.display(task.home_configuration())

    if show_reference:
        reference = _reference_tforms(solution)
        if reference:
            positions = np.array([t[:3, 3] for t in reference])
            visualizePositionTrace(
                viz,
                positions,
                trace_name=f"/reference_path/{task.tip_frame}",
                waypoint_root=f"/reference_waypoints/{task.tip_frame}",
                trace_color=(40, 180, 40),
                waypoint_color=(40, 180, 40),
                line_width=4.0,
                waypoint_radius=0.0025,
            )

    visualizeJointTrajectory(
        viz,
        task.scene,
        traj,
        task.tip_frames,
        color=(220, 40, 40),
        name=name_prefix,
    )
    return viz, traj


def playback(
    solution: TaskSolution,
    traj=None,
    viz=None,
    dt: float | None = None,
    scene_geometry: list | None = None,
    repeats: int | None = None,
):
    """Play ``traj`` back in the Viser viewer at recorded timing.

    Args:
        solution: The task solution (provides the scene).
        traj: Optional pre-computed trajectory; computed if not given.
        viz: A Viser visualizer (from :func:`visualize`); a fresh viewer is
            opened if not given.
        dt: Fallback control period for the final sample (defaults to task dt).
        scene_geometry: Optional geometry list passed to :func:`visualize` when
            opening a fresh viewer; also used to make the picked object follow
            the end-effector during playback.
        repeats: Number of times to play the trajectory before returning.
            ``None`` (default) loops forever until Ctrl+C; pass ``1`` to play
            once and return so scripts do not block indefinitely.
    """
    task = solution.task
    if traj is None:
        traj = solution.merged_trajectory()
    if viz is None:
        viz, _ = visualize(solution, traj, scene_geometry=scene_geometry)
    dt = dt or task.dt

    print("\nPlaying back trajectory in Viser. Ctrl+C to exit.")
    from .trajectory import expand_to_full

    reference_full = task.home_configuration()
    count = 0
    try:
        while repeats is None or count < repeats:
            for i in range(len(traj.positions)):
                t_start = time.perf_counter()
                q_play = expand_to_full(
                    task.scene, traj.joint_names, traj.positions[i], reference_full
                )
                _maybe_relocate_scene(viz, solution, scene_geometry, i, q_play)
                viz.display(q_play)
                if i + 1 < len(traj.times):
                    sleep_dt = traj.times[i + 1] - traj.times[i]
                else:
                    sleep_dt = dt
                elapsed = time.perf_counter() - t_start
                time.sleep(max(0.0, sleep_dt - elapsed))
            count += 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
