#!/usr/bin/env python3
"""Viser 展示完整 lawnmower 轨迹 (真机数据回放)。"""
import sys, time
import numpy as np
import xacro
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

sys.path.insert(0, "/home/kaka/robot_toolbox/robot_toolbox_examples/python")
from common import ASSETS_DIR, get_home_configuration, get_model_data
from robot_toolbox.core import Scene
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.visualization import visualizePositionTrace

MODEL = "r1_pro_left"

def main():
    md = get_model_data()[MODEL]
    group = md.default_joint_group
    tip_frame = md.ee_names[0]
    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    pkg = [get_package_share_dir(), urdf_dir, str(ASSETS_DIR), str(ASSETS_DIR/"r1pro_robot_description")]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    scene = Scene("viz_lawn", urdf=urdf_xml, srdf=srdf_xml, package_paths=pkg, yaml_config_path=md.yaml_config_path)
    info = scene.getJointGroupInfo(group)
    joint_names = list(info.joint_names)
    q_home_full = get_home_configuration(scene, md)

    d = np.load("/home/kaka/robot_toolbox/robot_toolbox_examples/python/data_lawnmower.npz")
    q_real = d["q"]
    t = d["t"]
    print(f"加载 lawnmower 轨迹: {len(q_real)} 点, {t[-1]:.1f}s")

    def fk_tip(q_arm):
        scene.setJointPositions(scene.toFullJointPositions(group, np.asarray(q_arm)))
        return scene.forwardKinematics(scene.getCurrentJointPositions(), tip_frame, "torso_link4")[:3, 3]

    # 末端轨迹
    real_world = []
    for qi in q_real:
        p = fk_tip(qi)
        real_world.append(p)
    real_world = np.array(real_world)
    print(f"末端轨迹范围: x[{real_world[:,0].min():.2f},{real_world[:,0].max():.2f}] y[{real_world[:,1].min():.2f},{real_world[:,1].max():.2f}] z[{real_world[:,2].min():.2f},{real_world[:,2].max():.2f}]")

    # 初始化 Viser
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision = pin.buildGeomFromUrdfString(model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg)
    visual = pin.buildGeomFromUrdfString(model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg)
    viz = ViserVisualizer(model_pin, collision, visual)
    viz.initViewer(open=True, loadModel=True, host="localhost", port="8000")
    viz.display(q_home_full)
    scene.setJointPositions(q_home_full)

    world_T = scene.forwardKinematics(q_home_full, "torso_link4")
    real_world_full = np.array([(world_T @ np.append(p, 1.0))[:3] for p in real_world])
    visualizePositionTrace(
        viz, real_world_full,
        trace_name="/lawn_path", waypoint_root="/lawn_wp",
        trace_color=(60, 60, 255), waypoint_color=(60, 60, 255),
        line_width=4.0, waypoint_radius=0.002,
    )

    print("播放真机 lawnmower 轨迹... Ctrl+C 退出")
    try:
        while True:
            for qi in q_real[::2]:
                viz.display(scene.toFullJointPositions(group, qi))
                time.sleep(0.05)
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()