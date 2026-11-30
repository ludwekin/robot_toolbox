#!/usr/bin/env python3
"""
用 robot_toolbox + Viser 可视化对比: 真机4段实际轨迹 vs pts[0]-pts[1]理想直线。

显示:
  - 真机实际末端轨迹 (红色, 来自 /hdas 反馈 FK)
  - 理想直线 pts[0]->pts[1] (绿色 trace)
  - 回放动画: 真机关节序列 vs 理想直线插值

用法: PYTHONPATH="" pixi run python viz_4seg_compare.py
"""
import sys, time
import numpy as np
import xacro
import pinocchio as pin
from pinocchio.visualize import ViserVisualizer

sys.path.insert(0, "/home/kaka/robot_toolbox/robot_toolbox_examples/python")
from common import ASSETS_DIR, get_home_configuration, get_model_data
from robot_toolbox.core import Scene, JointTrajectory
from robot_toolbox.example_models import get_package_share_dir
from robot_toolbox.visualization import visualizeJointTrajectory, visualizePositionTrace

MODEL = "r1_pro_left"

def main():
    # 加载模型
    md = get_model_data()[MODEL]
    group = md.default_joint_group
    tip_frame = md.ee_names[0]
    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    pkg = [get_package_share_dir(), urdf_dir, str(ASSETS_DIR), str(ASSETS_DIR/"r1pro_robot_description")]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    scene = Scene("viz4seg", urdf=urdf_xml, srdf=srdf_xml, package_paths=pkg, yaml_config_path=md.yaml_config_path)
    info = scene.getJointGroupInfo(group)
    joint_names = list(info.joint_names)
    q_home_full = get_home_configuration(scene, md)

    # 加载真机 4 段数据
    d = np.load("/home/kaka/Desktop/galaxea_opensource/scripts/data_4seg_converge.npz")
    q_real = d["q"]       # (N,7) 真机反馈关节
    pts = d["pts"]        # (5,7) 路点
    t = d["t"]

    # 路点 -> 末端位置 (用 scene FK)
    def fk_tip(q_arm):
        scene.setJointPositions(scene.toFullJointPositions(group, np.asarray(q_arm)))
        return scene.forwardKinematics(scene.getCurrentJointPositions(), tip_frame, "torso_link4")[:3, 3]

    way_pos = np.array([fk_tip(p) for p in pts])
    p0, p4 = way_pos[0], way_pos[-1]
    print("pts[0] 末端:", np.round(p0, 3))
    print("pts[4] 末端:", np.round(p4, 3))

    # 理想直线: pts[0] -> pts[4] 全程首尾直线
    n_line = 50
    line_world = np.array([p0 + (p4-p0)*s for s in np.linspace(0, 1, n_line)])
    # 理想直线的关节序列 (线性插值 pts[0]->pts[4])
    q_line = np.array([pts[0] + (pts[-1]-pts[0])*s for s in np.linspace(0, 1, 30)])

    # 初始化 Viser
    model_pin = pin.buildModelFromXML(urdf_xml, mimic=True)
    collision = pin.buildGeomFromUrdfString(model_pin, urdf_xml, pin.GeometryType.COLLISION, package_dirs=pkg)
    visual = pin.buildGeomFromUrdfString(model_pin, urdf_xml, pin.GeometryType.VISUAL, package_dirs=pkg)
    viz = ViserVisualizer(model_pin, collision, visual)
    viz.initViewer(open=True, loadModel=True, host="localhost", port="8000")
    viz.display(q_home_full)
    scene.setJointPositions(q_home_full)

    # 世界变换 (torso_link4 -> world, 简化: 用 home FK)
    world_T = scene.forwardKinematics(q_home_full, "torso_link4")

    # 理想直线 trace (绿色)
    line_world_pts = np.array([(world_T @ np.append(p, 1.0))[:3] for p in line_world])
    visualizePositionTrace(
        viz, line_world_pts,
        trace_name="/ideal_line", waypoint_root="/ideal_wp",
        trace_color=(40, 200, 40), waypoint_color=(40, 200, 40),
        line_width=4.0, waypoint_radius=0.004,
    )

    # 真机实际末端轨迹 trace (蓝色, 从反馈关节 FK)
    real_world = []
    for qi in q_real[::2]:
        p = fk_tip(qi)
        real_world.append((world_T @ np.append(p, 1.0))[:3])
    real_world = np.array(real_world)
    visualizePositionTrace(
        viz, real_world,
        trace_name="/real_path", waypoint_root="/real_wp",
        trace_color=(60, 60, 255), waypoint_color=(60, 60, 255),
        line_width=3.0, waypoint_radius=0.002,
    )

    # 关节轨迹: 真机实际 (红色) 和 理想直线 (橙色)
    traj_real = JointTrajectory()
    traj_real.joint_names = joint_names
    traj_real.times = list(range(len(q_real)))
    traj_real.positions = [np.asarray(q) for q in q_real]
    traj_real.velocities = []; traj_real.accelerations = []
    visualizeJointTrajectory(viz, scene, traj_real, [tip_frame], color=(220, 40, 40), name="/actual_path")

    traj_line = JointTrajectory()
    traj_line.joint_names = joint_names
    traj_line.times = list(range(len(q_line)))
    traj_line.positions = [np.asarray(q) for q in q_line]
    traj_line.velocities = []; traj_line.accelerations = []
    visualizeJointTrajectory(viz, scene, traj_line, [tip_frame], color=(255, 140, 0), name="/ideal_path")

    # 回放动画: 真机 (蓝机器人) 和 理想 (交替)
    print("播放真机轨迹... 按 Ctrl+C 退出")
    try:
        while True:
            for qi in q_real[::2]:
                viz.display(scene.toFullJointPositions(group, qi))
                time.sleep(0.03)
            time.sleep(0.5)
            # 理想直线回放
            for qi in q_line:
                viz.display(scene.toFullJointPositions(group, qi))
                time.sleep(0.1)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()