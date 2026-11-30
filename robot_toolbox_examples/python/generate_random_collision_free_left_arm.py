#!/usr/bin/env python3
"""
为 R1 Pro 左臂生成 N 组完全随机且无自碰撞的 7 关节配置。

左臂 7 个关节 (left_arm_joint1..7) 在各关节限位内按均匀分布完全随机采样,
其余关节 (底盘/躯干/右臂/夹爪) 保持 SRDF 起始构型不变;
每次采样后用 Scene.hasCollisions() 做自碰撞检查 (含左臂 vs 躯干/右臂),
只保留零碰撞的构型, 直到收齐 N 组。

Usage:
    pixi run python generate_random_collision_free_left_arm.py --count 100
"""

import argparse
import time
from pathlib import Path

import numpy as np
import xacro

from common import ASSETS_DIR, get_model_data
from robot_toolbox.core import Scene
from robot_toolbox.example_models import get_package_share_dir

ROOT = Path(__file__).resolve().parents[2]

JOINT_LIMITS = [
    (-4.4506, 1.3090),
    (-0.1745, 3.1416),
    (-2.356196, 2.356196),
    (-2.0944, 0.3491),
    (-2.356196, 2.356196),
    (-1.047198, 1.047198),
    (-1.5708, 1.5708),
]


def build_scene() -> Scene:
    md = get_model_data()["r1_pro_left"]
    urdf_dir = str(ASSETS_DIR / "r1pro_robot_description" / "urdf")
    package_paths = [
        get_package_share_dir(),
        urdf_dir,
        str(ASSETS_DIR),
        str(ASSETS_DIR / "r1pro_robot_description"),
    ]
    urdf_xml = xacro.process_file(md.urdf_path).toxml()
    srdf_xml = xacro.process_file(md.srdf_path).toxml()
    return Scene(
        "r1pro_left_random",
        urdf=urdf_xml,
        srdf=srdf_xml,
        package_paths=package_paths,
        yaml_config_path=md.yaml_config_path,
    )


def main(count: int, seed: int | None, out: str) -> None:
    scene = build_scene()
    group = "left_arm"
    gi = scene.getJointGroupInfo(group)
    q_indices = gi.q_indices

    q_start = np.array(get_model_data()["r1_pro_left"].starting_joint_config)
    scene.setJointPositions(q_start)

    rng = np.random.default_rng(seed)
    lo = np.array([l for l, _ in JOINT_LIMITS])
    hi = np.array([h for _, h in JOINT_LIMITS])

    configs: list[np.ndarray] = []
    n_attempts = 0
    n_collided = 0
    t0 = time.perf_counter()

    while len(configs) < count:
        q_arm = rng.uniform(lo, hi)
        n_attempts += 1
        q_full = scene.toFullJointPositions(group, q_arm)
        if scene.hasCollisions(q_full):
            n_collided += 1
            continue
        configs.append(q_arm)

    elapsed = time.perf_counter() - t0
    configs = np.asarray(configs)

    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    np.savez(
        out_path,
        positions=configs,
        joint_names=np.array(gi.joint_names),
        count=np.array(count),
        n_attempts=np.array(n_attempts),
        n_collided=np.array(n_collided),
        seed=np.array(-1 if seed is None else seed),
        elapsed_s=np.array(elapsed),
    )

    print(f"采样 {count} 组左臂无碰撞构型完成:")
    print(f"  总尝试次数: {n_attempts}, 其中碰撞 {n_collided} 次")
    print(f"  无碰撞接受率: {count / n_attempts:.1%}")
    print(f"  耗时: {elapsed:.2f} s")
    print(f"  已保存: {out_path}")
    print("  关节顺序:", gi.joint_names)
    print("\n前 5 组示例 (7 关节):")
    for i in range(min(5, count)):
        print("   ", np.round(configs[i], 4).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100, help="需要生成的无碰撞构型数量")
    parser.add_argument("--seed", type=int, default=None, help="随机种子 (默认不设, 完全随机)")
    parser.add_argument("--out", type=str, default="r1pro_left_arm_random_collision_free.npz")
    args = parser.parse_args()
    main(args.count, args.seed, args.out)