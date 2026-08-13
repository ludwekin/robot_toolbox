from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_moveit_rviz_launch


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("r1_pro_with_gripper", package_name="r1pro_robot_description").to_moveit_configs()
    return generate_moveit_rviz_launch(moveit_config)
