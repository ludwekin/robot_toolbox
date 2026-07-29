#!/bin/bash

# Source ROS and the Robot_Toolbox workspace
echo -e "Sourced ROS ${ROS_DISTRO}"
source /opt/ros/${ROS_DISTRO}/setup.bash

if [ -f /workspace/robot_toolbox_ws/install/setup.bash ]
then
  echo "Sourced Robot_Toolbox workspace"
  source /workspace/robot_toolbox_ws/install/setup.bash
fi

# Execute the command passed into this entrypoint
exec "$@"
