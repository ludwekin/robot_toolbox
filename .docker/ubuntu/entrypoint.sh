#!/bin/bash

# Set the library paths for installed packages
source /robot_toolbox_env.sh
echo "Set CMAKE_PREFIX_PATH and LD_LIBRARY_PATH for robot_toolbox."

# Execute the command passed into this entrypoint
exec "$@"
