cmake_minimum_required(VERSION 3.22)

set(ROBOT_TOOLBOX_PACKAGING_VERSION "0.0.0")
if(DEFINED SKBUILD_PROJECT_VERSION)
  set(ROBOT_TOOLBOX_PACKAGING_VERSION "${SKBUILD_PROJECT_VERSION}")
endif()
project(robot_toolbox VERSION "${ROBOT_TOOLBOX_PACKAGING_VERSION}")

get_filename_component(ROBOT_TOOLBOX_REPOSITORY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

include(cmake/robot_toolbox_python_packaging.cmake)

if(SKBUILD)
  robot_toolbox_configure_scikit_build_prefix()
endif()

robot_toolbox_register_build_tree_packages()

add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox_example_models" "robot_toolbox_example_models")
add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox" "robot_toolbox")
add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox_simple_ik" "robot_toolbox_simple_ik")
add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox_oink" "robot_toolbox_oink")
add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox_rrt" "robot_toolbox_rrt")
add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox_toppra" "robot_toolbox_toppra")
add_subdirectory("${ROBOT_TOOLBOX_REPOSITORY_ROOT}/robot_toolbox_cartesian_planning" "robot_toolbox_cartesian_planning")

if(SKBUILD)
  robot_toolbox_configure_unified_python_wheel()
endif()
