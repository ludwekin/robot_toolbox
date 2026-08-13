cmake_minimum_required(VERSION 3.22)
project(robot_toolbox_cartesian_planning VERSION 0.5.1)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  # clang-cl remaps plain -Wall to MSVC /Wall (clang's -Weverything); use the
  # /clang: prefix to pass the GNU-style flags through unchanged.
  add_compile_options(/clang:-Wall /clang:-Wextra /clang:-Wpedantic)
elseif(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Windows: auto-export all symbols so DLLs get import libraries.
if(WIN32)
  set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# Find dependencies.
find_package(robot_toolbox REQUIRED)
find_package(robot_toolbox_optik REQUIRED)
find_package(robot_toolbox_toppra REQUIRED)

# Ament CMake is not immediately required, but we include it at the top so that
# if it is found we can use it in build testing before requiring a
# find_package(ament_cmake_test REQUIRED). Otherwise this can cause infinite recursion
# issues with symlink installs.
find_package(ament_cmake QUIET)

# Add libraries
add_library(robot_toolbox_cartesian_planning SHARED
    src/cartesian_path_planner.cpp
)
target_include_directories(robot_toolbox_cartesian_planning PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set_property(TARGET robot_toolbox_cartesian_planning PROPERTY CXX_STANDARD 20)
target_link_libraries(robot_toolbox_cartesian_planning
    robot_toolbox::robot_toolbox
    robot_toolbox_optik::robot_toolbox_optik
    robot_toolbox_toppra::robot_toolbox_toppra
)

install(
  TARGETS
  robot_toolbox_cartesian_planning
  EXPORT robot_toolbox_cartesian_planning-targets
  LIBRARY DESTINATION lib
  INCLUDES DESTINATION include
)

# Install headers
install(DIRECTORY include/ DESTINATION include)

# Generate the package configuration file
configure_file(
    "cmake/robot_toolbox_cartesian_planningConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_cartesian_planningConfig.cmake"
    @ONLY
)

# Create and install the configuration files
include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/robot_toolbox_cartesian_planningConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_cartesian_planningConfig.cmake
    INSTALL_DESTINATION lib/cmake/robot_toolbox_cartesian_planning
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_cartesian_planningConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_cartesian_planningConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_cartesian_planningConfigVersion.cmake"
    DESTINATION
        "lib/cmake/robot_toolbox_cartesian_planning"
)

# Install the headers and targets
install(DIRECTORY
            include/robot_toolbox_cartesian_planning
        DESTINATION lib/cmake/)

install(EXPORT robot_toolbox_cartesian_planning-targets
        FILE robot_toolbox_cartesian_planningTargets.cmake
        NAMESPACE robot_toolbox_cartesian_planning::
        DESTINATION lib/cmake/robot_toolbox_cartesian_planning)

install(TARGETS robot_toolbox_cartesian_planning
        EXPORT robot_toolbox_cartesian_planning
        LIBRARY DESTINATION lib
        INCLUDES DESTINATION include
        )

# Add the unit tests, if enabled.
option(BUILD_TESTING "" ON)
if (BUILD_TESTING)
    enable_testing()
    add_subdirectory(test)
endif()

# Build the Python bindings by default (for the scikit-build wheel, colcon, and
# pixi). Override with -DBUILD_PYTHON_BINDINGS=OFF for a pure C++ build.
option(BUILD_PYTHON_BINDINGS "Build the robot_toolbox_cartesian_planning Python bindings" ON)
if(BUILD_PYTHON_BINDINGS)
  add_subdirectory(bindings)
endif()

# If ament_cmake is detected, export the package to be visible in ROS 2.
if ( ament_cmake_FOUND )
    message(STATUS "ament_cmake found. Exporting for ROS 2.")
    ament_package()
endif()
