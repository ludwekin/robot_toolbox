cmake_minimum_required(VERSION 3.22)
project(robot_toolbox_rrt VERSION 0.5.1)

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

# Ament CMake is not immediately required, but we include it at the top so that
# if it is found we can use it in build testing before requiring a
# find_package(ament_cmake_test REQUIRED). Otherwise this can cause infinite recursion
# issues with symlink installs.
find_package(ament_cmake QUIET)

# Add libraries
add_library(robot_toolbox_rrt SHARED
    src/rrt.cpp
)
target_include_directories(robot_toolbox_rrt PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set_property(TARGET robot_toolbox_rrt PROPERTY CXX_STANDARD 20)
target_link_libraries(robot_toolbox_rrt robot_toolbox::robot_toolbox)

install(
  TARGETS
  robot_toolbox_rrt
  EXPORT robot_toolbox_rrt-targets
  LIBRARY DESTINATION lib
  INCLUDES DESTINATION include
)

# Install headers
install(DIRECTORY include/ DESTINATION include)

# Generate the package configuration file
configure_file(
    "cmake/robot_toolbox_rrtConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_rrtConfig.cmake"
    @ONLY
)

# Create and install the configuration files
include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/robot_toolbox_rrtConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_rrtConfig.cmake
    INSTALL_DESTINATION lib/cmake/robot_toolbox_rrt
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_rrtConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_rrtConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/robot_toolbox_rrtConfigVersion.cmake"
    DESTINATION
        "lib/cmake/robot_toolbox_rrt"
)

# Install the headers and targets
install(DIRECTORY
            include/robot_toolbox_rrt
        DESTINATION lib/cmake/)

install(EXPORT robot_toolbox_rrt-targets
        FILE robot_toolbox_rrtTargets.cmake
        NAMESPACE robot_toolbox_rrt::
        DESTINATION lib/cmake/robot_toolbox_rrt)

install(TARGETS robot_toolbox_rrt
        EXPORT robot_toolbox_rrt
        LIBRARY DESTINATION lib
        INCLUDES DESTINATION include
        )

# Build the Python bindings by default (for the scikit-build wheel, colcon, and
# pixi). Override with -DBUILD_PYTHON_BINDINGS=OFF for a pure C++ build.
option(BUILD_PYTHON_BINDINGS "Build the robot_toolbox_rrt Python bindings" ON)
if(BUILD_PYTHON_BINDINGS)
  add_subdirectory(bindings)
endif()

# Add the unit tests, if enabled.
option(BUILD_TESTING "" ON)
if (BUILD_TESTING)
    enable_testing()
    add_subdirectory(test)
endif()

# If ament_cmake is detected, export the package to be visible in ROS 2.
if ( ament_cmake_FOUND )
    message(STATUS "ament_cmake found. Exporting for ROS 2.")
    ament_package()
endif()
