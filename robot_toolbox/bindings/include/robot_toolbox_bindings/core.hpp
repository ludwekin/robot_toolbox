#pragma once

#include <nanobind/nanobind.h>

namespace robot_toolbox {

/// @brief Initializes Python bindings for core robot_toolbox types.
/// @param m The nanobind core module.
void init_core_types(nanobind::module_& m);

/// @brief Initializes Python bindings for core geometry wrappers.
/// @param m The nanobind core module.
void init_core_geometry_wrappers(nanobind::module_& m);

/// @brief Initializes Python bindings for the main scene representation of robot_toolbox.
/// @param m The nanobind core module.
void init_core_scene(nanobind::module_& m);

/// @brief Initializes Python bindings for core path utilities.
/// @param m The nanobind core module.
void init_core_path_utils(nanobind::module_& m);

/// @brief Initializes Python bindings for core pose utilities.
/// @param m The nanobind core module.
void init_core_pose_utils(nanobind::module_& m);

/// @brief Initializes Python bindings for core scene utilities.
/// @param m The nanobind core module.
void init_core_scene_utils(nanobind::module_& m);

}  // namespace robot_toolbox
