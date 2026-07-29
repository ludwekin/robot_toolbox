#pragma once

#include <nanobind/nanobind.h>

namespace robot_toolbox {

/// @brief Initializes Python bindings for the RRT path planner.
/// @param m The nanobind core module.
void initRrt(nanobind::module_& m);

}  // namespace robot_toolbox
