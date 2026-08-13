#pragma once

#include <nanobind/nanobind.h>

namespace robot_toolbox {

/// @brief Initializes Python bindings for the optimal IK solver.
/// @param m The nanobind optik module.
void init_optik(nanobind::module_& m);

}  // namespace robot_toolbox
