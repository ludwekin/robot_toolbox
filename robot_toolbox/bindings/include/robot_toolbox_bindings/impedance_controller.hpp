#pragma once

#include <nanobind/nanobind.h>

namespace robot_toolbox {

/// @brief Initializes Python bindings for the impedance controller.
/// @param m The nanobind control module.
void init_impedance_controller(nanobind::module_& m);

}  // namespace robot_toolbox
