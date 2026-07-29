#pragma once

#include <nanobind/nanobind.h>

namespace robot_toolbox {

/// @brief Initializes Python bindings for filters.
/// @param m The nanobind filters module.
void init_filters(nanobind::module_& m);

}  // namespace robot_toolbox
