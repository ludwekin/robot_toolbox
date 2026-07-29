#include <nanobind/nanobind.h>

#include <robot_toolbox_bindings/core.hpp>

namespace robot_toolbox {

using namespace nanobind::literals;

// Compiled extension backing the `robot_toolbox.core` Python package.
NB_MODULE(_core_ext, m) {
  m.attr("__version__") = ROBOT_TOOLBOX_VERSION;

  init_core_types(m);
  init_core_geometry_wrappers(m);
  init_core_scene(m);
  init_core_path_utils(m);
  init_core_pose_utils(m);
  init_core_scene_utils(m);
}

}  // namespace robot_toolbox
