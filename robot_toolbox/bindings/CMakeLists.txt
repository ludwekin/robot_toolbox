# Python bindings for the robot_toolbox core package.
#
# This file is added via `add_subdirectory(bindings)` from the parent
# robot_toolbox/CMakeLists.txt only when BUILD_PYTHON_BINDINGS is ON, so the C++
# targets (robot_toolbox, filters) already exist in this configure and do not need
# to be found via find_package.
#
# NOTE: The ament/scikit-build/nanobind detection boilerplate below is
# duplicated per package for now; it should be factored into a shared CMake
# helper installed by this (core) package once the migration is complete.

# Determine if we are compiling with ament or scikit-build.
find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
  set(AMENT_BUILD TRUE)
  message(STATUS "robot_toolbox bindings: building with ament_cmake")
else()
  set(AMENT_BUILD FALSE)
  message(STATUS "robot_toolbox bindings: building with scikit-build / vanilla CMake")
endif()

# Configure nanobind for either ament or scikit.
if(AMENT_BUILD)
  find_package(Python 3.8 COMPONENTS Interpreter Development REQUIRED)
  find_package(ament_cmake_python REQUIRED)
else()
  find_package(Python
    REQUIRED COMPONENTS Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule)
endif()

# Always resolve nanobind from the active Python interpreter so we pick up the
# environment's (pixi/wheel build-env) nanobind rather than a stray system
# install (e.g. /usr/share/nanobind from apt, which lacks bundled headers).
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# NOTE: the shared binding utility header <robot_toolbox_bindings/expected.hpp> lives
# in this package's main include tree (robot_toolbox/include/robot_toolbox_bindings/) and
# is installed unconditionally by the top-level CMakeLists, so dependent packages
# (e.g. robot_toolbox_rrt, robot_toolbox_toppra) can find it via find_package(robot_toolbox)
# even when this package is built without the Python bindings. The core.hpp /
# filters.hpp init-declaration headers under bindings/include are private.

# Compile the core extension module.
nanobind_add_module(
  _core_ext
  STABLE_ABI
  NB_STATIC
  src/core_ext.cpp
  src/core.cpp
)
target_include_directories(_core_ext PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(_core_ext PRIVATE ROBOT_TOOLBOX_VERSION="${PROJECT_VERSION}")
set_property(TARGET _core_ext PROPERTY CXX_STANDARD 20)
target_link_libraries(_core_ext PRIVATE
  robot_toolbox
)

# PEP 420 namespace package: no robot_toolbox/__init__.py is shipped. Resolve the
# Python install destination per build context:
#   - colcon (ament): the dir (relative to the package's install prefix) that
#     colcon's PYTHONPATH hook adds. Use ament_get_python_install_dir() so the
#     layout matches on Windows (Lib/site-packages), falling back to
#     site-packages on Debian-based ROS, where ament returns
#     lib/python3/dist-packages -- a path the hook omits.
#   - scikit-build wheel: the wheel root (".").
#   - plain CMake into a prefix (pixi/conda, the Docker images): the
#     interpreter's site-packages (absolute), so the package is importable.
if(AMENT_BUILD)
  ament_get_python_install_dir(_ament_python_dir)
  if(_ament_python_dir MATCHES "dist-packages")
    set(PYTHON_DESTINATION
        "lib/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
  else()
    set(PYTHON_DESTINATION "${_ament_python_dir}")
  endif()
elseif(SKBUILD)
  set(PYTHON_DESTINATION ".")
else()
  # TO_CMAKE_PATH converts Windows backslashes, which would otherwise become
  # invalid escape sequences in the generated cmake_install.cmake.
  file(TO_CMAKE_PATH "${Python_SITEARCH}" PYTHON_DESTINATION)
endif()

# Compile the filters extension module (the `filters` C++ target is part of
# this core package, so no cross-package import is needed at runtime).
nanobind_add_module(
  _filters_ext
  STABLE_ABI
  NB_STATIC
  src/filters_ext.cpp
  src/filters.cpp
)
target_include_directories(_filters_ext PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(_filters_ext PRIVATE ROBOT_TOOLBOX_VERSION="${PROJECT_VERSION}")
set_property(TARGET _filters_ext PROPERTY CXX_STANDARD 20)
target_link_libraries(_filters_ext PRIVATE
  filters
)

# Compile the control extension module (the `control` C++ sources are part of
# the core `robot_toolbox` library, so no cross-package import is needed at
# runtime).
nanobind_add_module(
  _control_ext
  STABLE_ABI
  NB_STATIC
  src/impedance_controller_ext.cpp
  src/impedance_controller.cpp
)
target_include_directories(_control_ext PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(_control_ext PRIVATE ROBOT_TOOLBOX_VERSION="${PROJECT_VERSION}")
set_property(TARGET _control_ext PROPERTY CXX_STANDARD 20)
target_link_libraries(_control_ext PRIVATE
  robot_toolbox
)

# Ensure the extension can find workspace dylibs via @rpath on macOS, as it seems that
# SIP will strip DYLD_LIBRARY_PATH from subprocesses, which will break stub generation.
if(APPLE)
  file(RELATIVE_PATH _ext_to_lib_core
    "${CMAKE_INSTALL_PREFIX}/${PYTHON_DESTINATION}/robot_toolbox/core"
    "${CMAKE_INSTALL_PREFIX}/lib"
  )
  set_target_properties(_core_ext PROPERTIES
    INSTALL_RPATH "@loader_path/${_ext_to_lib_core}"
  )
  file(RELATIVE_PATH _ext_to_lib_filters
    "${CMAKE_INSTALL_PREFIX}/${PYTHON_DESTINATION}/robot_toolbox/filters"
    "${CMAKE_INSTALL_PREFIX}/lib"
  )
  set_target_properties(_filters_ext PROPERTIES
    INSTALL_RPATH "@loader_path/${_ext_to_lib_filters}"
  )
  file(RELATIVE_PATH _ext_to_lib_control
    "${CMAKE_INSTALL_PREFIX}/${PYTHON_DESTINATION}/robot_toolbox/control"
    "${CMAKE_INSTALL_PREFIX}/lib"
  )
  set_target_properties(_control_ext PROPERTIES
    INSTALL_RPATH "@loader_path/${_ext_to_lib_control}"
  )
endif()

install(TARGETS _core_ext LIBRARY DESTINATION "${PYTHON_DESTINATION}/robot_toolbox/core")
install(TARGETS _filters_ext LIBRARY DESTINATION "${PYTHON_DESTINATION}/robot_toolbox/filters")
install(TARGETS _control_ext LIBRARY DESTINATION "${PYTHON_DESTINATION}/robot_toolbox/control")

# Generate Python type stubs (.pyi) for the compiled extensions. They are
# written into the source tree (python/robot_toolbox/<sub>/) so they are versioned
# in git and shipped by the python install below; regenerate and commit them
# when the C++ API changes (CI checks they are up to date). Older nanobind
# versions (from rosdep on some distros) do not provide nanobind_add_stub.
# Default OFF on Windows: stub generation imports the extension from the build
# tree, where the DLLs it depends on are not yet on the loader search path.
# The committed stubs are generated on Unix.
if(WIN32)
  set(generate_stubs_default OFF)
else()
  set(generate_stubs_default ON)
endif()
option(GENERATE_PYTHON_STUBS "Generate .pyi stubs for the Python bindings" ${generate_stubs_default})
if(GENERATE_PYTHON_STUBS AND NOT COMMAND nanobind_add_stub)
  message(WARNING
    "Skipping Python stub generation: the installed nanobind version does not "
    "provide nanobind_add_stub. Upgrade nanobind to generate stubs.")
endif()
if(GENERATE_PYTHON_STUBS AND COMMAND nanobind_add_stub)
  nanobind_add_stub(
    _core_ext_stub
    MODULE _core_ext
    OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/python/robot_toolbox/core/_core_ext.pyi"
    MARKER_FILE "${CMAKE_CURRENT_SOURCE_DIR}/python/robot_toolbox/core/py.typed"
    PYTHON_PATH "$<TARGET_FILE_DIR:_core_ext>"
    DEPENDS _core_ext
  )
  nanobind_add_stub(
    _filters_ext_stub
    MODULE _filters_ext
    OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/python/robot_toolbox/filters/_filters_ext.pyi"
    MARKER_FILE "${CMAKE_CURRENT_SOURCE_DIR}/python/robot_toolbox/filters/py.typed"
    PYTHON_PATH "$<TARGET_FILE_DIR:_filters_ext>"
    DEPENDS _filters_ext
  )
  nanobind_add_stub(
    _control_ext_stub
    MODULE _control_ext
    OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/python/robot_toolbox/control/_control_ext.pyi"
    MARKER_FILE "${CMAKE_CURRENT_SOURCE_DIR}/python/robot_toolbox/control/py.typed"
    PYTHON_PATH "$<TARGET_FILE_DIR:_control_ext>"
    DEPENDS _control_ext
  )
endif()

# Ships the robot_toolbox/<sub>/ packages and the generated .pyi/py.typed stubs.
install(DIRECTORY python/robot_toolbox/ DESTINATION "${PYTHON_DESTINATION}/robot_toolbox")

# Register the Python binding tests, if enabled.
if(AMENT_BUILD AND BUILD_TESTING)
  add_subdirectory(test)
endif()
