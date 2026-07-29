Installation
============

First, clone this repo.

::

    git clone https://github.com/ludwekin/robot_toolbox.git
    cd robot_toolbox

Minimally, this will give you access to the examples so you can run them regardless of how you installed Robot_Toolbox.

The rest of this page shows various ways of getting started with Robot_Toolbox.

---


Pre-built
---------

Robot_Toolbox is available via `PyPi <https://pypi.org/>`_ and `conda-forge <https://conda-forge.org/>`_ for easy installation.

Conda (recommended)
~~~~~~~~~~~~~~~~~~~

**Supported platforms:** Linux, macOS, Windows

To get started, first `install conda <https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html>`_.

We recommend creating your own environment for isolation, installing all the libraries with Python bindings.

::

    conda create -n robot_toolbox -c conda-forge robot_toolbox-all-python
    conda activate robot_toolbox

In your new environment, you can import the ``robot_toolbox`` Python bindings.

::

    python
    >>> import robot_toolbox

From here, you can run the examples included in this repository.
For example, if you cloned the repo to a ``robot_toolbox`` subfolder:

::

    python robot_toolbox/robot_toolbox_examples/python/example_ik.py

For each package in this repository, you can use conda to install either a C++ only library (e.g., ``librobot_toolbox-simple-ik``) or a library with Python bindings (e.g., ``robot_toolbox-simple-ik-python``).
We also provide convenient metapackages (``librobot_toolbox-all`` and ``robot_toolbox-all-python``) containing all the libraries.

---

PyPi (Experimental)
~~~~~~~~~~~~~~~~~~~

**Supported platforms:** Linux, macOS

You can also ``pip install robot_toolbox`` to get all the Python bindings as one package.

We recommend creating a Python virtual environment for isolation.

::

    python3 -m venv robot_toolbox
    source robot_toolbox/bin/activate
    pip3 install robot_toolbox

These PyPi wheels are packaged from an automated CI job that occurs on a new tagged version of Robot_Toolbox.
The code that performs this building can be found in the ``packaging`` subfolder of this repository.


---


From Source
-----------

There are currently 3 supported ways to build Robot_Toolbox from source.

Pixi (Recommended)
~~~~~~~~~~~~~~~~~~

**Supported platforms:** Linux, macOS, Windows

Our recommended workflow is to use the `Pixi <https://pixi.sh>`_ package management tool.

First, install Pixi using `these instructions <https://pixi.sh/latest/#installation>`_.

Once set up, you can run the ``pixi`` tasks as follows.

::

    # Build all packages, including Python bindings
    pixi run build_all

    # Install all packages
    pixi run install_all

    # This will only build the package (You must have built the dependencies first)
    pixi run build PACKAGE_NAME

    # This will only install the package
    pixi run install PACKAGE_NAME

After building all the packages, you can use the Pixi shell to run specific examples.

::

    pixi shell
    ./build/robot_toolbox_examples/cpp/example_scene
    python3 robot_toolbox_examples/python/example_ik.py


To run the unit tests:

::

    # Test all packages
    pixi run test_all

    # Test a specific package
    pixi run test PACKAGE_NAME

To lint the code:

::

    pixi run lint

Build with AddressSanitizer (ASan)

::

    pixi run build_asan PACKAGE_NAME

Build with compilation time report

::

    pixi run build_timetrace PACKAGE_NAME

---


ROS 2 (colcon)
~~~~~~~~~~~~~~

**Supported platforms:** `Supported platforms <https://reps.openrobotics.org/rep-2000/#support-tiers>`_ for your ROS distro.

If you are using `ROS 2 <https://docs.ros.org/>`_, you can build Robot_Toolbox with the ``colcon`` build system.

For this workflow, you should clone the repo to a valid ROS 2 workspace.

::

    mkdir -p ~/robot_toolbox_ws/src
    cd ~/robot_toolbox_ws/src
    git clone --recursive https://github.com/ludwekin/robot_toolbox.git

Source your favorite ROS distro and build the workspace.

::

    source /opt/ros/rolling/setup.bash
    cd ~/robot_toolbox_ws
    rosdep install --from-paths src -y --ignore-src
    colcon build

Now you should be able to run a basic example.

::

    source install/setup.bash
    ros2 run robot_toolbox_examples example_scene
    ros2 run robot_toolbox_examples example_ik.py

At this point, you should also be able to use Robot_Toolbox as a Python package!

::

    python3
    >>> import robot_toolbox

To run the unit tests, you can simply use ``colcon``:

::

    colcon test
    colcon test --packages-select robot_toolbox --event-handlers console_direct+

---


Vanilla CMake
~~~~~~~~~~~~~

**Supported platforms:** Linux (macOS and Windows possible but requires effort)

One of the design points of this library is that it should be portable, and therefore compiles with "vanilla" CMake.

**We do not recommend using this workflow;** it's more of an exercise in making sure the software can compile without any dependencies that lock it into a particular ecosystem.

If you do want to use regular CMake, you should take a look at the Dockerfile under ``.docker/ubuntu``.
Alternatively, you can try it for yourself.

::

    export UBUNTU_VERSION=24.04
    docker compose build ubuntu

Once the Docker image is built, you can try running the code in the image.

::

    docker compose run ubuntu bash

Inside the shell, you can try different commands, such as.

::

    ./build/robot_toolbox_examples/cpp/example_scene
    python3 robot_toolbox_examples/python/example_ik.py

To run the unit tests, you can do:

::

    scripts/run_tests.bash
