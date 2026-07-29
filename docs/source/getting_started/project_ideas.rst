Project Ideas
=============

Below are some project ideas if you would like to get involved.

You should feel free to propose projects directly under the following ideas, but you are also welcome to bring your own proposal!

---

Build and Packaging Improvements
--------------------------------

**Mentors:** Sebastian Castro

**Description:**

Robot_Toolbox is available on `PyPi <https://pypi.org/>`_ and `conda-forge <https://conda-forge.org/>`_ to make installation easy.
Right now this only supports Linux and MacOS, so a contributor could also consider expanding support to Windows as part of this effort.

With libraries like Robot_Toolbox, however, which rely on several upstream libraries, distribution to PyPi can be challenging.
Wheels are currently assembled using tools such as `cibuildwheel <https://cibuildwheel.pypa.io/en/stable/>`_ and `cmeel <https://github.com/cmake-wheel/cmeel>`_.

This project involves improving the process of building wheels from the Robot_Toolbox stack in CI, testing on various platforms, and automating/documenting the release generation process.


ROS Interface and Examples
--------------------------

**Mentors:** Erik Holum, Sebastian Castro, Sebastian Jahr

**Description:**

While Robot_Toolbox itself is a middleware-free core library by design, integrating with common robotics ecosystems is desirable.

As such, we also maintain an experimental `robot_toolbox-ros <https://github.com/ludwekin/robot_toolbox-ros>`_ repository,
which contains a Robot_Toolbox ROS 2 wrapper.

This project involves directly working on the ``robot_toolbox-ros`` repository, helping expand the capabilities and better integrate into the ROS ecosystem.
Some representative tasks in this project are:

* Helping finalize the ROS wrappers to Robot_Toolbox for motion planning, inverse kinematics, modifying scene obstacles, etc.
* Creating ROS 2 controllers that utilize inverse kinematics, online planning, and/or collision checking capabilities in Robot_Toolbox.
* Putting together more complete examples that use simulators such as MuJoCo/Gazebo with ``ros2_control`` and demonstrate full motion planning pipelines (`here <https://github.com/NASA-JSC-Robotics/clr_ws>`_ is a motivating example).
* Work on releasing the ROS wrappers to the ROS Buildfarm, so the packages can be installed via binaries.

You are welcome to propose a subset of the above ideas for this project, or even come up with new ideas!
The ROS ecosystem has a large space to explore, and many types of contributions are welcome.


Robot Learning Application Examples
-----------------------------------

**Mentors:** Sebastian Castro, Jafar Uruç, Sebastian Jahr

**Description:**

Many open-source tools like `LeRobot <https://github.com/huggingface/lerobot>`_ and `Neuracore <https://github.com/NeuracoreAI/neuracore>`_
are emerging as ways to make robot learning (particularly imitation learning) workflows accessible to newcomers and experts alike.

In Robot_Toolbox, we believe it is important to build a motion planning tool that can help with more modern robot learning pipelines,
rather than only traditional "sense-plan-act" pipelines built for industrial manipulators that must avoid contact.

Projects in this area would attempt to integrate Robot_Toolbox with one of these other imitation learning tools.
Robot_Toolbox could be beneficial in several ways:

* Providing a way to teleoperate a (simulated) robot using the keyboard, devices such as gamepads or 3D mice, or leader-follower systems.
* Demonstrating data collection workflows by integrating with tools such as LeRobot to log training data.
* Using Robot_Toolbox's motion planning capabilities to smoothly track the output of trained policies (VLAs, Diffusion Policy, Action Chunking Transformers (ACT), etc.)

A successful project would involve working with the mentors to agree on an application example to build up to.
If you need to purchase any hardware as part of your proposal, please include a proposed bill of materials and we may consider sponsoring that as feasible.
However, note that these efforts should target simulation, or low-cost hobbyist platforms if there is a good motivation.


Expanding Available Algorithms in Robot_Toolbox
------------------------------------------

**Mentors:** Sebastian Jahr, Sebastian Castro, Erik Holum

**Description:**

Currently, Robot_Toolbox offers basic algorithms for collision-free motion planning (RRT),
inverse kinematics (simple IK and optimization-based IK), and trajectory timing (TOPP-RA).

There are many other algorithms in the space of motion planning that could be implemented here.
If you have any ideas for new algorithms to implement or integrate into Robot_Toolbox, and you find this exciting,
feel free to propose your own.

The mentors are happy to help you integrate these algorithms into Robot_Toolbox.
Expected tasks will involve fitting your code into the design of the tool, creating Python bindings, testing,
documentation, and examples for you and the users to gain confidence that this algorithm works and is useful.

This is a great opportunity for contributors with strong mathematical/algorithmic/domain knowledge to try out a
more "professional" direction of software development that you may encounter in contributing to other open-source projects.
