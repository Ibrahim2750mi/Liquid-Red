Coordinate and Matrix Conventions
=================================

This page documents LiquidRed's coordinate axes, rotation directions, matrix
order, and the difference between **model** matrices (object -> world) and
**view** matrices (world -> camera).

Coordinate System
-----------------

LiquidRed uses the same axis orientation in **world space**, **camera space**,
and **screen space**:

- ``+X`` points **right**
- ``+Y`` points **down** (up is ``-Y``, matching screen rows increasing downward)
- ``+Z`` points **forward** (into the screen)

.. code-block:: text

          -Y (up)
           ^
           |    +Z (forward, into screen)
           |   /
           |  /
           +------> +X (right)
           |
           v
          +Y (down, same as screen row index)

Because ``+Y`` points down in both world and screen space, you do **not** flip
``Y`` during projection, and the 2D front-face winding test uses a y-down rule.

Matrix Format and Multiplication Order
--------------------------------------

All transforms in :mod:`LiquidRed.transform` are **4×4 homogeneous matrices**
acting on **column vectors** ``[x, y, z, w]^T`` (with ``w = 1`` for positions):

.. code-block:: text

   p_out = M @ p_in

- Local model matrix: ``M_local = T @ R @ S`` (scale first, then rotate, then translate).
- Parented world matrix:

.. code-block:: text

   M_world(child) = M_world(parent) @ M_local(child)

  For example, a wheel parented to a car moves and turns with the car automatically:

.. code-block:: text

   Wheel local space          Car local space            World space                Camera space
   +---------------+   M_w    +---------------+   M_c    +---------------+   V      +---------------+
   | wheel mesh    | -------> | car chassis   | -------> | scene         | -------> | viewer eye    |
   | (local pos,   |          | (car heading, |          | (world pos,   |          | (eye at 0,0,0 |
   |  spin)        |          |  world pos)   |          |  facing)      |          |  +Z forward)  |
   +---------------+          +---------------+          +---------------+          +---------------+

                                 M_world(wheel) = M_c @ M_w
                                 p_cam          = V @ M_world(wheel) @ p_local

Rotation Direction (Model Space: ``R``)
---------------------------------------

Angles ``(yaw, pitch, roll)`` are in radians and compose as:

.. code-block:: text

   R = R_y(yaw) @ R_x(pitch) @ R_z(roll)

- **Yaw** (``R_y``): rotates forward ``(0, 0, 1)`` toward ``+X`` (right) as ``yaw`` increases:

  .. math::

     R_y(\psi) = \begin{bmatrix}
       \cos\psi & 0 & \sin\psi \\
       0 & 1 & 0 \\
       -\sin\psi & 0 & \cos\psi
     \end{bmatrix}

  A local offset ``(lx, 0, lz)`` on a car at ``(px, py, pz)`` with heading ``h``
  lands in world space at:

  ``x = px + lx * cos(h) + lz * sin(h)``
  ``z = pz - lx * sin(h) + lz * cos(h)``

- **Pitch** (``R_x``): rotates forward ``(0, 0, 1)`` toward ``+Y`` (down) as ``pitch`` increases:

  .. math::

     R_x(\theta) = \begin{bmatrix}
       1 & 0 & 0 \\
       0 & \cos\theta & \sin\theta \\
       0 & -\sin\theta & \cos\theta
     \end{bmatrix}

- **Roll** (``R_z``): rotates ``+X`` toward ``+Y`` as ``roll`` increases:

  .. math::

     R_z(\phi) = \begin{bmatrix}
       \cos\phi & -\sin\phi & 0 \\
       \sin\phi & \cos\phi & 0 \\
       0 & 0 & 1
     \end{bmatrix}

Why the Camera Uses ``R^T`` (View Matrix)
-----------------------------------------

Turning the camera right by ``yaw`` is mathematically identical to turning the
whole world left by ``yaw``. That is why placing an object uses ``R`` while
:meth:`Camera.yaw`, :meth:`Camera.pitch`, and :meth:`Camera.view_matrix` use the
**transpose** ``R^T``:

.. code-block:: text

   Model matrix (object -> world):   M = [ R   |  t       ]
   View  matrix (world  -> camera):  V = [ R^T | -R^T @ t ]

Because ``R`` is orthogonal (``R^{-1} = R^T``), the inverse of a rigid transform
``[R | t]`` needs **no general matrix inversion**:

- ``R_y(yaw)^T`` gives:
  ``x' = x * cos(yaw) - z * sin(yaw)``
  ``z' = x * sin(yaw) + z * cos(yaw)``
  (exact formula used by :meth:`Camera.yaw`)
- ``R_x(pitch)^T`` gives:
  ``y' = y * cos(pitch) - z * sin(pitch)``
  ``z' = y * sin(pitch) + z * cos(pitch)``
  (exact formula used by :meth:`Camera.pitch`)
- Since the camera's object-to-world rotation is ``R = R_y(yaw) @ R_x(pitch)``,
  its view rotation is ``R^T = R_x(pitch)^T @ R_y(yaw)^T``: translate by ``-t``,
  apply yaw transpose, then apply pitch transpose.

Normals
-------

- For **pure rotation** or **uniform scale**, normals transform by ``R`` (then re-normalize).
- For **non-uniform scale**, normals transform by the **inverse-transpose** of the
  upper-left 3×3 matrix ``(M[:3, :3]^{-1})^T`` so they remain perpendicular to
  the transformed surface.

Use :func:`LiquidRed.transform.normal_matrix` or
:func:`LiquidRed.transform.transform_normals` to handle both cases automatically.
