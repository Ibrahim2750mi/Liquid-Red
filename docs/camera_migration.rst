Camera Migration Guide (FOV & ``look_at``)
==========================================

``Camera`` now uses a horizontal field of view (``fov``, in degrees), a
``position`` tuple, and places the eye directly at ``position``.

Old-to-New Mapping
------------------

.. list-table::
   :header-rows: 1

   * - Old API
     - New API
     - Notes
   * - ``Camera(x=0, y=-2, z=0)``
     - ``Camera(position=(0, -2, 0))``
     - Eye is now directly at ``position`` instead of ``focal_length`` units behind ``z``.
   * - ``Camera(focal_length=f, zoom=z)``
     - ``Camera(fov=...)``
     - ``fov = 2 * degrees(atan((W / 2) / (f * z)))`` for canvas width ``W``.
   * - Manual ``yaw_angle`` / ``pitch_angle`` math
     - ``camera.look_at(target)``
     - Aims the camera so ``target`` projects to ``(W / 2, H / 2)``.

Example
-------

Before:

.. code-block:: python

   from LiquidRed.camera import Camera

   # Canvas width W = 192 -> F = 2 * 59.4 = 118.8 -> ~77.9 deg horizontal FOV
   cam = Camera(x=0, y=-2, z=-2, focal_length=2, zoom=59.4)

After:

.. code-block:: python

   from LiquidRed.camera import Camera

   cam = Camera(position=(0, -2, 0), yaw=0.0, pitch=0.1, fov=75)
   cam.look_at((0, 0, 5))

Adjusting ``position.z``
------------------------

Because the old projection divided by ``z + focal_length``, the eye was
implicitly ``focal_length`` units behind ``camera.z`` (default ``5`` units).
With the eye now at ``position``, subtract your old ``focal_length`` from
``z`` if you want to preserve the exact eye position in world space.

Vertical FOV
------------

Vertical FOV is derived automatically from ``fov`` and the canvas aspect
ratio ``W / H``:

.. code-block:: python

   vfov = renderer.vertical_fov
   # or directly on Camera:
   vfov = cam.vertical_fov(aspect_ratio=W / H)
