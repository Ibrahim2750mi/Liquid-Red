Renderer
========

``Renderer`` clips triangles against the camera near plane ``z >= renderer.near``
(default ``0.1``) before perspective projection in ``project_3d``. This prevents
screen-spanning artifacts when triangles cross behind or sit near the lens while
preserving output for triangles fully in front of ``near``.

Low-level helpers are exposed for mesh rendering and custom pipelines:

- ``Renderer.world_to_camera(p)`` transforms a world point into camera space.
- ``clip_triangle_near(v1, v2, v3, near=0.1)`` returns 0, 1, or 2 clipped triangles.
- ``clip_triangle_attributes(v1, v2, v3, attrs, near=0.1)`` and
  ``interpolate_attribute(attr_a, attr_b, t)`` interpolate per-vertex attributes.

``draw_line`` skips segments with either endpoint behind ``renderer.near``. Calling
``project_3d`` or ``plot_point`` directly with ``z <= 0`` divides by signed ``point.z``
(producing ``inf``/``nan`` with a NumPy warning at ``z == 0``).

.. automodule:: LiquidRed.grid
   :members:
   :undoc-members:
   :show-inheritance:
