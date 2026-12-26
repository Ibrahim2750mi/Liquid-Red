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
``project_3d`` or ``plot_point`` directly with camera-space ``z <= 0`` divides by
signed ``point.z`` (producing ``inf``/``nan`` with a NumPy warning at ``z == 0``).


Indexed Mesh Rendering
----------------------

``Renderer.draw_mesh`` renders indexed triangular meshes using vectorized
vertex transformation and shared perspective projection.

Unlike drawing individual triangles separately, each original visible
vertex is transformed and projected only once per draw call, and its
projected coordinates are reused by all faces that reference it.

For example, a fully visible box requires only 8 vertex projections,
rather than 36 projections when drawing its 12 triangles independently.

A primitive mesh can be rendered as follows:

.. code-block:: python

   from LiquidRed import Mesh

   mesh = Mesh.box(2, 2, 2)

   renderer.draw_mesh(mesh, position=(0, 0, 10))

Meshes loaded from OBJ files can be rendered using the same interface:

.. code-block:: python

   mesh = Mesh.from_obj("model.obj")

   renderer.draw_mesh(mesh, position=(0, 0, 10))

The ``position`` parameter applies a world-space translation without
modifying the original mesh geometry.

``Mesh.from_obj`` also loads colours. Each face takes the ``Kd`` colour of
its material from the ``.mtl`` file named by ``mtllib`` (looked up next to
the ``.obj``), or, if the file has no materials, the average of its vertex
colours (``v x y z r g b``). If a material has a PNG texture (``map_Kd``),
each face takes the texture's colour at its texture coordinates, so asset
packs that keep their colours in one palette image, such as Kenney's 3D
kits, load in colour too. When loading from an open file, pass the
material file with ``mtl=``:

.. code-block:: python

   mesh = Mesh.from_obj(obj_file, mtl=mtl_file)

Mesh Shading and Colors
~~~~~~~~~~~~~~~~~~~~~~~

Flat Lambert shading uses the cached face normals of the mesh.

The renderer supports ASCII shading, per-mesh RGB colors and per-face
RGB colors. An explicit ``color`` argument overrides any colors stored
in the mesh.

For example:

.. code-block:: python

   renderer.draw_mesh(
       mesh,
       position=(0, 0, 10),
       color=(255, 100, 50)
   )

If neither an explicit color nor stored mesh colors are available,
the renderer uses ASCII Lambert shading.

Colored faces use gamma-corrected Lambert shading consistent with
``Renderer.draw_plane``.

Mesh Near-Plane Clipping
~~~~~~~~~~~~~~~~~~~~~~~~

Mesh rendering respects the configurable ``renderer.near`` distance.

- Triangles fully in front of the near plane reuse their batch-projected
  vertices.
- Triangles fully behind the near plane are discarded.
- Triangles intersecting the near plane are clipped in camera space
  using ``clip_triangle_near``.

New intersection vertices generated during clipping are projected and
cached for reuse, including across adjacent faces sharing an intersection.

All triangles generated from a clipped face retain the original face's
flat shading and color.

Mesh rasterization uses the same underlying rasterizer as
``Renderer.draw_triangle``, including perspective-correct depth
interpolation and RGB color-buffer handling.

Current Limitations
~~~~~~~~~~~~~~~~~~~

- Only flat shading (``shading="flat"``) is currently supported.
- Mesh placement currently supports translation through ``position``.

Unsupported shading modes raise ``NotImplementedError``. An invalid ``cull`` value
raises ``ValueError``.

Back-face Culling
~~~~~~~~~~~~~~~~~

``draw_triangle``, ``draw_plane`` and ``draw_mesh`` accept ``cull="none"`` (the
default, every triangle is drawn) or ``cull="back"`` (triangles that face away from
the camera are skipped, which roughly halves the work for closed objects).

Winding convention: screen ``y`` points down, so a **front-facing** triangle is one
whose corners ``v1 -> v2 -> v3`` appear **counter-clockwise on screen**. In numbers,
the projected ``point_position_wrt_line(v1, v2, v3.x, v3.y)`` is **positive** for a
front face and negative for a back face. This matches the ``Mesh`` winding, where the
outward normal is ``(v2 - v1) x (v3 - v1)``.

Things to know:

- The test is made after projection and near-plane clipping, so the pieces of a clipped
  triangle keep the facing of the original.
- ``two_sided`` in ``draw_plane`` only affects lighting; culling is separate.
- Seen from inside a closed object every face is a back face, so with ``cull="back"``
  nothing is drawn. Use ``cull="none"`` for interiors such as rooms and corridors.


.. automodule:: LiquidRed.grid
   :members:
   :undoc-members:
   :show-inheritance: