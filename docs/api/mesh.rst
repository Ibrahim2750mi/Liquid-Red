Meshes
======

``Mesh`` stores shared vertices and indexed triangles. Geometry is copied and
made read-only so cached face normals remain consistent. To change geometry or
attach colors, construct a new mesh from the arrays:

.. code-block:: python

   from LiquidRed import Mesh

   box = Mesh.box(2, 1, 4)
   red_box = Mesh(box.vertices, box.faces, colors=(255, 0, 0))
   plane = Mesh.plane(8, 8)
   cylinder = Mesh.cylinder(1, 2, 16)
   cone = Mesh.cone(1, 2, 16)
   sphere = Mesh.sphere(1, 16)

``vertices`` has shape ``(n, 3)``; ``faces`` has shape ``(m, 3)``. Each face
contains three integer vertex indices. Optional ``normals`` are per-vertex;
``face_normals`` are computed from geometry even when vertex normals are supplied.
Optional RGB ``colors`` have shape ``(3,)`` for one mesh color or ``(m, 3)`` for
per-face colors, with integer components from 0 to 255.

All primitives use the origin as their axial midpoint. The cone's apex is at
``y=-h/2``, its base is at ``y=h/2``, and its centroid is not at the origin.
The plane faces ``-Y`` (up); closed shapes have outward normals. Degenerate
triangles in user-supplied meshes have zero normals.

This API provides geometry. Mesh rendering and OBJ loading are separate features;
the existing ``Cube`` API continues to work unchanged.

.. automodule:: LiquidRed.mesh
   :members:
   :show-inheritance:
