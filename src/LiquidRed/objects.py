from collections import namedtuple

import numpy as np

from .geometry import Point3d
from .mesh import Mesh

Edge = namedtuple("Edge", ["start", "end"])


class Object:
    """
    Base class for geometric objects.

    All objects must define a set of vertices and edges.

    Parameters
    ----------
    vertices : list[Point3d]
        List of vertex positions.
    edges : list[Edge]
        List of edges defined by vertex indices.

    Attributes
    ----------
    vertices : list[Point3d]
        Vertex positions in 3D space.
    edges : list[Edge]
        Connections between vertices (by index).
    """

    def __init__(self, vertices, edges):
        self.vertices = vertices
        self.edges = edges

    def check_collision(self, camera):
        """
        Checks if collision between camera and object

        Parameters
        ----------
        camera : Camera

        Returns
        -------
        boolean
        """
        pass


class Cube(Object):
    """
    Cube primitive defined by vertices, edges, and faces.

    The cube is centered at (cx, cy, cz) and has equal side lengths.

    Parameters
    ----------
    size : float
        Length of each side of the cube.
    cx : float, optional
        X-coordinate of the cube center. Default is 0.
    cy : float, optional
        Y-coordinate of the cube center. Default is 0.
    cz : float, optional
        Z-coordinate of the cube center. Default is 0.

    Attributes
    ----------
    vertices : list[Point3d]
        Eight vertices of the cube.
    edges : list[Edge]
        Edges connecting vertices (by index).
    faces : list[tuple[Point3d, Point3d, Point3d, Point3d]]
        Faces of the cube represented as quads (4 vertices each).
    mesh : Mesh
        Origin-centred indexed triangular geometry of the cube.
    mesh_position : tuple of float
        World-space translation offset used when rendering the
        indexed mesh.

    Notes
    -----
    - Faces can be used for solid rendering.
    - Edges can be used for wireframe rendering.
    - Cube uses Mesh.box() internally for its vertex geometry.
    - The existing vertices, quadrilateral faces, edges and
      collision bounds are preserved for backward compatibility.
    """

    
    def __init__(self, size, cx=0, cy=0, cz=0):

        # Reuse the indexed box geometry provided by Mesh.
        # The mesh remains centred at the local origin.
        self.mesh = Mesh.box(size, size, size)

        self.mesh_position = (cx, cy, cz)

        # Convert mesh vertices into world-space Point3d objects
        # to preserve the existing Cube interface.
        world_vertices = (
            self.mesh.vertices + np.asarray(self.mesh_position)
        )

        self.vertices = [
            Point3d(*vertex) for vertex in world_vertices
        ]

        # Preserve the existing quadrilateral faces for
        # backward compatibility with draw_plane().
        self.faces = [
            (self.vertices[0], self.vertices[3],
            self.vertices[2], self.vertices[1]),

            (self.vertices[4], self.vertices[5],
            self.vertices[6], self.vertices[7]),

            (self.vertices[0], self.vertices[1],
            self.vertices[5], self.vertices[4]),

            (self.vertices[2], self.vertices[3],
            self.vertices[7], self.vertices[6]),

            (self.vertices[0], self.vertices[4],
            self.vertices[7], self.vertices[3]),

            (self.vertices[1], self.vertices[2],
            self.vertices[6], self.vertices[5]),
        ]

        # Preserve the original twelve wireframe edges.
        self.edges = [
            Edge(0, 1),
            Edge(1, 2),
            Edge(2, 3),
            Edge(3, 0),
            Edge(4, 5),
            Edge(5, 6),
            Edge(6, 7),
            Edge(7, 4),
            Edge(0, 4),
            Edge(1, 5),
            Edge(2, 6),
            Edge(3, 7),
        ]

        super().__init__(self.vertices, self.edges)

        # Preserve the existing AABB collision bounds.
        s = size / 2

        self.min_x, self.max_x = cx - s, cx + s
        self.min_y, self.max_y = cy - s, cy + s
        self.min_z, self.max_z = cz - s, cz + s
        self.min_z, self.max_z = cz - s, cz + s

    def check_collision(self, camera):
        """
        Check if the camera intersects the cube (AABB test).

        Parameters
        ----------
        camera : Camera

        Returns
        -------
        bool
            True if the camera is inside the cube bounds.
        """
        from .collision import AABB, Circle, collide

        if not (self.min_y - 0.5 < camera.y < self.max_y + 0.5):
            return False
        box = AABB(
            min_x=self.min_x - 0.5,
            max_x=self.max_x + 0.5,
            min_z=self.min_z - 0.5,
            max_z=self.max_z + 0.5,
        )
        probe = Circle(x=camera.x, z=camera.z, radius=1e-6)
        return collide(probe, box) is not None
