"""Validated indexed triangle meshes and origin-centred primitive shapes."""

import os
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np


def _array(value, name):
    try:
        return np.asarray(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a rectangular numeric array") from error


def _real_triples(value, name):
    array = _array(value, name)
    if array.ndim != 2 or array.shape[1] != 3 or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have shape (n, 3) and a real numeric dtype")
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _positive_dimension(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        dimension = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite positive number") from error
    if not np.isfinite(dimension) or dimension <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return dimension


def _segments(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 3:
        raise ValueError("seg must be an integer greater than or equal to 3")
    return int(value)


def _ring(radius, height, segments):
    angles = np.arange(segments) * (2 * np.pi / segments)
    return np.column_stack((radius * np.cos(angles), np.full(segments, height), radius * np.sin(angles)))


def _scaled_vectors(vectors):
    scale = np.max(np.abs(vectors), axis=1, keepdims=True)
    return np.divide(vectors, scale, out=np.zeros_like(vectors), where=scale != 0)


def _unit_vectors(vectors):
    scaled = _scaled_vectors(vectors)
    lengths = np.linalg.norm(scaled, axis=1, keepdims=True)
    return np.divide(scaled, lengths, out=np.zeros_like(scaled), where=lengths != 0)


def _resolve_index(token, count, line_no, kind):
    try:
        idx = int(token)
    except ValueError as err:
        raise ValueError(f"Line {line_no}: invalid {kind} index {token!r}") from err
    if idx == 0:
        raise ValueError(f"Line {line_no}: {kind} index cannot be 0")
    resolved = idx - 1 if idx > 0 else count + idx
    if resolved < 0 or resolved >= count:
        raise ValueError(f"Line {line_no}: {kind} index {idx} out of range")
    return resolved


@dataclass(frozen=True, eq=False)
class Mesh:
    """
    Store indexed triangles with cached geometric face normals.

    Parameters
    ----------
    vertices : array_like, shape (n, 3)
        Finite real vertex positions, copied to float64. Integer coordinates
        are accepted. Use an explicit shape (0, 3) for an empty mesh.
    faces : array_like, shape (m, 3)
        Integer vertex indices in [0, n). Floating-point and boolean indices
        are rejected rather than truncated or coerced.
    normals : array_like, shape (n, 3), optional
        Finite real per-vertex normals, copied to float64 without normalization.
        These optional shading normals do not replace geometric face normals.
    colors : array_like, shape (3,) or (m, 3), optional
        One RGB color for the mesh or one RGB color per face. Components must
        be integers in [0, 255] and are copied to uint8. None leaves color
        selection to the renderer.

    Attributes
    ----------
    vertices : numpy.ndarray
        Read-only float64 positions.
    faces : numpy.ndarray
        Read-only integer triangle indices.
    normals : numpy.ndarray or None
        Read-only optional vertex normals.
    colors : numpy.ndarray or None
        Read-only optional RGB colors.

    Raises
    ------
    ValueError
        If an array has an invalid shape, dtype, index, or value.

    Notes
    -----
    The front normal follows the right-hand cross product
    ``(v2 - v1) x (v3 - v1)``. Closed primitives point outward. LiquidRed uses
    +x right, +y down, and +z forward; the plane's front is -Y (up).
    For an unclipped triangle in front of the eye, a front-facing triangle
    has positive ``point_position_wrt_line(v1, v2, v3.x, v3.y)`` after
    projection. Screen y grows down, so do not apply a y-up screen rule.

    Fields cannot be reassigned and arrays are copied and made read-only to
    keep cached normals consistent. Construct a new mesh to change geometry.
    Array equality is not defined; compare individual arrays with NumPy.
    """

    vertices: np.ndarray = field(repr=False)
    faces: np.ndarray = field(repr=False)
    normals: np.ndarray | None = field(default=None, repr=False)
    colors: np.ndarray | None = field(default=None, repr=False)
    _face_normals: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        vertices = _real_triples(self.vertices, "vertices")
        faces = _array(self.faces, "faces")
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
            raise ValueError("faces must have shape (m, 3) and an integer dtype")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("faces indices must be in [0, number of vertices)")
        faces = np.array(faces, dtype=np.intp, copy=True)

        normals = None
        if self.normals is not None:
            normals = _real_triples(self.normals, "normals")
            if normals.shape != vertices.shape:
                raise ValueError("normals must have shape (number of vertices, 3)")

        colors = None
        if self.colors is not None:
            colors = _array(self.colors, "colors")
            if colors.shape not in ((3,), (len(faces), 3)) or colors.dtype.kind not in "iu":
                raise ValueError("colors must have shape (3,) or (number of faces, 3) and an integer dtype")
            if np.any(colors < 0) or np.any(colors > 255):
                raise ValueError("colors components must be in [0, 255]")
            colors = np.array(colors, dtype=np.uint8, copy=True)

        triangles = vertices[faces]
        with np.errstate(over="ignore"):
            edges = triangles[:, 1:] - triangles[:, :1]
        overflow = np.any(~np.isfinite(edges), axis=(1, 2))
        if np.any(overflow):
            half_triangles = triangles[overflow] * 0.5
            edges[overflow] = half_triangles[:, 1:] - half_triangles[:, :1]
        edge_one = _scaled_vectors(edges[:, 0])
        edge_two = _scaled_vectors(edges[:, 1])
        face_normals = _unit_vectors(np.cross(edge_one, edge_two))

        for name, array in (
            ("vertices", vertices),
            ("faces", faces),
            ("normals", normals),
            ("colors", colors),
            ("_face_normals", face_normals),
        ):
            if array is not None:
                array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def face_normals(self):
        """
        Return geometric normals calculated once during construction.

        Returns
        -------
        numpy.ndarray, shape (m, 3)
            Read-only unit normals in face order. Zero-area triangles have
            zero normals. Repeated access returns the same cached array.
        """
        return self._face_normals

    @classmethod
    def box(cls, w, h, d):
        """
        Create an origin-centred box with eight vertices and twelve triangles.

        Parameters
        ----------
        w, h, d : float
            Finite positive extents along x, y, and z, respectively.

        Returns
        -------
        Mesh
            Closed box with outward winding and shared corner vertices.

        Raises
        ------
        ValueError
            If an extent is not finite and positive.
        """
        width = _positive_dimension(w, "w") / 2
        height = _positive_dimension(h, "h") / 2
        depth = _positive_dimension(d, "d") / 2
        vertices = np.array(
            [
                [-width, -height, -depth],
                [width, -height, -depth],
                [width, height, -depth],
                [-width, height, -depth],
                [-width, -height, depth],
                [width, -height, depth],
                [width, height, depth],
                [-width, height, depth],
            ]
        )
        faces = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ]
        return cls(vertices, faces)

    @classmethod
    def plane(cls, w, d):
        """
        Create a two-triangle x/z plane centred at the origin, facing -Y.

        Parameters
        ----------
        w, d : float
            Finite positive extents along x and z, respectively.

        Returns
        -------
        Mesh
            Four shared corners at y=0, wound with their front pointing up.

        Raises
        ------
        ValueError
            If an extent is not finite and positive.

        Notes
        -----
        A plane has no enclosed volume. Test its normal against -Y rather
        than using the centre-to-face dot product, which is zero for a plane.
        """
        width = _positive_dimension(w, "w") / 2
        depth = _positive_dimension(d, "d") / 2
        return cls(
            [[-width, 0, -depth], [width, 0, -depth], [width, 0, depth], [-width, 0, depth]], [[0, 1, 2], [0, 2, 3]]
        )

    @classmethod
    def cylinder(cls, r, h, seg):
        """
        Create a capped cylinder centred at the origin along the y axis.

        Parameters
        ----------
        r, h : float
            Finite positive radius and height.
        seg : int
            Number of segments around the circumference, at least three.

        Returns
        -------
        Mesh
            Outward-wound cylinder with ``2 * seg + 2`` vertices and
            ``4 * seg`` triangles. Caps lie at y=-h/2 and y=h/2.

        Raises
        ------
        ValueError
            If a dimension or segment count is invalid.
        """
        radius = _positive_dimension(r, "r")
        height = _positive_dimension(h, "h") / 2
        segments = _segments(seg)
        vertices = np.vstack(
            (_ring(radius, -height, segments), _ring(radius, height, segments), [0, -height, 0], [0, height, 0])
        )
        top_center, bottom_center = 2 * segments, 2 * segments + 1
        faces = []
        for current in range(segments):
            following = (current + 1) % segments
            lower, lower_next = current + segments, following + segments
            faces.extend(
                [
                    [current, lower, lower_next],
                    [current, lower_next, following],
                    [top_center, current, following],
                    [bottom_center, lower_next, lower],
                ]
            )
        return cls(vertices, faces)

    @classmethod
    def cone(cls, r, h, seg):
        """
        Create a capped cone pointing up along -Y.

        Parameters
        ----------
        r, h : float
            Finite positive base radius and height.
        seg : int
            Number of segments around the base, at least three.

        Returns
        -------
        Mesh
            Outward-wound cone with ``seg + 2`` vertices and ``2 * seg``
            triangles. The apex is at y=-h/2 and the base at y=h/2, so the
            midpoint of the axial extent is the origin, not the centroid.

        Raises
        ------
        ValueError
            If a dimension or segment count is invalid.
        """
        radius = _positive_dimension(r, "r")
        height = _positive_dimension(h, "h") / 2
        segments = _segments(seg)
        vertices = np.vstack((_ring(radius, height, segments), [0, -height, 0], [0, height, 0]))
        apex, base_center = segments, segments + 1
        faces = []
        for current in range(segments):
            following = (current + 1) % segments
            faces.extend([[current, following, apex], [base_center, following, current]])
        return cls(vertices, faces)

    @classmethod
    def sphere(cls, r, seg):
        """
        Create an origin-centred sphere with shared poles and outward winding.

        Parameters
        ----------
        r : float
            Finite positive radius.
        seg : int
            Longitude segments and pole-to-pole latitude intervals, at least
            three. The poles are on the y axis.

        Returns
        -------
        Mesh
            ``2 + seg * (seg - 1)`` vertices and ``2 * seg * (seg - 1)``
            triangles, without duplicated seam or pole vertices.

        Raises
        ------
        ValueError
            If the radius or segment count is invalid.
        """
        radius = _positive_dimension(r, "r")
        segments = _segments(seg)
        rings = [
            _ring(radius * np.sin(latitude * np.pi / segments), -radius * np.cos(latitude * np.pi / segments), segments)
            for latitude in range(1, segments)
        ]
        vertices = np.vstack(([0, -radius, 0], *rings, [0, radius, 0]))
        bottom = len(vertices) - 1
        last_ring = 1 + (segments - 2) * segments
        faces = []
        for current in range(segments):
            following = (current + 1) % segments
            faces.append([0, 1 + current, 1 + following])
            for ring in range(segments - 2):
                upper = 1 + ring * segments
                lower = upper + segments
                faces.extend(
                    [
                        [upper + current, lower + current, lower + following],
                        [upper + current, lower + following, upper + following],
                    ]
                )
            faces.append([last_ring + current, bottom, last_ring + following])
        return cls(vertices, faces)
    
    @classmethod
    def from_obj(cls, path_or_file, scale=1.0, flip_y=True):
        """
        Load a Wavefront OBJ model into a ``Mesh``.

        Parameters
        ----------
        path_or_file : str, os.PathLike, or file-like
            Path to an ``.obj`` file or an open text stream yielding lines.
        scale : float, optional
            Finite positive uniform scale factor applied to vertex positions.
        flip_y : bool, optional
            If True (default), negate the y axis (OBJ y-up to LiquidRed
            y-down) and reverse face winding to preserve outward normals.

        Returns
        -------
        Mesh
            Loaded mesh with indexed vertices, triangulated faces, and
            averaged per-vertex normals if ``vn`` indices are referenced.

        Raises
        ------
        ValueError
            If ``scale`` is invalid or any OBJ line is malformed (with the
            1-based line number in the message).
        """
        scale = _positive_dimension(scale, "scale")
        vertices = []
        normals = []
        faces = []
        normal_sums = {}

        if isinstance(path_or_file, (str, os.PathLike)):
            with open(path_or_file, encoding="utf-8") as f:
                lines = f.readlines()
        else:
            lines = path_or_file.readlines()

        for line_no, raw in enumerate(lines, start=1):
            line = raw.split("#", 1)[0].split()
            if not line:
                continue
            decide = line[0]
            if decide == "v":
                if len(line) < 4:
                    raise ValueError(f"Line {line_no}: vertex must contain at least 3 coordinates")
                try:
                    x, y, z = float(line[1]), float(line[2]), float(line[3])
                except ValueError as err:
                    raise ValueError(f"Line {line_no}: invalid float in vertex") from err
                if flip_y:
                    y = -y
                vertices.append((scale * x, scale * y, scale * z))
            elif decide == "vn":
                if len(line) != 4:
                    raise ValueError(f"Line {line_no}: normal must contain 3 numbers")
                try:
                    nx, ny, nz = float(line[1]), float(line[2]), float(line[3])
                except ValueError as err:
                    raise ValueError(f"Line {line_no}: invalid float in normal") from err
                if flip_y:
                    ny = -ny
                normals.append((nx, ny, nz))
            elif decide == "f":
                if len(line) < 4:
                    raise ValueError(f"Line {line_no}: face must contain at least 3 vertices")
                face_v = []
                for token in line[1:]:
                    parts = token.split("/")
                    if (
                        len(parts) > 3 or not parts[0] or (len(parts) == 2 and not parts[1]) or (len(parts) == 3 and not parts[1] and not parts[2])):
                        raise ValueError(f"Line {line_no}: malformed face entry")

                    v_idx = _resolve_index(parts[0], len(vertices), line_no, "vertex")
                    face_v.append(v_idx)

                    if len(parts) == 3 and parts[2]:
                        vn_idx = _resolve_index(parts[2], len(normals), line_no, "normal")
                        if v_idx not in normal_sums:
                            normal_sums[v_idx] = np.zeros(3, dtype=np.float64)
                        normal_sums[v_idx] += normals[vn_idx]

                for k in range(1, len(face_v) - 1):
                    if flip_y:
                        faces.append([face_v[0], face_v[k + 1], face_v[k]])
                    else:
                        faces.append([face_v[0], face_v[k], face_v[k + 1]])

        verts_arr = np.array(vertices, dtype=np.float64) if vertices else np.empty((0, 3), dtype=np.float64)
        faces_arr = np.array(faces, dtype=np.intp) if faces else np.empty((0, 3), dtype=np.intp)

        if normal_sums:
            raw_normals = np.zeros((len(vertices), 3), dtype=np.float64)
            for v_idx, vec in normal_sums.items():
                raw_normals[v_idx] = vec
            normals_arr = _unit_vectors(raw_normals)
        else:
            normals_arr = None

        return cls(verts_arr, faces_arr, normals=normals_arr)
        