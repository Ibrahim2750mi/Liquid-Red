"""Validated indexed triangle meshes and origin-centred primitive shapes."""

import os
import warnings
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


_DEFAULT_OBJ_COLOR = (200, 200, 200)


def _vertex_color(line):
    """Return the ``(r, g, b)`` of a ``v x y z r g b`` line, or None if it has no colour."""
    if len(line) != 7:
        return None
    try:
        return tuple(float(c) for c in line[4:7])
    except ValueError:
        return None


def _to_rgb8(rgb):
    return tuple(int(min(255, max(0, round(c * 255)))) for c in rgb)


_TEXTURE_CACHE = {}


def _load_texture(path):
    """Load a ``map_Kd`` texture as an RGB array, reusing it while the file is unchanged."""
    from .image import load_png

    stat = os.stat(path)
    key = (os.path.realpath(path), stat.st_mtime_ns, stat.st_size)
    if key not in _TEXTURE_CACHE:
        _TEXTURE_CACHE.clear()  # keep only the latest few textures' worth of memory
        _TEXTURE_CACHE[key] = load_png(path)
    return _TEXTURE_CACHE[key]


def _read_mtl(path_or_file, folder=None):
    """
    Read the materials in an MTL file.

    Returns ``{name: (kd, texture)}`` where ``kd`` is the ``Kd`` colour as three floats
    from 0 to 1 (or None) and ``texture`` is the ``map_Kd`` image as an RGB array (or None).
    Texture paths are relative to the MTL file's folder, or to ``folder`` for an open file.
    """
    try:
        if isinstance(path_or_file, (str, os.PathLike)):
            folder = os.path.dirname(os.fspath(path_or_file))
            with open(path_or_file, encoding="utf-8") as f:
                lines = f.readlines()
        else:
            lines = path_or_file.readlines()
    except OSError as err:
        warnings.warn(f"Could not read material file {path_or_file!r}: {err}", stacklevel=3)
        return {}

    kd = {}
    maps = {}
    order = []
    name = None
    for raw in lines:
        line = raw.split("#", 1)[0].split()
        if not line:
            continue
        if line[0] == "newmtl":
            name = " ".join(line[1:])
            order.append(name)
        elif line[0] == "Kd" and name is not None:
            try:
                values = [float(c) for c in line[1:4]]
            except ValueError:
                continue
            if len(values) == 1:
                values *= 3  # "Kd r" means r = g = b
            if len(values) == 3:
                kd[name] = tuple(values)
        elif line[0] == "map_Kd" and name is not None and len(line) > 1:
            maps[name] = line[-1].replace("\\", "/")  # options like -s come before the file name

    materials = {}
    for name in order:
        texture = None
        if name in maps:
            path = maps[name]
            if not os.path.isabs(path) and folder is not None:
                path = os.path.join(folder, path)
            if os.path.isabs(path) or folder is not None:
                try:
                    texture = _load_texture(path)
                except (OSError, ValueError) as err:
                    warnings.warn(f"Could not read texture {maps[name]!r} for material {name!r}: {err}", stacklevel=3)
        if name in kd or texture is not None:
            materials[name] = (kd.get(name), texture)
    return materials


def _texel(texture, u, v):
    """Return the texture colour at ``(u, v)``: u goes right, v goes up, repeating outside 0 to 1."""
    height, width = texture.shape[:2]
    if not 0.0 <= u <= 1.0:
        u -= np.floor(u)
    if not 0.0 <= v <= 1.0:
        v -= np.floor(v)
    x = min(int(u * width), width - 1)
    y = min(int((1.0 - v) * height), height - 1)
    return texture[y, x]


def _material_color(material, uv):
    """Colour of one face: the texture at the face's texture coordinate times Kd, or just Kd."""
    kd, texture = material
    if texture is not None and uv is not None:
        texel = _texel(texture, uv[0], uv[1]).astype(float) / 255.0
        return _to_rgb8(texel * (1.0, 1.0, 1.0) if kd is None else texel * kd)
    if kd is not None:
        return _to_rgb8(kd)
    return _DEFAULT_OBJ_COLOR


def _face_colors(faces, face_materials, materials, vertex_colors, face_uvs=None):
    """Pick one colour per face: materials first, then averaged vertex colours, else None."""
    if len(faces) == 0:
        return None
    if materials and any(m in materials for m in face_materials):
        if face_uvs is None:
            face_uvs = [None] * len(faces)
        colors = np.array(
            [
                _material_color(materials[m], uv) if m in materials else _DEFAULT_OBJ_COLOR
                for m, uv in zip(face_materials, face_uvs, strict=True)
            ],
            dtype=np.uint8,
        )
    elif vertex_colors and all(c is not None for c in vertex_colors):
        corner = np.array(vertex_colors, dtype=np.float64)[faces]
        colors = np.clip(np.round(corner.mean(axis=1) * 255), 0, 255).astype(np.uint8)
    else:
        return None
    if np.all(colors == colors[0]):
        return colors[0].copy()
    return colors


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
    _bounds_center: np.ndarray = field(init=False, repr=False)
    _bounds_radius: float = field(init=False, repr=False)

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

        if len(vertices):
            bounds_min = np.min(vertices, axis=0)
            bounds_max = np.max(vertices, axis=0)
            bounds_center = (bounds_min + bounds_max) / 2.0
            offsets = vertices - bounds_center
            scales = np.max(np.abs(offsets), axis=1)

            with np.errstate(over="ignore", under="ignore"):
                scaled_offsets = np.divide(
                    offsets,
                    scales[:, None],
                    out=np.zeros_like(offsets),
                    where=scales[:, None] != 0,
                )
                scaled_lengths = np.linalg.norm(scaled_offsets, axis=1)
                bounds_radius = float(np.max(scales * scaled_lengths))
        else:
            bounds_center = np.zeros(3, dtype=np.float64)
            bounds_radius = 0.0

        for name, array in (
            ("vertices", vertices),
            ("faces", faces),
            ("normals", normals),
            ("colors", colors),
            ("_face_normals", face_normals),
            ("_bounds_center", bounds_center),
        ):
            if array is not None:
                array.setflags(write=False)
            object.__setattr__(self, name, array)

        object.__setattr__(self, "_bounds_radius", bounds_radius)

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
    def from_obj(cls, path_or_file, scale=1.0, flip_y=True, mtl=None):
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
        mtl : str, os.PathLike, or file-like, optional
            Material file to read colours from instead of the ones named by
            ``mtllib``. Needed for colours when ``path_or_file`` is an open
            stream, since ``mtllib`` paths are relative to the OBJ's folder.

        Returns
        -------
        Mesh
            Loaded mesh with indexed vertices, triangulated faces, and
            averaged per-vertex normals if ``vn`` indices are referenced.

        Notes
        -----
        Colours come from the material colour (``Kd``) of the ``usemtl``
        active for each face. If the material has a PNG texture (``map_Kd``),
        the face takes the texture's colour at the centre of its texture
        coordinates (``vt``), times ``Kd``; this is how kits such as Kenney's
        store their colours, in one small palette image. If the file has no
        materials, colours come from vertex
        colours (``v x y z r g b``) averaged over each face's corners. Faces
        before any ``usemtl``, or using a material the ``.mtl`` doesn't define,
        are grey ``(200, 200, 200)``. If every face has the same colour,
        ``colors`` is a single ``(3,)`` colour. A model with no colour data
        has ``colors=None``. A missing ``.mtl`` file gives a warning and the
        model still loads.

        Raises
        ------
        ValueError
            If ``scale`` is invalid or any OBJ line is malformed (with the
            1-based line number in the message).
        """
        scale = _positive_dimension(scale, "scale")
        vertices = []
        vertex_colors = []
        texcoords = []
        normals = []
        faces = []
        face_materials = []
        face_uvs = []
        normal_sums = {}
        mtl_files = []
        material = None

        if isinstance(path_or_file, (str, os.PathLike)):
            folder = os.path.dirname(os.fspath(path_or_file))
            with open(path_or_file, encoding="utf-8") as f:
                lines = f.readlines()
        else:
            folder = None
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
                vertex_colors.append(_vertex_color(line))
            elif decide == "vt":
                # Texture coordinates only pick colours, so a bad one is skipped rather than an error.
                try:
                    texcoords.append((float(line[1]), float(line[2]) if len(line) > 2 else 0.0))
                except (IndexError, ValueError):
                    texcoords.append(None)
            elif decide == "mtllib":
                mtl_files.extend(line[1:])
            elif decide == "usemtl":
                material = " ".join(line[1:]) or None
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
                face_t = []
                for token in line[1:]:
                    parts = token.split("/")
                    if (
                        len(parts) > 3
                        or not parts[0]
                        or (len(parts) == 2 and not parts[1])
                        or (len(parts) == 3 and not parts[1] and not parts[2])
                    ):
                        raise ValueError(f"Line {line_no}: malformed face entry")

                    v_idx = _resolve_index(parts[0], len(vertices), line_no, "vertex")
                    face_v.append(v_idx)
                    if len(parts) >= 2 and parts[1]:
                        face_t.append(texcoords[_resolve_index(parts[1], len(texcoords), line_no, "texture")])

                    if len(parts) == 3 and parts[2]:
                        vn_idx = _resolve_index(parts[2], len(normals), line_no, "normal")
                        if v_idx not in normal_sums:
                            normal_sums[v_idx] = np.zeros(3, dtype=np.float64)
                        normal_sums[v_idx] += normals[vn_idx]

                has_uv = len(face_t) == len(face_v) and all(t is not None for t in face_t)
                for k in range(1, len(face_v) - 1):
                    if flip_y:
                        faces.append([face_v[0], face_v[k + 1], face_v[k]])
                    else:
                        faces.append([face_v[0], face_v[k], face_v[k + 1]])
                    face_materials.append(material)
                    if has_uv:
                        corners = (face_t[0], face_t[k], face_t[k + 1])
                        face_uvs.append((sum(t[0] for t in corners) / 3.0, sum(t[1] for t in corners) / 3.0))
                    else:
                        face_uvs.append(None)

        verts_arr = np.array(vertices, dtype=np.float64) if vertices else np.empty((0, 3), dtype=np.float64)
        faces_arr = np.array(faces, dtype=np.intp) if faces else np.empty((0, 3), dtype=np.intp)

        if normal_sums:
            raw_normals = np.zeros((len(vertices), 3), dtype=np.float64)
            for v_idx, vec in normal_sums.items():
                raw_normals[v_idx] = vec
            normals_arr = _unit_vectors(raw_normals)
        else:
            normals_arr = None

        if mtl is not None:
            materials = _read_mtl(mtl, folder)
        elif mtl_files and folder is not None:
            materials = {}
            for name in mtl_files:
                materials.update(_read_mtl(os.path.join(folder, name)))
        else:
            materials = {}

        colors = _face_colors(faces_arr, face_materials, materials, vertex_colors, face_uvs)
        return cls(verts_arr, faces_arr, normals=normals_arr, colors=colors)
        