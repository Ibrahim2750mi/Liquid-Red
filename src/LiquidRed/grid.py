import os
import sys
from functools import wraps
from inspect import signature
from itertools import pairwise
from math import isfinite
from numbers import Real
from time import monotonic
from typing import Any

import numpy as np

try:
    from numba import get_num_threads as numba_threads
    from numba import njit, prange
except ImportError:
    njit = None
    prange = range

    def numba_threads():
        return 1

from .geometry import Point3d, compute_surface_normal, get_lambert_char, point_position_wrt_line
from .image import save_png
from .light import Light
from .transform import Transform, transform_normals, transform_points


def _rasterize_rows(
    triangles,
    colors,
    z_buffer,
    color_buffer,
    color_mask,
    overlay,
    depth_test,
    indices,
    top,
    bottom,
):
    """
    Rasterize the triangles listed in ``indices`` into rows ``top`` to ``bottom`` (inclusive).

    Triangles are drawn in the order listed, so where two have the same depth the result does
    not depend on how the rows are split up.
    """
    height, width = z_buffer.shape

    for index in indices:
        v1 = triangles[index, 0]
        v2 = triangles[index, 1]
        v3 = triangles[index, 2]

        min_x = max(0, int(np.floor(min(v1[0], v2[0], v3[0]))))
        max_x = min(width - 1, int(np.ceil(max(v1[0], v2[0], v3[0]))))
        min_y = max(0, int(np.floor(min(v1[1], v2[1], v3[1]))))
        max_y = min(height - 1, int(np.ceil(max(v1[1], v2[1], v3[1]))))

        if min_x >= max_x or min_y >= max_y:
            continue

        area = (
            (v3[0] - v1[0]) * (v2[1] - v1[1])
            - (v3[1] - v1[1]) * (v2[0] - v1[0])
        )

        if area == 0.0:
            continue

        threshold = -1e-9 * area

        inv_z3 = 1.0 / v3[2]
        inv_z1 = (1.0 / v1[2] - inv_z3) / area
        inv_z2 = (1.0 / v2[2] - inv_z3) / area

        # Only the rows in this call's range. This comes after the skip test above, so a
        # range that holds just one row of a triangle still draws that row.
        row_start = max(min_y, top)
        row_end = min(max_y, bottom)

        for y in range(row_start, row_end + 1):
            for x in range(min_x, max_x + 1):
                e1 = (
                    (x - v2[0]) * (v3[1] - v2[1])
                    - (y - v2[1]) * (v3[0] - v2[0])
                )
                e2 = (
                    (x - v3[0]) * (v1[1] - v3[1])
                    - (y - v3[1]) * (v1[0] - v3[0])
                )
                e3 = area - e1 - e2

                if area > 0:
                    inside = (
                        e1 >= threshold
                        and e2 >= threshold
                        and e3 >= threshold
                    )
                else:
                    inside = (
                        e1 <= threshold
                        and e2 <= threshold
                        and e3 <= threshold
                    )

                if not inside:
                    continue

                if depth_test:
                    if overlay:
                        visible = True
                    else:
                        inv_z = e1 * inv_z1 + e2 * inv_z2 + inv_z3
                        z = 1.0 / inv_z
                        visible = z < z_buffer[y, x]

                        if visible:
                            z_buffer[y, x] = z
                else:
                    visible = True

                if visible:
                    color_buffer[y, x] = colors[index]
                    color_mask[y, x] = True


def _rasterize_triangles_kernel(
    triangles,
    colors,
    z_buffer,
    color_buffer,
    color_mask,
    overlay,
    depth_test,
):
    """Rasterize projected RGB triangles directly into the render buffers, on one core."""
    _rasterize_rows(
        triangles,
        colors,
        z_buffer,
        color_buffer,
        color_mask,
        overlay,
        depth_test,
        np.arange(len(triangles)),
        0,
        z_buffer.shape[0] - 1,
    )


# Rows per band in the parallel kernel. Thin bands, dealt out to the workers in turn, spread
# the busy part of the screen evenly across cores.
_BAND_HEIGHT = 8

# Below this many pixels the parallel kernel's thread start-up costs more than it saves
# (measured on a 4-core laptop: about 15 microseconds a call).
_PARALLEL_MIN_PIXELS = 64 * 32


def _band_lists(triangles, height, width, band_height):
    """
    List, for each band of rows, the triangles whose bounding box reaches it, in drawing order.

    Returns ``(offsets, indices)``: band ``b``'s triangles are ``indices[offsets[b]:offsets[b + 1]]``.
    Triangles that are off screen or too thin to draw are left out, using the same test as
    ``_rasterize_rows``, which still checks every pixel itself.
    """
    bands = (height + band_height - 1) // band_height
    count = len(triangles)
    first = np.empty(count, dtype=np.int64)
    last = np.empty(count, dtype=np.int64)
    sizes = np.zeros(bands + 1, dtype=np.int64)

    for index in range(count):
        ys = triangles[index, :, 1]
        xs = triangles[index, :, 0]
        min_y = max(0, int(np.floor(min(ys[0], ys[1], ys[2]))))
        max_y = min(height - 1, int(np.ceil(max(ys[0], ys[1], ys[2]))))
        min_x = max(0, int(np.floor(min(xs[0], xs[1], xs[2]))))
        max_x = min(width - 1, int(np.ceil(max(xs[0], xs[1], xs[2]))))
        if min_x >= max_x or min_y >= max_y:
            first[index] = 1
            last[index] = 0
            continue
        first[index] = min_y // band_height
        last[index] = max_y // band_height
        for band in range(first[index], last[index] + 1):
            sizes[band + 1] += 1

    offsets = np.cumsum(sizes)
    fill = offsets[:-1].copy()
    indices = np.empty(offsets[-1], dtype=np.int64)
    for index in range(count):
        for band in range(first[index], last[index] + 1):
            indices[fill[band]] = index
            fill[band] += 1
    return offsets, indices


def _rasterize_triangles_parallel(
    triangles,
    colors,
    z_buffer,
    color_buffer,
    color_mask,
    overlay,
    depth_test,
    band_height,
    workers,
):
    """
    Rasterize projected RGB triangles with the rows split between ``workers`` cores.

    The canvas is cut into bands of ``band_height`` rows, and each band gets the list of
    triangles that reach it (see ``_band_lists``). Worker ``w`` draws bands ``w``,
    ``w + workers``, ``w + 2 * workers`` and so on, so every worker gets some of the busy middle
    of the screen. Bands never share a pixel, so workers never write to the same place, and
    every band draws its triangles in the original order. The result is the same as the
    one-core kernel.
    """
    height, width = z_buffer.shape
    bands = (height + band_height - 1) // band_height
    offsets, indices = _band_lists(triangles, height, width, band_height)
    for worker in prange(workers):
        for band in range(worker, bands, workers):
            top = band * band_height
            bottom = min(height - 1, top + band_height - 1)
            _rasterize_rows(
                triangles,
                colors,
                z_buffer,
                color_buffer,
                color_mask,
                overlay,
                depth_test,
                indices[offsets[band] : offsets[band + 1]],
                top,
                bottom,
            )


if njit is not None:
    _rasterize_rows = njit(cache=True)(_rasterize_rows)
    _band_lists = njit(cache=True)(_band_lists)
    _rasterize_triangles_kernel = njit(cache=True)(_rasterize_triangles_kernel)
    _rasterize_triangles_parallel = njit(cache=True, parallel=True)(_rasterize_triangles_parallel)


def _rasterize_batch(triangles, colors, z_buffer, color_buffer, color_mask, overlay, depth_test):
    """Rasterize a batch with the numba kernels, spread over cores when the canvas is large enough."""
    if numba_threads() > 1 and z_buffer.size >= _PARALLEL_MIN_PIXELS:
        _rasterize_triangles_parallel(
            triangles, colors, z_buffer, color_buffer, color_mask, overlay, depth_test, _BAND_HEIGHT, numba_threads()
        )
    else:
        _rasterize_triangles_kernel(triangles, colors, z_buffer, color_buffer, color_mask, overlay, depth_test)


# 3x5 bitmap font. Each string represents five rows of three pixels.
_FONT_3X5 = {
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"),
    "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "111", "101", "101"),
    "N": ("101", "111", "111", "111", "101"),
    "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "111", "011"),
    "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"),
    "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    "Z": ("111", "001", "010", "100", "111"),
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("110", "001", "010", "100", "111"),
    "3": ("110", "001", "010", "001", "110"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "110", "001", "110"),
    "6": ("011", "100", "110", "101", "010"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("010", "101", "010", "101", "010"),
    "9": ("010", "101", "011", "001", "110"),
    ":": ("000", "010", "000", "010", "000"),
    ".": ("000", "000", "000", "000", "010"),
    "/": ("001", "001", "010", "100", "100"),
    "-": ("000", "000", "111", "000", "000"),
    "!": ("010", "010", "010", "000", "010"),
    " ": ("000", "000", "000", "000", "000"),
}

# Darkest lit character of the shading ramp; blob shadows use it on the character path.
_DARKEST_CHAR = get_lambert_char(0.0)


def _is_finite_point(point: Point3d) -> bool:
    """Return True if all coordinates of ``point`` are finite numbers."""
    return isfinite(point.x) and isfinite(point.y) and isfinite(point.z)


def _validate_near(near: float) -> float:
    """Validate and convert ``near`` into a positive finite float."""
    if isinstance(near, (bool, np.bool_)) or not isinstance(near, Real):
        raise ValueError(f"near must be a positive finite number, got {near!r}")
    try:
        value = float(near)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"near must be a positive finite number, got {near!r}") from error
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"near must be a positive finite number, got {near!r}")
    return value


def interpolate_attribute(attr_a: Any, attr_b: Any, t: float) -> Any:
    """
    Linearly interpolate a scalar, tuple/list, or ndarray attribute at ``t``.

    Parameters
    ----------
    attr_a, attr_b : float, tuple, list, np.ndarray, or None
        Attribute values at the edge start and end vertices.
    t : float
        Interpolation fraction in ``[0, 1]`` along ``attr_a -> attr_b``.

    Returns
    -------
    Any
        Interpolated attribute value (computed in float for integer arrays).
    """
    if attr_a is None and attr_b is None:
        return None
    if isinstance(attr_a, np.ndarray) and isinstance(attr_b, np.ndarray):
        if attr_a.shape != attr_b.shape:
            raise ValueError(f"ndarray attribute shapes differ: {attr_a.shape} vs {attr_b.shape}")
        if not (
            (np.issubdtype(attr_a.dtype, np.integer) or np.issubdtype(attr_a.dtype, np.floating))
            and (np.issubdtype(attr_b.dtype, np.integer) or np.issubdtype(attr_b.dtype, np.floating))
        ):
            raise TypeError(f"Unsupported ndarray dtypes: {attr_a.dtype} and {attr_b.dtype}")
        arr_a = np.asarray(attr_a, dtype=float)
        return arr_a + float(t) * (np.asarray(attr_b, dtype=float) - arr_a)
    if isinstance(attr_a, (tuple, list)) and isinstance(attr_b, (tuple, list)):
        seq_type = list if isinstance(attr_a, list) else tuple
        return seq_type(interpolate_attribute(a, b, t) for a, b in zip(attr_a, attr_b, strict=True))
    if (
        isinstance(attr_a, (Real, np.number))
        and not isinstance(attr_a, (bool, np.bool_))
        and isinstance(attr_b, (Real, np.number))
        and not isinstance(attr_b, (bool, np.bool_))
    ):
        fa, fb = float(attr_a), float(attr_b)
        return fa + float(t) * (fb - fa)
    raise TypeError(f"Unsupported or mismatched attribute types: {type(attr_a).__name__} and {type(attr_b).__name__}")


def _intersect_near_edge(
    s: Point3d,
    ds: float,
    e: Point3d,
    de: float,
    near: float,
) -> tuple[Point3d, float, bool]:
    """Compute canonical near-plane intersection ``(point, t, swapped)`` for edge ``s -> e``."""
    if (s.z, s.x, s.y) <= (e.z, e.x, e.y):
        lo, d_lo, hi, d_hi, swapped = s, ds, e, de, False
    else:
        lo, d_lo, hi, d_hi, swapped = e, de, s, ds, True
    t = min(1.0, max(0.0, d_lo / (d_lo - d_hi)))
    point = Point3d(lo.x + t * (hi.x - lo.x), lo.y + t * (hi.y - lo.y), float(near))
    return point, t, swapped


def _clip_polygon_near(
    poly: tuple[Point3d, Point3d, Point3d],
    near: float,
    attrs: tuple[Any, Any, Any] | None = None,
) -> list[Any]:
    """Clip a triangle against ``z >= near`` and optionally interpolate vertex attributes."""
    near_val = _validate_near(near)
    if not all(_is_finite_point(p) for p in poly):
        return []
    dists = [p.z - near_val for p in poly]
    if all(d >= 0.0 for d in dists):
        tri = (poly[0], poly[1], poly[2])
        return [(tri, tuple(attrs))] if attrs is not None else [tri]
    if all(d <= 0.0 for d in dists):
        return []

    out_pts: list[Point3d] = []
    out_attrs: list[Any] = []

    def _emit_intersection(s: Point3d, ds: float, e: Point3d, de: float, attr_s: Any, attr_e: Any) -> None:
        pt, t, swapped = _intersect_near_edge(s, ds, e, de, near_val)
        out_pts.append(pt)
        if attrs is not None:
            interp = interpolate_attribute(attr_e, attr_s, t) if swapped else interpolate_attribute(attr_s, attr_e, t)
            out_attrs.append(interp)

    for i in range(3):
        j = (i + 1) % 3
        s, ds = poly[i], dists[i]
        e, de = poly[j], dists[j]
        attr_s = attrs[i] if attrs is not None else None
        attr_e = attrs[j] if attrs is not None else None
        s_in, e_in = ds >= 0.0, de >= 0.0
        if s_in and e_in:
            out_pts.append(e)
            if attrs is not None:
                out_attrs.append(attr_e)
        elif s_in and not e_in:
            if ds > 0.0:
                _emit_intersection(s, ds, e, de, attr_s, attr_e)
        elif not s_in and e_in:
            if de > 0.0:
                _emit_intersection(s, ds, e, de, attr_s, attr_e)
            out_pts.append(e)
            if attrs is not None:
                out_attrs.append(attr_e)

    if len(out_pts) < 3:
        return []
    if attrs is not None:
        return [
            ((out_pts[0], out_pts[i], out_pts[i + 1]), (out_attrs[0], out_attrs[i], out_attrs[i + 1]))
            for i in range(1, len(out_pts) - 1)
        ]
    return [(out_pts[0], out_pts[i], out_pts[i + 1]) for i in range(1, len(out_pts) - 1)]


def clip_triangle_near(
    v1: Point3d,
    v2: Point3d,
    v3: Point3d,
    near: float = 0.1,
) -> list[tuple[Point3d, Point3d, Point3d]]:
    """
    Clip a camera-space triangle against ``z >= near``, preserving winding order.

    Parameters
    ----------
    v1, v2, v3 : Point3d
        Triangle vertices in camera space.
    near : float, optional
        Positive near-plane distance along camera ``+z``. Default is ``0.1``.

    Returns
    -------
    list of tuple[Point3d, Point3d, Point3d]
        Zero, one, or two camera-space triangles in ``z >= near``.
    """
    return _clip_polygon_near((v1, v2, v3), near)


def clip_triangle_attributes(
    v1: Point3d,
    v2: Point3d,
    v3: Point3d,
    attrs: tuple[Any, Any, Any],
    near: float = 0.1,
) -> list[tuple[tuple[Point3d, Point3d, Point3d], tuple[Any, Any, Any]]]:
    """
    Clip a camera-space triangle against ``z >= near`` and interpolate attributes.

    Parameters
    ----------
    v1, v2, v3 : Point3d
        Triangle vertices in camera space.
    attrs : tuple of (Any, Any, Any)
        Per-vertex attributes ``(attr1, attr2, attr3)`` interpolated with the same ``t``.
    near : float, optional
        Positive near-plane distance along camera ``+z``. Default is ``0.1``.

    Returns
    -------
    list of tuple[tuple[Point3d, Point3d, Point3d], tuple[Any, Any, Any]]
        List of ``(triangle_vertices, triangle_attributes)`` pairs.
    """
    if not isinstance(attrs, (tuple, list)) or len(attrs) != 3:
        raise ValueError(f"attrs must be a tuple or list of 3 items, got {attrs!r}")
    return _clip_polygon_near((v1, v2, v3), near, attrs=tuple(attrs))


_CULL_MODES = ("none", "back")


def _check_cull(cull):
    """
    Validate a culling mode.

    Parameters
    ----------
    cull : str
        ``"none"`` draws every triangle, ``"back"`` skips triangles that face away from the camera.

    Raises
    ------
    ValueError
        If ``cull`` is not one of ``"none"`` or ``"back"``.
    """
    if cull not in _CULL_MODES:
        raise ValueError(f"cull must be one of {_CULL_MODES}, got {cull!r}")


def _is_back_facing(v1, v2, v3):
    """
    Tell whether a projected triangle faces away from the camera.

    Winding convention: screen y grows downward, so a front-facing triangle (one whose
    corners ``v1 -> v2 -> v3`` appear counter-clockwise on screen) has a positive
    ``point_position_wrt_line(v1, v2, v3.x, v3.y)``. This matches the ``Mesh`` winding,
    where the front normal is ``(v2 - v1) x (v3 - v1)``. A negative value means back-facing.

    Parameters
    ----------
    v1, v2, v3 : Point3d
        Screen-space vertices.

    Returns
    -------
    bool
        ``True`` if the triangle is back-facing (zero-area triangles are not).
    """
    return point_position_wrt_line(v1, v2, v3.x, v3.y) < 0


def project(func):
    """
    Clip ``draw_triangle``/``draw_line`` against ``self.near`` and project to screen space.

    Parameters
    ----------
    func : callable
        Renderer primitive method expecting screen-space ``Point3d`` arguments.

    Returns
    -------
    callable
        Wrapped method forwarding all extra positional and keyword arguments.
    """
    sig = signature(func)
    param_names = tuple(sig.parameters)[1:]
    func_name = func.__name__

    def _call_with(self, bound, pts, rest, kwargs):
        if bound is None:
            return func(self, *pts, *rest, **kwargs)
        for idx, pt in enumerate(pts):
            bound.arguments[param_names[idx]] = pt
        return func(*bound.args, **bound.kwargs)

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if func_name == "draw_triangle":
            if len(args) >= 3:
                w1, w2, w3, rest, bound = args[0], args[1], args[2], args[3:], None
            else:
                bound = sig.bind(self, *args, **kwargs)
                w1, w2, w3 = (bound.arguments[k] for k in param_names[:3])
                rest = ()
            c1, c2, c3 = self.world_to_camera(w1), self.world_to_camera(w2), self.world_to_camera(w3)
            if not (_is_finite_point(c1) and _is_finite_point(c2) and _is_finite_point(c3)):
                return None
            near = self._near
            if c1.z >= near and c2.z >= near and c3.z >= near:
                p1, p2, p3 = self.project_3d(c1), self.project_3d(c2), self.project_3d(c3)
                if _is_finite_point(p1) and _is_finite_point(p2) and _is_finite_point(p3):
                    return _call_with(self, bound, (p1, p2, p3), rest, kwargs)
                return None
            if c1.z <= near and c2.z <= near and c3.z <= near:
                return None
            proj_cache: dict[tuple[float, float, float], Point3d] = {}
            for tri in clip_triangle_near(c1, c2, c3, near=near):
                pts = []
                for p in tri:
                    key = (p.x, p.y, p.z)
                    if key not in proj_cache:
                        proj_cache[key] = self.project_3d(p)
                    pts.append(proj_cache[key])
                if all(_is_finite_point(p) for p in pts):
                    _call_with(self, bound, pts, rest, kwargs)
            return None

        if func_name == "draw_line":
            if len(args) >= 2:
                w1, w2, rest, bound = args[0], args[1], args[2:], None
            else:
                bound = sig.bind(self, *args, **kwargs)
                w1, w2 = bound.arguments[param_names[0]], bound.arguments[param_names[1]]
                rest = ()
            c1, c2 = self.world_to_camera(w1), self.world_to_camera(w2)
            if not (_is_finite_point(c1) and _is_finite_point(c2)) or c1.z < self._near or c2.z < self._near:
                return None
            p1, p2 = self.project_3d(c1), self.project_3d(c2)
            if _is_finite_point(p1) and _is_finite_point(p2):
                return _call_with(self, bound, (p1, p2), rest, kwargs)
            return None

        arg_list = [self.plot_point(arg) for arg in args]
        return func(self, *arg_list, **kwargs)

    return wrapper


class Renderer:
    """
    Renderer for ASCII-based 3D rasterization.

    This class maintains a 2D character grid and a z-buffer for depth testing,
    and provides methods to draw geometric primitives.

    Parameters
    ----------
    camera : Camera
        Camera used for projection and transformations.
    light_direction_vector : np.ndarray
        Direction vector for lighting calculations.
    canvas_width : int
        Width of the rendering grid.
    canvas_height : int
        Height of the rendering grid.
    near : float, optional
        Positive distance to the near clipping plane along camera ``+z``.
        Default is ``0.1``.

    Attributes
    ----------
    grid : np.ndarray
        2D array of characters representing the rendered frame.
    color : np.ndarray
        3D ``uint8`` RGB buffer of shape ``(canvas_height, canvas_width, 3)``
        (``H * W * 3`` bytes, e.g. 62,208 bytes at 192x108). Written alongside
        ``grid`` via a single masked assignment when ``color=`` is provided.
    color_mask : np.ndarray
        Pixels explicitly drawn in RGB, including black, that override the palette.
    z_buffer : np.ndarray
        Depth buffer storing nearest z-values per pixel.
    overlay_mask : np.ndarray or None
        Boolean array marking HUD pixels, or ``None`` before the overlay pass.
    """

    def __init__(self, camera, light_direction_vector, canvas_width, canvas_height, near=0.1):
        self._near = _validate_near(near)
        self.grid = np.full((canvas_height, canvas_width), " ", dtype="<U1")
        self.camera = camera
        self.light = (
            light_direction_vector if isinstance(light_direction_vector, Light) else Light(light_direction_vector)
        )
        self.light_direction_vector = self.light.direction
        self.z_buffer = np.full((canvas_height, canvas_width), np.inf, dtype=float)

        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self._raster_x = np.arange(canvas_width)[None, :]
        self._raster_y = np.arange(canvas_height)[:, None]

        self.color = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        self.color_mask = np.zeros(self.grid.shape, dtype=bool)
        self.overlay_mask = None
        self.fog = None

    def clear_grid(self, background=None):
        """
        End the overlay pass, clear the grid, reset the z-buffer, and fill ``color``.

        Parameters
        ----------
        background : tuple of int, optional
            RGB fill value. Omit to clear to black and allow the window's
            palette to supply its own background.
        """
        self.grid[:] = " "
        self.z_buffer[:] = np.inf
        self.color[:] = 0 if background is None else background
        self.color_mask.fill(background is not None)
        self.overlay_mask = None

    def draw_sky(self, stops=None, horizon=True):
        """
        Fill the color buffer with a vertical sky gradient.

        Parameters
        ----------
        stops : list of tuple, optional
            Gradient stops as (position, RGB color) pairs.
        horizon : bool, optional
            Anchor the gradient to the camera's horizon.
        """
        if stops is None:
            stops = [
                (0.0, (30, 80, 160)),
                (0.5, (100, 170, 220)),
                (1.0, (200, 220, 240)),
            ]

        stops = sorted(stops, key=lambda stop: stop[0])

        if len(stops) < 2:
            raise ValueError("At least two gradient stops are required")

        rows = np.arange(self.canvas_height, dtype=float)

        if horizon:
            fov_deg = self.camera.effective_fov(self.canvas_width)
            focal_px = (self.canvas_width / 2.0) / np.tan(
                np.radians(fov_deg) / 2.0
            )
            horizon_row = self.camera.horizon_row(
                self.canvas_height, focal_px
            )
            positions = (rows - horizon_row) / self.canvas_height + 0.5
        else:
            positions = rows / max(self.canvas_height - 1, 1)

        positions = np.clip(positions, 0.0, 1.0)

        stop_positions = np.array([stop[0] for stop in stops])
        colors = np.array([stop[1] for stop in stops], dtype=float)

        for channel in range(3):
            self.color[:, :, channel] = np.interp(
                positions[:, None], stop_positions, colors[:, channel]
            ).astype(np.uint8)

        self.color_mask[:] = True

    def begin_overlay(self):
        """
        Start drawing the HUD over the finished 3D scene.

        Notes
        -----
        Depth tests and depth writes are disabled until ``clear_grid()``.
        Overlay coordinates count pixels right and down from the top left.
        Later shapes cover earlier shapes, even when the new color is black.
        """
        if self.overlay_mask is None:
            self.overlay_mask = np.zeros(self.grid.shape, dtype=bool)

    def draw_rect(self, x, y, w, h, color):
        """
        Fill the visible part of a screen rectangle, starting the overlay if needed.

        Parameters
        ----------
        x, y : int
            Top-left pixel of the rectangle.
        w, h : int
            Width and height in pixels. Nonpositive sizes draw nothing.
        color : tuple of int
            RGB fill color.
        """
        left = max(0, x)
        top = max(0, y)
        right = min(self.canvas_width, x + w)
        bottom = min(self.canvas_height, y + h)
        if left >= right or top >= bottom:
            return

        self.begin_overlay()
        self.color[top:bottom, left:right] = color
        self.color_mask[top:bottom, left:right] = True
        self.overlay_mask[top:bottom, left:right] = True

    def draw_bar(self, x, y, w, h, value, color, background):
        """
        Draw a horizontal bar that fills from left to right.

        Parameters
        ----------
        x, y : int
            Top-left pixel of the bar.
        w, h : int
            Full width and height in pixels before clipping.
        value : float
            Fraction filled, clamped to [0, 1] and rounded down to whole pixels.
        color, background : tuple of int
            RGB colors of the filled and empty portions.
        """
        filled = int(w * min(1, max(0, value)))
        self.draw_rect(x, y, filled, h, color)
        self.draw_rect(x + filled, y, w - filled, h, background)

    def draw_panel(self, x, y, w, h, color, border=None):
        """
        Draw a filled screen panel with an optional one-pixel border.

        Parameters
        ----------
        x, y : int
            Top-left pixel of the panel.
        w, h : int
            Width and height in pixels, including the border.
        color : tuple of int
            RGB interior color.
        border : tuple of int, optional
            RGB color along the inside edge of the original panel.
        """
        if border is None:
            self.draw_rect(x, y, w, h, color)
        else:
            self.draw_rect(x, y, w, h, border)
            self.draw_rect(x + 1, y + 1, w - 2, h - 2, color)

    def draw_minimap(self, points, x, y, w, h, markers=(), *, color=(210, 230, 255)):
        """
        Fit a top-down track and its markers into a screen rectangle.

        Parameters
        ----------
        points : array_like of shape (N, 2) or (N, 3)
            Ordered world positions (x, z) or (x, y, z). Height is ignored.
            Repeat the first point at the end to close a loop.
        x, y : int
            Top-left pixel of the minimap.
        w, h : int
            Width and height in pixels. Nonpositive sizes draw nothing.
        markers : iterable of tuples, optional
            Each dot is (world_x, world_z, rgb) or (world_x, world_z, rgb, blink).
            Set blink to True for half a second on and half a second off.
        color : tuple of int, optional
            RGB color of the track.

        Notes
        -----
        Only the track sets the scale. World x increases rightward and z
        downward. Both axes use the same pixels per world unit. A one-pixel
        inset leaves room for dots where space permits. Empty tracks draw nothing.
        """
        if w <= 0 or h <= 0 or x >= self.canvas_width or y >= self.canvas_height or x + w <= 0 or y + h <= 0:
            return
        track = np.asarray(points, dtype=float)
        if track.size == 0:
            return
        if track.ndim != 2 or track.shape[1] not in (2, 3) or not np.isfinite(track).all():
            raise ValueError("points must be finite (x, z) or (x, y, z) positions")

        track = track[:, [0, -1]]
        minimum = track.min(axis=0)
        span = track.max(axis=0) - minimum
        size = np.array([w, h])
        available = np.where(size >= 4, size - 3, size - 1)
        varying = span > 0
        scale = (available[varying] / span[varying]).min() if varying.any() else 1.0
        offset = (size - 1 - scale * span) / 2

        def project_to_map(positions):
            return np.floor((positions - minimum) * scale + offset + 0.5).astype(int)

        def paint(pixels, rgb):
            cols, rows = pixels.T
            inside = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
            cols, rows = cols[inside] + x, rows[inside] + y
            visible = self.is_in_bounds(cols, rows)
            if visible.any():
                self.begin_overlay()
                cols, rows = cols[visible], rows[visible]
                self._write_pixels(rows, cols, None, rgb)
                self.overlay_mask[rows, cols] = True

        pixels = project_to_map(track)
        if len(pixels) == 1:
            paint(pixels, color)
        for start, end in pairwise(pixels):
            steps = np.abs(end - start).max()
            line = np.linspace(start, end, steps + 1)
            paint(np.rint(line).astype(int), color)

        blink_on = monotonic() % 1 < 0.5
        dot = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
        for marker in markers:
            if len(marker) not in (3, 4):
                raise ValueError("markers must contain x, z, RGB and an optional blink flag")
            world_x, world_z, rgb = marker[:3]
            if not isfinite(world_x) or not isfinite(world_z):
                raise ValueError("marker coordinates must be finite")
            if len(marker) == 4 and marker[3] and not blink_on:
                continue
            center = project_to_map(np.array([world_x, world_z]))
            if 0 <= center[0] < w and 0 <= center[1] < h:
                paint(center + dot, rgb)

    def apply_fog(self, rgb):
        """Blend scene pixels toward the fog color using camera-space depth."""
        if self.fog is None:
            return rgb.copy()

        result = rgb.copy()
        visible = np.isfinite(self.z_buffer)

        if self.overlay_mask is not None:
            visible &= ~self.overlay_mask

        if not visible.any():
            return result

        depths = self.z_buffer[visible]
        factors = self.fog.factor(depths)[:, np.newaxis]

        fog_color = self.fog.color.astype(float)
        scene_color = result[visible].astype(float)

        result[visible] = np.rint(
            scene_color * (1.0 - factors) + fog_color * factors
        ).clip(0, 255).astype(np.uint8)

        return result
    def text_width(self, text, scale=1):
        """Return the pixel width of text rendered with the 3x5 font."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, (int, np.integer)):
            raise ValueError("scale must be a positive integer")
        if scale <= 0:
            raise ValueError("scale must be a positive integer")

        text = text.upper()
        for char in text:
            if char not in _FONT_3X5:
                raise ValueError(f"Unsupported character: {char!r}")

        if not text:
            return 0

        return (len(text) * 4 - 1) * scale

    def draw_text(
        self,
        x,
        y,
        text,
        color=(255, 255, 255),
        scale=1,
        shadow=None,
        anchor="left",
    ):
        """
        Draw 3x5 bitmap text directly onto the RGB overlay.

        x, y specify the text position. The anchor can be left, center, or right.
        Shadow, when provided, is drawn one scaled pixel down and right.
        """
        width = self.text_width(text, scale)

        if anchor not in ("left", "center", "right"):
            raise ValueError("anchor must be 'left', 'center', or 'right'")

        if anchor == "center":
            x -= width // 2
        elif anchor == "right":
            x -= width

        text = text.upper()

        # Draw the shadow first so the foreground covers it.
        for shadow_pass, draw_color in ((True, shadow), (False, color)):
            if draw_color is None:
                continue

            offset = scale if shadow_pass else 0
            cursor_x = x

            for char in text:
                glyph = _FONT_3X5[char]

                for row, bits in enumerate(glyph):
                    for col, bit in enumerate(bits):
                        if bit == "1":
                            self.draw_rect(
                                cursor_x + col * scale + offset,
                                y + row * scale + offset,
                                scale,
                                scale,
                                draw_color,
                            )

                cursor_x += 4 * scale

    def to_image(self):
        """
        Capture the RGB buffer without creating a window or importing SDL.

        Returns
        -------
        np.ndarray
            Independent ``uint8`` snapshot of shape ``(height, width, 3)``.
            Character-only draws have no RGB value of their own.
        """
        return self.apply_fog(self.color)

    def save_image(self, path):
        """
        Save the RGB buffer (what :meth:`to_image` returns) as a PNG file.

        Needs no extra packages, SDL or display.

        Parameters
        ----------
        path : str or os.PathLike
            File to write.
        """
        save_png(path, self.to_image())

    def _rgb_rows(self, truecolor):
        """Yield luminance glyphs, optionally wrapped in 24-bit foreground escapes."""
        ramp = np.array(list(" .:-=+*#%@"))
        luminance = self.color @ np.array([0.2126, 0.7152, 0.0722])
        indices = np.rint(luminance * (len(ramp) - 1) / 255).astype(int)
        rows = ramp[indices]
        characters = (self.grid != " ") & ~self.color_mask
        rows[characters] = self.grid[characters]
        for y, row in enumerate(rows):
            if not truecolor:
                yield " ".join(row)
                continue
            cells = []
            for x, glyph in enumerate(row):
                if characters[y, x]:
                    cells.append("\033[0m" + glyph)
                else:
                    r, g, b = self.color[y, x]
                    cells.append(f"\033[38;2;{r};{g};{b}m{glyph}")
            yield " ".join(cells) + "\033[0m"

    def show_grid(self, color=False):
        """
        Print the character grid or a luminance-based view of the RGB buffer.

        Parameters
        ----------
        color : bool, optional
            Request 24-bit foreground colors. Unsupported terminals, redirected
            output and a nonempty ``NO_COLOR`` use monochrome glyphs.
        """
        term = os.environ.get("TERM", "").lower()
        interactive = sys.stdout.isatty() and term != "dumb"
        if color:
            truecolor = interactive and not os.environ.get("NO_COLOR") and (
                os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit")
                or term.endswith("-direct")
                or "WT_SESSION" in os.environ
            )
            rows = self._rgb_rows(truecolor)
        else:
            rows = (" ".join(row) for row in self.grid)

        border = "-" * (2 * self.canvas_width + 3)
        lines = [border]
        lines.extend(f"| {row} |" for row in rows)
        lines.append(border)

        if interactive:
            print("\033[H", end="")  # reset cursor
        print("\n".join(lines))

    @property
    def vertical_fov(self):
        """Vertical field of view in degrees, derived from horizontal FOV and aspect ratio."""
        fov = self.camera.effective_fov(self.canvas_width)
        aspect_ratio = self.canvas_width / self.canvas_height
        half_hfov_rad = np.radians(fov) / 2.0
        return 2.0 * float(np.degrees(np.arctan(np.tan(half_hfov_rad) / aspect_ratio)))

    def project_3d(self, point):
        """
        Project a 3D camera-space point onto the 2D screen using perspective projection.

        Notes
        -----
        Divides directly by ``point.z`` (no near clamp): ``z < 0`` divides by signed
        negative depth, and ``z == 0`` yields ``inf``/``nan`` with a NumPy warning.

        Parameters
        ----------
        point : Point3d
            Input 3D point in camera space.

        Returns
        -------
        Point3d
            Projected 2D point with depth.
        """
        fov_deg = self.camera.effective_fov(self.canvas_width)
        focal_px = (self.canvas_width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
        base = point.z

        screen_x = point.x * focal_px / base + self.canvas_width / 2.0
        screen_y = point.y * focal_px / base + self.canvas_height / 2.0

        return Point3d(screen_x, screen_y, point.z)

    def is_in_bounds(self, xi, yi):
        """
        Check if coordinates are within the canvas.

        Parameters
        ----------
        xi : ndarray
        yi : ndarray

        Returns
        -------
        bool
        """
        return (xi >= 0) & (xi < self.canvas_width) & (yi >= 0) & (yi < self.canvas_height)

    def is_visible(self, xi, yi, zi, char="+"):
        """
        Perform z-buffer depth test.

        Parameters
        ----------
        xi : ndarray
            x_i of points.
        yi : ndarray
            y_i of points.
        zi : ndarray
            z_i of points.
        char : str, optional
            Character used for rendering. ``'#'`` bypasses z-buffer.

        Returns
        -------
        bool
            True if the point is visible.
        """
        if self.overlay_mask is not None:
            return np.ones_like(zi, dtype=bool)

        visible = (zi < self.z_buffer[yi, xi]) | (char == "#")
        self.z_buffer[yi[visible], xi[visible]] = zi[visible]

        return visible

    @property
    def near(self) -> float:
        """Positive near-plane distance along camera ``+z``."""
        return self._near

    @near.setter
    def near(self, value: float) -> None:
        self._near = _validate_near(value)

    def world_to_camera(self, p: Point3d) -> Point3d:
        """
        Transform a world-space point into camera space (translation, yaw, pitch).

        Parameters
        ----------
        p : Point3d
            Input point in world space.

        Returns
        -------
        Point3d
            Point in camera space (eye at origin, ``+z`` straight ahead).
        """
        return self.camera.pitch(
            self.camera.yaw(
                Point3d(p.x - self.camera.x, p.y - self.camera.y, p.z - self.camera.z)
            )
        )

    def plot_point(self, p):
        """
        Transform a world-space point into screen space.

        Applies camera translation, yaw, pitch, and ``project_3d`` (signed divide
        for ``z < 0`` and ``inf``/``nan`` for ``z == 0``).

        Parameters
        ----------
        p : Point3d

        Returns
        -------
        Point3d
        """
        p = self.project_3d(self.world_to_camera(p))

        return Point3d(p.x, p.y, p.z)

    def _write_pixels(self, y, x, char, color):
        """Record the visible pixels and which source supplies their display color."""
        if char is not None:
            self.grid[y, x] = char
        if color is not None:
            self.color[y, x] = color
        self.color_mask[y, x] = color is not None

    @project
    def draw_line(self, v1, v2, char=None, color=None):
        """
        Draw a line between two points using the DDA algorithm.

        Parameters
        ----------
        v1 : Point3d
        v2 : Point3d
        char : str, optional
            Character used for rendering.
        color : tuple of int, optional
            RGB color ``(r, g, b)`` written to ``self.color``.
        """
        delta_x = v2.x - v1.x
        delta_y = v2.y - v1.y
        delta_z = v2.z - v1.z
        if char is None and color is None:
            char = "#"

        steps = int(max(abs(delta_x), abs(delta_y)))
        if steps == 0:
            if self.is_in_bounds(int(v1.x), int(v1.y)):
                visible = self.is_visible(np.array([int(v1.x)]), np.array([int(v1.y)]), np.array([v1.z]))
                if visible[0]:
                    self._write_pixels(int(v1.y), int(v1.x), char, color)
            return

        t = np.arange(steps + 1) / steps
        xi = (v1.x + t * delta_x).astype(int)
        yi = (v1.y + t * delta_y).astype(int)
        zi = v1.z + t * delta_z

        in_bounds = self.is_in_bounds(xi, yi)
        xi, yi, zi = xi[in_bounds], yi[in_bounds], zi[in_bounds]
        visible = self.is_visible(xi, yi, zi)
        self._write_pixels(yi[visible], xi[visible], char, color)

    @project
    def draw_triangle(self, v1, v2, v3, char=None, color=None, depth_test=True, cull="none"):
        """
        Rasterize a filled triangle using broadcast edge functions.

        Parameters
        ----------
        v1, v2, v3 : Point3d
            Triangle vertices.
        char : str, optional
            Fill character.
        color : tuple of int, optional
            RGB color.
        depth_test : bool, optional
            Enable or disable z-buffer depth testing.
        cull : {"none", "back"}, optional
            ``"back"`` skips the triangle when it faces away from the camera, meaning its
            corners ``v1 -> v2 -> v3`` appear clockwise on screen (negative
            ``point_position_wrt_line(v1, v2, v3.x, v3.y)``). Default is ``"none"``.

        Raises
        ------
        ValueError
            If ``cull`` is not ``"none"`` or ``"back"``.
        """
        _check_cull(cull)
        min_x = int(max(0, np.floor(min(v1.x, v2.x, v3.x))))
        max_x = int(min(self.canvas_width - 1, np.ceil(max(v1.x, v2.x, v3.x))))
        min_y = int(max(0, np.floor(min(v1.y, v2.y, v3.y))))
        max_y = int(min(self.canvas_height - 1, np.ceil(max(v1.y, v2.y, v3.y))))

        if min_x >= max_x or min_y >= max_y:
            return

        xs = self._raster_x[:, min_x:max_x + 1]
        ys = self._raster_y[min_y:max_y + 1, :]

        area = point_position_wrt_line(v1, v2, v3.x, v3.y)

        if area == 0:
            return

        if cull == "back" and area < 0:
            return

        eps = -1e-9
        threshold = eps * area

        region = np.s_[min_y:max_y + 1, min_x:max_x + 1]

        if not depth_test:
            # The three edge values sum to the triangle area. Use that
            # identity for the final half-space test and avoid one full edge
            # evaluation in painter mode.
            edge = np.empty((max_y - min_y + 1, max_x - min_x + 1))
            edge2 = np.empty_like(edge)
            inside = np.empty(edge.shape, dtype=bool)
            scratch = np.empty_like(inside)
            np.subtract(
                (xs - v2.x) * (v3.y - v2.y),
                (ys - v2.y) * (v3.x - v2.x),
                out=edge,
            )
            if area > 0:
                np.greater_equal(edge, threshold, out=inside)
            else:
                np.less_equal(edge, threshold, out=inside)

            np.subtract(
                (xs - v3.x) * (v1.y - v3.y),
                (ys - v3.y) * (v1.x - v3.x),
                out=edge2,
            )
            if area > 0:
                np.greater_equal(edge2, threshold, out=scratch)
            else:
                np.less_equal(edge2, threshold, out=scratch)
            inside &= scratch
            np.add(edge, edge2, out=edge)
            if area > 0:
                np.less_equal(edge, area - threshold, out=scratch)
            else:
                np.greater_equal(edge, area - threshold, out=scratch)
            inside &= scratch

            if char is None and color is None:
                char = "#"
            if char is not None:
                self.grid[region][inside] = char
            if color is not None:
                self.color[region][inside] = color
            self.color_mask[region][inside] = color is not None
            return

        e1 = (
            (xs - v2.x) * (v3.y - v2.y)
            - (ys - v2.y) * (v3.x - v2.x)
        )
        e2 = (
            (xs - v3.x) * (v1.y - v3.y)
            - (ys - v3.y) * (v1.x - v3.x)
        )
        e3 = area - e1 - e2

        if area > 0:
            inside = (
                (e1 >= threshold)
                & (e2 >= threshold)
                & (e3 >= threshold)
            )
        else:
            inside = (
                (e1 <= threshold)
                & (e2 <= threshold)
                & (e3 <= threshold)
            )

        if char is None and color is None:
            char = "#"

        inv_z1 = 1.0 / v1.z
        inv_z2 = 1.0 / v2.z
        inv_z3 = 1.0 / v3.z

        inv_z1 = (inv_z1 - inv_z3) / area
        inv_z2 = (inv_z2 - inv_z3) / area

        inv_z = e1 * inv_z1
        inv_z += e2 * inv_z2
        inv_z += inv_z3

        z = 1.0 / inv_z

        if self.overlay_mask is not None:
            visible = inside
        else:
            z_view = self.z_buffer[region]
            if char == "#":
                visible = inside
            else:
                visible = z < z_view
                visible &= inside
            np.copyto(z_view, z, where=visible)

        if char is not None:
            self.grid[region][visible] = char

        if color is not None:
            self.color[region][visible] = color
        self.color_mask[region][visible] = color is not None

    def draw_plane(self, v0, v1, v2, v3, char=None, color=None, two_sided=False, gamma=True, cull="none"):
        """
        Draw a quadrilateral plane using two triangles with Lambert shading.

        Parameters
        ----------
        v0, v1, v2, v3 : Point3d
            Vertices of the plane.
        char : str, optional
            Override shading character.
        color : tuple of int, optional
            RGB color ``(r, g, b)`` written to ``self.color``.
        cull : {"none", "back"}, optional
            ``"back"`` skips the plane when it faces away from the camera. The front side is
            the one where ``v0 -> v1 -> v2`` appears counter-clockwise on screen, the same
            convention as :meth:`draw_triangle`. It is independent of ``two_sided``, which
            only affects lighting. Default is ``"none"``.
        """
        _check_cull(cull)
        normal = compute_surface_normal(v0, v1, v2)
        light_dir = self.light.direction
        if two_sided:
            intensity = max(
                0,
                np.dot(normal, light_dir),
                np.dot(-normal, light_dir),
            )
        else:
            intensity = self.light.ambient + (1 - self.light.ambient) * max(0, np.dot(normal, light_dir))
        intensity = np.clip(intensity, 0, 1)

        if char is None and color is None:
            char = get_lambert_char(intensity)

        if color is not None:
            base_color = np.asarray(color, dtype=float) / 255.0
            if gamma:
                base_color = base_color ** 2.2
            shaded = np.clip(base_color * intensity * self.light.color, 0.0, 1.0)
            if gamma:
                shaded **= 1.0 / 2.2
            color = tuple(int(c) for c in np.clip(np.round(shaded * 255.0), 0, 255).astype(np.uint8))

        self.draw_triangle(v0, v1, v2, char=char, color=color, cull=cull)
        self.draw_triangle(v0, v2, v3, char=char, color=color, cull=cull)

    def draw_plane_xy(self, x0, x1, y0, y1, z, char=None, color=None, two_sided=False, gamma=True):
        """Draw a plane parallel to the XY plane."""
        self.draw_plane(
            Point3d(x0, y0, z),
            Point3d(x1, y0, z),
            Point3d(x1, y1, z),
            Point3d(x0, y1, z),
            char,
            color,
            two_sided,
            gamma,
        )

    def draw_plane_xz(self, x0, x1, z0, z1, y, char=None, color=None, two_sided=False, gamma=True):
        """Draw a plane parallel to the XZ plane."""
        self.draw_plane(
            Point3d(x0, y, z0),
            Point3d(x1, y, z0),
            Point3d(x1, y, z1),
            Point3d(x0, y, z1),
            char,
            color,
            two_sided,
            gamma,
        )

    def draw_plane_yz(self, y0, y1, z0, z1, x, char=None, color=None, two_sided=False, gamma=True):
        """Draw a plane parallel to the YZ plane."""
        self.draw_plane(
            Point3d(x, y0, z0),
            Point3d(x, y1, z0),
            Point3d(x, y1, z1),
            Point3d(x, y0, z1),
            char,
            color,
            two_sided,
            gamma,
        )
        
            def draw_minimap(self, points, x, y, w, h, markers=None):
        """
        Draw a top-down minimap using uniform scaling.

        Parameters
        ----------
        points : list
            Track points. Their x and z coordinates define the map.
        x, y : int
            Top-left position of the minimap.
        w, h : int
            Width and height of the minimap.
        markers : list, optional
            List of (Point3d, color) pairs.
        """
        if not points or w <= 2 or h <= 2:
            return

        margin = 1

        min_x = min(point.x for point in points)
        max_x = max(point.x for point in points)
        min_z = min(point.z for point in points)
        max_z = max(point.z for point in points)

        dx = max_x - min_x
        dz = max_z - min_z

        map_w = w - 2 * margin - 1
        map_h = h - 2 * margin - 1

        if map_w < 0 or map_h < 0:
            return

        if dx == 0 and dz == 0:
            scale = 1.0
        elif dx == 0:
            scale = map_h / dz
        elif dz == 0:
            scale = map_w / dx
        else:
            scale = min(map_w / dx, map_h / dz)

        offset_x = (map_w - scale * dx) / 2
        offset_z = (map_h - scale * dz) / 2

        def map_point(point):
            px = x + margin + round(
                (point.x - min_x) * scale + offset_x
            )
            py = y + margin + round(
                (point.z - min_z) * scale + offset_z
            )
            return px, py

        self.begin_overlay()

        track_color = (100, 180, 220)

        for point in points:
            px, py = map_point(point)
            self.draw_rect(px, py, 1, 1, track_color)

        if markers:
            for point, color in markers:
                if min_x <= point.x <= max_x and min_z <= point.z <= max_z:
                    px, py = map_point(point)
                    self.draw_rect(px, py, 1, 1, color)

        
    def _world_to_camera_batch(self, vertices):

        relative = vertices - np.array([
            self.camera.x,
            self.camera.y,
            self.camera.z
        ])

        x, y, z = relative.T

        cy = np.cos(self.camera.yaw_angle)
        sy = np.sin(self.camera.yaw_angle)

        cp = np.cos(self.camera.pitch_angle)
        sp = np.sin(self.camera.pitch_angle)

        # Yaw
        x1 = x * cy - z * sy
        z1 = x * sy + z * cy

        # Pitch
        y2 = y * cp - z1 * sp
        z2 = y * sp + z1 * cp

        return np.column_stack((x1, y2, z2))


    def _project_camera_batch(self, vertices):
        """
        Project an (n, 3) array of camera-space vertices
        into screen space, preserving camera-space depth.

        This is the vectorized equivalent of project_3d().

        Near-plane clipping is handled separately before
        rasterization. The projection denominator is not clamped.
        """

        # Calculate focal length once for the entire batch.
        fov_deg = self.camera.effective_fov(
            self.canvas_width
        )

        focal_px = (
            (self.canvas_width / 2.0)
            / np.tan(np.radians(fov_deg) / 2.0)
        )

        # Extract coordinate arrays.
        x = vertices[:, 0]
        y = vertices[:, 1]
        z = vertices[:, 2]

        # Direct perspective division, matching project_3d().
        screen_x = (
            x * focal_px / z
            + self.canvas_width / 2.0
        )

        screen_y = (
            y * focal_px / z
            + self.canvas_height / 2.0
        )

        # Preserve original camera-space depth.
        return np.column_stack((screen_x, screen_y, z))

    
    def _rasterize_triangle(
        self, v1, v2, v3,
        char=None,
        color=None,
        depth_test=True
    ):
        """
        Rasterize a triangle whose vertices are already projected.

        Reuse the existing triangle rasterizer without invoking
        its @project decorator, avoiding repeated camera-space
        transformations, clipping and perspective projection.

        Parameters
        ----------
        v1, v2, v3 : Point3d
            Projected vertices containing screen-space x and y
            coordinates and camera-space depth z.
        char : str, optional
            Fill character.
        color : tuple of int, optional
            RGB fill color.
        depth_test : bool, optional
            Enable or disable z-buffer depth testing.

        Notes
        -----
        The caller is responsible for near-plane clipping
        and projection before invoking this method.
        """

        return self.draw_triangle.__wrapped__(
            self,
            v1,
            v2,
            v3,
            char=char,
            color=color,
            depth_test=depth_test
        )

    def draw_triangles(self, verts, colors, depth_test=True):
        """
        Rasterize a batch of RGB triangles.

        Parameters
        ----------
        verts : ndarray, shape (N, 3, 3)
            World-space XYZ coordinates for each triangle.
        colors : ndarray, shape (N, 3)
            RGB color for each triangle.
        depth_test : bool, optional
            Enable or disable z-buffer depth testing.
        """
        vertices = np.asarray(verts, dtype=float)
        rgb = np.asarray(colors)

        if vertices.ndim != 3 or vertices.shape[1:] != (3, 3):
            raise ValueError("verts must have shape (N, 3, 3)")

        if rgb.shape != (len(vertices), 3):
            raise ValueError("colors must have shape (N, 3)")

        if not np.issubdtype(rgb.dtype, np.number):
            raise ValueError("colors must contain numeric RGB values")

        if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
            raise ValueError("RGB values must be finite and between 0 and 255")

        rgb = rgb.astype(np.uint8)

        if len(vertices) == 0:
            return

        camera_vertices = self._world_to_camera_batch(
            vertices.reshape(-1, 3)
        ).reshape(-1, 3, 3)

        near = self._near
        finite = np.isfinite(camera_vertices).all(axis=(1, 2))
        in_front = np.all(camera_vertices[:, :, 2] >= near, axis=1)
        behind = np.all(camera_vertices[:, :, 2] <= near, axis=1)

        # Keep projected triangles grouped by their original input index.
        projected_by_index = [[] for _ in range(len(vertices))]

        # Project all triangles entirely in front of the near plane at once.
        front_indices = np.flatnonzero(finite & in_front)

        if len(front_indices):
            front_vertices = camera_vertices[front_indices].reshape(-1, 3)
            projected = self._project_camera_batch(front_vertices)
            projected = projected.reshape(-1, 3, 3)

            for index, triangle in zip(
                front_indices, projected, strict=False
            ):
                projected_by_index[index].append(triangle)

        # Only triangles crossing the near plane need individual clipping.
        crossing_indices = np.flatnonzero(finite & ~in_front & ~behind)

        for index in crossing_indices:
            triangle = camera_vertices[index]
            points = tuple(Point3d(*point) for point in triangle)

            clipped = clip_triangle_near(*points, near=near)

            for clipped_triangle in clipped:
                clipped_vertices = np.asarray(clipped_triangle, dtype=float)
                projected = self._project_camera_batch(clipped_vertices)

                if np.isfinite(projected).all():
                    projected_by_index[index].append(projected)

        # Flatten in original input order to preserve rasterization order.
        projected_triangles = []
        projected_colors = []

        for index, triangles in enumerate(projected_by_index):
            for triangle in triangles:
                projected_triangles.append(triangle)
                projected_colors.append(rgb[index])

        if not projected_triangles:
            return

        triangle_batch = np.asarray(projected_triangles, dtype=float)
        color_batch = np.asarray(projected_colors, dtype=np.uint8)

        if njit is not None:
            _rasterize_batch(
                triangle_batch,
                color_batch,
                self.z_buffer,
                self.color,
                self.color_mask,
                self.overlay_mask is not None,
                depth_test,
            )
        else:
            for triangle, color in zip(
                triangle_batch, color_batch, strict=False
            ):
                points = tuple(Point3d(*point) for point in triangle)

                self._rasterize_triangle(
                    *points,
                    color=tuple(int(channel) for channel in color),
                    depth_test=depth_test,
                )

    def _mesh_is_outside_frustum(self, mesh, model_matrix, offset):
        """Return whether the mesh's bounding sphere is outside the view frustum."""
        if model_matrix is not None:
            world_center = transform_points(
                model_matrix,
                mesh._bounds_center,
            )
            linear_scale = np.linalg.norm(
                model_matrix[:3, :3],
                ord=2,
            )
            sphere_radius = mesh._bounds_radius * linear_scale
        else:
            world_center = mesh._bounds_center + offset
            sphere_radius = mesh._bounds_radius

        camera_center = self._world_to_camera_batch(
            np.asarray(world_center).reshape(1, 3)
        )[0]

        return not self.camera.can_see(
            camera_center,
            sphere_radius,
            canvas_width=self.canvas_width,
            canvas_height=self.canvas_height,
            near=self.near,
        )

    def _draw_mesh_rgb_batch(
        self, mesh, color, cull, intensities, camera_vertices, projected_vertices, finite, valid
    ):
        """
        Shade, clip, cull and rasterize an RGB mesh as one batch of triangles.

        Gives the same pixels as drawing each face with ``_rasterize_triangle``: the same
        gamma-corrected flat shading, the same near-plane clipping for faces that cross the
        near plane, the same back-face test, and the original face order, so depth ties
        resolve the same way. With numba installed the whole batch goes through
        ``_rasterize_batch`` in one call, which spreads it over the CPU cores.
        """
        faces = mesh.faces
        face_count = len(faces)

        # Flat Lambert shading for every face at once, matching draw_plane().
        if color is not None:
            base = np.broadcast_to(np.asarray(color, dtype=float), (face_count, 3))
        elif mesh.colors.ndim == 1:
            base = np.broadcast_to(mesh.colors.astype(float), (face_count, 3))
        else:
            base = mesh.colors.astype(float)
        base = (base / 255.0) ** 2.2
        shaded = np.clip(base * intensities[:, None] * self.light.color, 0.0, 1.0) ** (1.0 / 2.2)
        shaded = np.clip(np.round(shaded * 255.0), 0, 255).astype(np.uint8)

        face_finite = finite[faces].all(axis=1)
        face_valid = valid[faces]
        visible = face_finite & face_valid.all(axis=1)
        crossing = face_finite & face_valid.any(axis=1) & ~visible

        # Faces fully in front of the near plane reuse the batch-projected vertices.
        face_index = [np.flatnonzero(visible)]
        triangles = [projected_vertices[faces[visible]]]

        # Faces crossing the near plane are clipped one by one, as before.
        crossing_faces = np.flatnonzero(crossing)
        if len(crossing_faces):
            near = self.near
            projection_cache = {
                tuple(camera_vertices[j]): projected_vertices[j] for j in np.flatnonzero(valid)
            }
            clipped_index = []
            clipped_triangles = []
            for i in crossing_faces:
                camera_triangle = tuple(Point3d(*camera_vertices[j]) for j in faces[i])
                for triangle in clip_triangle_near(*camera_triangle, near=near):
                    projected = []
                    for point in triangle:
                        key = (point.x, point.y, point.z)
                        if key not in projection_cache:
                            p = self.project_3d(point)
                            projection_cache[key] = np.array((p.x, p.y, p.z))
                        projected.append(projection_cache[key])
                    clipped_index.append(i)
                    clipped_triangles.append(projected)
            if clipped_triangles:
                face_index.append(np.asarray(clipped_index, dtype=np.intp))
                triangles.append(np.asarray(clipped_triangles, dtype=float).reshape(-1, 3, 3))

        face_index = np.concatenate(face_index)
        triangles = np.concatenate(triangles)
        if len(triangles) == 0:
            return

        # Keep the original face order; a stable sort keeps a face's clipped pieces in order too.
        order = np.argsort(face_index, kind="stable")
        face_index = face_index[order]
        triangles = triangles[order]

        keep = np.isfinite(triangles).all(axis=(1, 2))
        if cull == "back":
            v1, v2, v3 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
            # point_position_wrt_line(v1, v2, v3.x, v3.y) < 0 means back-facing.
            side = (v3[:, 0] - v1[:, 0]) * (v2[:, 1] - v1[:, 1]) - (v3[:, 1] - v1[:, 1]) * (v2[:, 0] - v1[:, 0])
            keep &= ~(side < 0)
        triangles = np.ascontiguousarray(triangles[keep])
        colors = np.ascontiguousarray(shaded[face_index[keep]])
        if len(triangles) == 0:
            return

        if njit is not None:
            _rasterize_batch(
                triangles,
                colors,
                self.z_buffer,
                self.color,
                self.color_mask,
                self.overlay_mask is not None,
                True,
            )
        else:
            for triangle, rgb in zip(triangles, colors, strict=True):
                self._rasterize_triangle(
                    Point3d(*triangle[0]),
                    Point3d(*triangle[1]),
                    Point3d(*triangle[2]),
                    color=(int(rgb[0]), int(rgb[1]), int(rgb[2])),
                )

    def draw_mesh(
        self,
        mesh,
        position=None,
        color=None,
        shading="flat",
        cull="none",
        transform=None,
    ):
        """
        Render an indexed mesh using vectorized vertex transformation,
        shared perspective projection and near-plane clipping.

        Original mesh vertices are transformed and projected in batches.
        Shared vertices reuse their projected coordinates across faces.

        Triangles intersecting the near plane are clipped in camera
        space. Newly generated intersection vertices are projected
        and cached for reuse.

        Parameters
        ----------
        mesh : Mesh
            Indexed triangular mesh with vertices, faces,
            cached face normals and optional RGB colors.
        position : tuple of float or Transform, optional
            World-space translation offset ``(x, y, z)``. A :class:`Transform`
            may also be passed here directly. Defaults to ``(0, 0, 0)`` when
            neither ``position`` nor ``transform`` is provided.
        color : tuple of int, optional
            RGB override for the entire mesh. If None, the mesh's
            per-mesh or per-face colors are used. If neither exists,
            ASCII Lambert shading is used.
        shading : str, optional
            Shading mode. Currently supports "flat".
        cull : {"none", "back"}, optional
            ``"back"`` skips triangles that face away from the camera (front is
            counter-clockwise on screen, the ``Mesh`` winding convention). Default is
            ``"none"``.
        transform : Transform, optional
            Model :class:`Transform` applied via ``world_matrix()`` (including
            any parent chain). Cannot be combined with ``position``.

        Returns
        -------
        None

        Notes
        -----
        The original mesh geometry is not modified.

        Near-plane clipping uses the renderer's configurable near
        distance and preserves the original triangle's shading.

        With ``cull="back"`` a closed mesh rasterizes at most about half of its
        triangles. The test is made after projection and near-plane clipping, so
        clipped pieces keep the winding of their original triangle.
        """

        # Validate supported rendering modes.
        if shading != "flat":
            raise NotImplementedError(
                "Only flat shading is currently supported"
            )

        _check_cull(cull)

        if transform is not None and position is not None:
            raise ValueError("Pass either transform or position, not both")

        if isinstance(position, Transform):
            transform = position
            position = None
        elif transform is not None and not isinstance(transform, Transform):
            raise TypeError(
                f"transform must be a Transform or None, got {type(transform).__name__}"
            )

        if len(mesh.faces) == 0:
            return

        # --------------------------------------------------
        # 1. Whole-mesh view-frustum culling
        # --------------------------------------------------

        if transform is not None:
            model_matrix = transform.world_matrix()
            offset = None
        else:
            model_matrix = None
            offset = np.asarray(
                (0.0, 0.0, 0.0) if position is None else position,
                dtype=float,
            )

        if self._mesh_is_outside_frustum(mesh, model_matrix, offset):
            return

        # --------------------------------------------------
        # 2. Model space -> World space
        # --------------------------------------------------

        if transform is not None:
            world_vertices = transform_points(model_matrix, mesh.vertices)
            world_normals = transform_normals(model_matrix, mesh.face_normals)
        else:
            world_vertices = mesh.vertices + offset
            world_normals = mesh.face_normals

        # --------------------------------------------------
        # 3. World space -> Camera space
        # --------------------------------------------------

        camera_vertices = self._world_to_camera_batch(
            world_vertices
        )

        # --------------------------------------------------
        # 4. Classify vertices relative to the near plane
        # --------------------------------------------------

        near = self.near

        # Reject non-finite camera-space coordinates.
        finite = np.isfinite(camera_vertices).all(axis=1)

        # Only vertices on or in front of the near plane
        # may be projected directly.
        valid = finite & (camera_vertices[:, 2] >= near)

        if not np.any(valid):
            return

        # --------------------------------------------------
        # 5. Vectorized perspective projection
        # --------------------------------------------------

        # Preserve the original vertex indexing.
        projected_vertices = np.full_like(
            camera_vertices, np.nan
        )

        # Project each original visible vertex exactly once.
        projected_vertices[valid] = self._project_camera_batch(
            camera_vertices[valid]
        )

        # The coordinate-based cache is initialized only when
        # a triangle actually requires near-plane clipping.
        #
        # Fully visible meshes therefore avoid constructing
        # an additional projection dictionary.
        projection_cache = None

        # --------------------------------------------------
        # 6. Calculate flat Lambert lighting
        # --------------------------------------------------

        # Translation does not change surface normals.
        # Both the cached normals and light direction are
        # expressed in world space.

        light_dir = self.light.direction
        ambient = self.light.ambient

        diffuse = np.maximum(
            0.0,
            world_normals @ light_dir
        )

        intensities = np.clip(
            ambient + (1 - ambient) * diffuse,
            0.0,
            1.0
        )

        # RGB meshes are rasterized as one batch; character-shaded meshes use the loop below.
        if color is not None or mesh.colors is not None:
            self._draw_mesh_rgb_batch(
                mesh, color, cull, intensities, camera_vertices, projected_vertices, finite, valid
            )
            return

        # The per-triangle path works with Point3d objects; the RGB batch above does not need them.
        projected_points = [
            Point3d(*vertex) if is_valid else None
            for vertex, is_valid in zip(
                projected_vertices, valid, strict=False
            )
        ]

        # --------------------------------------------------
        # 7. Iterate over indexed triangular faces
        # --------------------------------------------------

        for i, face in enumerate(mesh.faces):

            # Reject faces containing non-finite coordinates.
            if not np.all(finite[face]):
                continue

            face_valid = valid[face]

            # CASE 1: All vertices are behind the near plane.
            if not np.any(face_valid):
                continue

            # CASE 2: All vertices are visible.
            if np.all(face_valid):

                # Reuse the original batch-projected vertices.
                projected_triangles = [
                    tuple(projected_points[j] for j in face)
                ]

            # CASE 3: Triangle intersects the near plane.
            else:

                # Reconstruct the original camera-space triangle.
                camera_triangle = tuple(
                    Point3d(*camera_vertices[j])
                    for j in face
                )

                # Use the existing upstream clipping implementation.
                clipped_triangles = clip_triangle_near(
                    *camera_triangle,
                    near=near
                )

                if not clipped_triangles:
                    continue

                # Initialize the cache with projections that have
                # already been calculated in the vectorized batch.
                if projection_cache is None:

                    projection_cache = {
                        tuple(camera_vertices[j]): projected_points[j]
                        for j in np.flatnonzero(valid)
                    }

                projected_triangles = []

                # Project the resulting clipped triangles.
                for triangle in clipped_triangles:

                    projected_triangle = []

                    for point in triangle:

                        key = (point.x, point.y, point.z)

                        # Existing vertices reuse their original
                        # batch projections.
                        #
                        # Newly generated near-plane intersections
                        # are projected once and added to the cache.
                        if key not in projection_cache:

                            projection_cache[key] = (
                                self.project_3d(point)
                            )

                        projected_triangle.append(
                            projection_cache[key]
                        )

                    projected_triangles.append(
                        tuple(projected_triangle)
                    )

            # --------------------------------------------------
            # Back-face culling
            # --------------------------------------------------
            #
            # Done before color resolution and shading so culled faces skip
            # that work too. Clipped pieces keep the winding of their face.

            if cull == "back":
                projected_triangles = [
                    triangle
                    for triangle in projected_triangles
                    if all(p is not None and _is_finite_point(p) for p in triangle)
                    and not _is_back_facing(*triangle)
                ]
                if not projected_triangles:
                    continue

            # --------------------------------------------------
            # 8. Resolve base face color
            # --------------------------------------------------

            intensity = intensities[i]

            # Explicit color overrides stored mesh colors.
            if color is not None:
                face_color = color

            elif mesh.colors is None:
                face_color = None

            # Single RGB color for the entire mesh.
            elif mesh.colors.ndim == 1:
                face_color = mesh.colors

            # Individual RGB color for each face.
            else:
                face_color = mesh.colors[i]

            # --------------------------------------------------
            # 9. Apply flat Lambert shading
            # --------------------------------------------------

            char = None
            shaded_color = None

            if face_color is None:

                # ASCII shading path.
                char = get_lambert_char(intensity)

            else:

                # RGB shading path, matching draw_plane().
                base_color = np.asarray(
                    face_color, dtype=float
                ) / 255.0

                # Convert RGB to approximate linear color space.
                base_color = base_color ** 2.2

                # Apply illumination and light color.
                shaded = np.clip(
                    base_color * intensity * self.light.color,
                    0.0,
                    1.0
                )

                # Convert back to display-encoded RGB.
                shaded = shaded ** (1.0 / 2.2)

                shaded_color = tuple(
                    int(c) for c in np.clip(
                        np.round(shaded * 255.0),
                        0,
                        255
                    ).astype(np.uint8)
                )

            # --------------------------------------------------
            # 10. Rasterize the resulting triangles
            # --------------------------------------------------

            # A face may now generate zero, one or two triangles.
            # Every generated triangle inherits the original
            # face's lighting intensity and color.

            for triangle in projected_triangles:

                # Match upstream's rejection of non-finite
                # projected coordinates.
                if not all(
                    p is not None and _is_finite_point(p)
                    for p in triangle
                ):
                    continue

                v1, v2, v3 = triangle

                # Already projected: bypass the @project decorator.
                self._rasterize_triangle(
                    v1,
                    v2,
                    v3,
                    char=char,
                    color=shaded_color
                )

    def _camera_axes(self):
        """
        Return the camera's right and up directions expressed in world space.

        Returns
        -------
        tuple of np.ndarray
            ``(right, up)`` unit vectors. ``up`` points toward screen-top, which is
            negative ``y`` in this library.
        """
        yaw, pitch = self.camera.yaw_angle, self.camera.pitch_angle
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        yaw_matrix = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
        pitch_matrix = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        # world_to_camera applies yaw first and pitch second, so undo pitch first and then yaw.
        to_world = yaw_matrix.T @ pitch_matrix.T
        return to_world @ np.array([1.0, 0.0, 0.0]), to_world @ np.array([0.0, -1.0, 0.0])

    def billboard_corners(self, position, width, height, anchor="bottom", mode="cylindrical"):
        """
        Compute the four world-space corners of a camera-facing quad.

        Parameters
        ----------
        position : Point3d or sequence of 3 floats
            World-space anchor point of the billboard.
        width, height : float
            Size of the billboard in world units. Must be positive and finite.
        anchor : {"bottom", "center"}, optional
            ``"bottom"`` puts ``position`` at the middle of the bottom edge,
            ``"center"`` puts it at the middle of the quad. Default is ``"bottom"``.
        mode : {"cylindrical", "spherical"}, optional
            ``"cylindrical"`` turns around the vertical axis only, so the quad
            stays upright. ``"spherical"`` faces the camera fully. Default is
            ``"cylindrical"``.

        Returns
        -------
        list of Point3d
            Corners in the order bottom-left, bottom-right, top-right, top-left,
            as seen from the camera.

        Raises
        ------
        ValueError
            If ``anchor``, ``mode``, ``position``, ``width`` or ``height`` is invalid.
        """
        if anchor not in ("bottom", "center"):
            raise ValueError(f"anchor must be 'bottom' or 'center', got {anchor!r}")
        if mode not in ("cylindrical", "spherical"):
            raise ValueError(f"mode must be 'cylindrical' or 'spherical', got {mode!r}")
        for name, value in (("width", width), ("height", height)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")

        if isinstance(position, Point3d):
            base = np.array([position.x, position.y, position.z], dtype=float)
        else:
            if len(position) != 3:
                raise ValueError("position must be a Point3d or have 3 coordinates (x, y, z)")
            base = np.array([float(position[0]), float(position[1]), float(position[2])])
        if not np.all(np.isfinite(base)):
            raise ValueError(f"position must be finite, got {position!r}")

        if mode == "cylindrical":
            yaw = self.camera.yaw_angle
            right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
            up = np.array([0.0, -1.0, 0.0])
        else:
            right, up = self._camera_axes()

        half = right * (width / 2.0)
        low = 0.0 if anchor == "bottom" else -height / 2.0
        bottom = base + up * low
        top = bottom + up * height
        corners = (bottom - half, bottom + half, top + half, top - half)
        return [Point3d(float(c[0]), float(c[1]), float(c[2])) for c in corners]

    def draw_billboard(
        self, position, width, height, color=None, anchor="bottom", mode="cylindrical", char=None
    ):
        """
        Draw a flat camera-facing quad, such as a tree, sign or pickup.

        The quad is drawn with two flat-colored triangles (no lighting), so it goes
        through the normal near-plane clipping and depth test. Billboards whose
        on-screen width would be under one pixel are skipped without rasterizing.

        Parameters
        ----------
        position : Point3d or sequence of 3 floats
            World-space anchor point.
        width, height : float
            Size in world units. Must be positive and finite.
        color : tuple of int, optional
            RGB color ``(r, g, b)``.
        anchor : {"bottom", "center"}, optional
            Which point of the quad sits at ``position``. Default is ``"bottom"``.
        mode : {"cylindrical", "spherical"}, optional
            ``"cylindrical"`` rotates around the vertical axis only and stays upright
            (the camera's right vector in the ground plane is ``(cos(yaw), -sin(yaw))``).
            ``"spherical"`` faces the camera fully. Default is ``"cylindrical"``.
        char : str, optional
            Fill character. Defaults to ``"@"`` when neither ``color`` nor ``char``
            is given, because ``"#"`` bypasses the depth test.

        Returns
        -------
        bool
            ``True`` if the billboard was sent to the rasterizer, ``False`` if it was
            culled for being smaller than one pixel.

        Notes
        -----
        A billboard is smaller than one pixel when ``d > F * w``, where ``d`` is the
        depth of its center, ``w`` its width and ``F`` the focal length in pixels.
        Depth is interpolated across the quad from its corners like any other triangle.
        """
        corners = self.billboard_corners(position, width, height, anchor, mode)
        if color is None and char is None:
            char = "@"

        center = Point3d(
            sum(c.x for c in corners) / 4.0, sum(c.y for c in corners) / 4.0, sum(c.z for c in corners) / 4.0
        )
        depth = self.world_to_camera(center).z
        focal_px = (self.canvas_width / 2.0) / np.tan(np.radians(self.camera.effective_fov(self.canvas_width)) / 2.0)
        if depth > focal_px * width:
            return False

        bottom_left, bottom_right, top_right, top_left = corners
        self.draw_triangle(bottom_left, bottom_right, top_right, char=char, color=color)
        self.draw_triangle(bottom_left, top_right, top_left, char=char, color=color)
        return True

    def _shadow_coverage(self, triangles):
        """
        Find the pixels that world-space ``triangles`` cover and that are in front of a surface.

        The triangles go through the normal ``draw_triangle`` path (near-plane clipping and
        perspective-correct depth) but into scratch buffers, so the frame is left untouched.
        A small depth bias stops the shadow from z-fighting with the ground it lies on, and
        pixels where nothing has been drawn yet (infinite depth) are never covered.

        Parameters
        ----------
        triangles : iterable of tuple of Point3d
            Triangles in world space.

        Returns
        -------
        np.ndarray
            Boolean array of shape ``(canvas_height, canvas_width)``.
        """
        depth = self.z_buffer
        scratch_depth = np.where(np.isfinite(depth), depth * (1.0 + 1e-4) + 1e-4, -np.inf)
        scratch_grid = np.full(self.grid.shape, " ", dtype="<U1")
        saved = (self.grid, self.color_mask, self.z_buffer, self.overlay_mask)
        self.grid, self.color_mask, self.z_buffer, self.overlay_mask = (
            scratch_grid,
            np.zeros(self.grid.shape, dtype=bool),
            scratch_depth,
            None,
        )
        try:
            for triangle in triangles:
                self.draw_triangle(*triangle, char="*")  # "#" would skip the depth test
        finally:
            self.grid, self.color_mask, self.z_buffer, self.overlay_mask = saved
        return scratch_grid != " "

    def _darken(self, covered, factor):
        """
        Darken the pixels in ``covered``.

        Pixels with an RGB color have it multiplied by ``factor``. Pixels shown through the
        character palette get the darkest lit character instead.
        """
        rgb = covered & self.color_mask
        if rgb.any():
            self.color[rgb] = np.rint(self.color[rgb] * factor).astype(np.uint8)
        plain = covered & ~self.color_mask
        if plain.any():
            self.grid[plain] = _DARKEST_CHAR

    def draw_shadow(self, position, size, ground_y=0.0, darkness=0.5, shape="disc", soft=True, segments=16):
        """
        Draw a blob shadow on the ground plane below an object.

        Call it right after drawing the ground and before drawing objects. The shadow
        darkens what is already on the ground: RGB pixels are multiplied by
        ``1 - darkness`` and character-palette pixels get the darkest shade. It is depth
        tested against what has been drawn so far, so nearer surfaces hide it, and it
        never writes to the depth buffer, so objects drawn afterwards still cover it.

        Parameters
        ----------
        position : Point3d or sequence of 3 floats
            World-space position of the object. Only ``x`` and ``z`` are used; the shadow
            is placed at ``y = ground_y``.
        size : float
            Width of the shadow in world units (diameter of the disc, side of the square).
            Must be positive and finite.
        ground_y : float, optional
            Height of the ground plane. Default is ``0``.
        darkness : float, optional
            Between ``0`` (no shadow) and ``1`` (black). Default is ``0.5``.
        shape : {"disc", "quad"}, optional
            A round blob or a flat square. Default is ``"disc"``.
        soft : bool, optional
            For discs, draw a lighter outer ring so the edge fades. The center gets the
            full ``darkness``. Ignored for ``"quad"``. Default is ``True``.
        segments : int, optional
            Corners of the disc polygon, at least 3. Default is ``16``.

        Returns
        -------
        int
            Number of pixels that were darkened.

        Raises
        ------
        ValueError
            If an argument is invalid.
        """
        if shape not in ("disc", "quad"):
            raise ValueError(f"shape must be 'disc' or 'quad', got {shape!r}")
        if isinstance(size, (bool, np.bool_)) or not isinstance(size, Real) or not isfinite(size) or size <= 0:
            raise ValueError(f"size must be a positive finite number, got {size!r}")
        if isinstance(ground_y, (bool, np.bool_)) or not isinstance(ground_y, Real) or not isfinite(ground_y):
            raise ValueError(f"ground_y must be a finite number, got {ground_y!r}")
        if (
            isinstance(darkness, (bool, np.bool_))
            or not isinstance(darkness, Real)
            or not isfinite(darkness)
            or not 0.0 <= darkness <= 1.0
        ):
            raise ValueError(f"darkness must be between 0 and 1, got {darkness!r}")
        if isinstance(segments, (bool, np.bool_)) or int(segments) != segments or segments < 3:
            raise ValueError(f"segments must be an integer of at least 3, got {segments!r}")
        if isinstance(position, Point3d):
            cx, cz = position.x, position.z
            finite = isfinite(position.x) and isfinite(position.y) and isfinite(position.z)
        else:
            if len(position) != 3:
                raise ValueError("position must be a Point3d or have 3 coordinates (x, y, z)")
            cx, cz = float(position[0]), float(position[2])
            finite = all(isfinite(float(v)) for v in position)
        if not finite:
            raise ValueError(f"position must be finite, got {position!r}")
        if darkness == 0.0:
            return 0

        half = size / 2.0
        center = Point3d(cx, ground_y, cz)

        def disc(radius):
            angles = np.linspace(0.0, 2.0 * np.pi, int(segments), endpoint=False)
            ring = [Point3d(cx + radius * np.cos(a), ground_y, cz + radius * np.sin(a)) for a in angles]
            return [(center, ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]

        full = 1.0 - darkness
        if shape == "quad":
            corners = [
                Point3d(cx - half, ground_y, cz - half),
                Point3d(cx + half, ground_y, cz - half),
                Point3d(cx + half, ground_y, cz + half),
                Point3d(cx - half, ground_y, cz + half),
            ]
            c0, c1, c2, c3 = corners
            covered = self._shadow_coverage([(c0, c1, c2), (c0, c2, c3)])
            self._darken(covered, full)
            return int(covered.sum())

        if not soft:
            covered = self._shadow_coverage(disc(half))
            self._darken(covered, full)
            return int(covered.sum())

        # Two layers whose factors multiply to ``1 - darkness`` in the middle.
        layer = full**0.5
        outer = self._shadow_coverage(disc(half))
        inner = self._shadow_coverage(disc(half * 0.6))
        self._darken(outer, layer)
        self._darken(inner, layer)
        return int(outer.sum())
