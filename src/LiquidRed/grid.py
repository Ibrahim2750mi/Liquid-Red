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

from .geometry import Point3d, compute_surface_normal, get_lambert_char, point_position_wrt_line
from .light import Light

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False
    def njit(func):
        return func


@njit
def _rasterize_triangle_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    z_buffer: np.ndarray,
    depth_test: bool,
    char_code: int,
) -> tuple:
    """
    Numba-compatible core triangle rasterizer.
    
    Returns (inside_mask, visible_mask, depth_values) for the Python wrapper to apply.
    """
    v1x, v1y, v1z = v1[0], v1[1], v1[2]
    v2x, v2y, v2z = v2[0], v2[1], v2[2]
    v3x, v3y, v3z = v3[0], v3[1], v3[2]

    area = (v1x - v2x) * (v3y - v2y) - (v1y - v2y) * (v3x - v2x)
    if area == 0:
        return np.zeros_like(xs, dtype=np.bool_), np.zeros_like(xs, dtype=np.bool_), np.zeros_like(xs, dtype=np.float64)

    eps = -1e-9
    threshold = eps * area

    e1 = (xs - v2x) * (v3y - v2y) - (ys - v2y) * (v3x - v2x)
    e2 = (xs - v3x) * (v1y - v3y) - (ys - v3y) * (v1x - v3x)
    e3 = (xs - v1x) * (v2y - v1y) - (ys - v1y) * (v2x - v1x)

    if area > 0:
        inside = (e1 >= threshold) & (e2 >= threshold) & (e3 >= threshold)
    else:
        inside = (e1 <= threshold) & (e2 <= threshold) & (e3 <= threshold)

    if not np.any(inside):
        return inside, np.zeros_like(inside, dtype=np.bool_), np.zeros_like(xs, dtype=np.float64)

    if depth_test and char_code != 35:  # not '#'
        inv_area = 1.0 / area
        z = (e1 * v1[2] + e2 * v2[2] + e3 * v3[2]) * (1.0 / area)
        visible = inside  # depth test done in Python
    else:
        z = np.zeros_like(xs, dtype=np.float64)
        visible = inside

    return inside, visible, z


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

    def to_image(self):
        """
        Capture the RGB buffer without creating a window or importing SDL.

        Returns
        -------
        np.ndarray
            Independent ``uint8`` snapshot of shape ``(height, width, 3)``.
            Character-only draws have no RGB value of their own.
        """
        return self.color.copy()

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
    def draw_triangle(self, v1, v2, v3, char=None, color=None, depth_test=True):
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
        """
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

    def draw_triangles(self, verts: np.ndarray, colors: np.ndarray = None, depth_test: bool = True) -> None:
        """
        Batch rasterize multiple triangles in one call.

        This avoids per-triangle Python overhead by processing multiple triangles
        in a single call. Supports optional numba acceleration via
        ``pip install LiquidRed[fast]``.

        Parameters
        ----------
        verts : np.ndarray, shape (N, 3, 3)
            N triangles, each with 3 vertices (x, y, z) in SCREEN space.
        colors : np.ndarray, shape (N, 3), optional
            RGB color per triangle. If None, uses default character '#'.
        depth_test : bool, optional
            Enable z-buffer depth testing. Default True.
        """
        verts = np.asarray(verts, dtype=np.float64)
        if verts.ndim != 3 or verts.shape[1:] != (3, 3):
            raise ValueError("verts must have shape (N, 3, 3)")
        n = verts.shape[0]

        if colors is not None:
            colors = np.asarray(colors, dtype=np.uint8)
            if colors.shape != (n, 3):
                raise ValueError(f"colors must have shape ({n}, 3)")

        for i in range(n):
            v1 = np.array([verts[i, 0, 0], verts[i, 0, 1], verts[i, 0, 2]], dtype=np.float64)
            v2 = np.array([verts[i, 1, 0], verts[i, 1, 1], verts[i, 1, 2]], dtype=np.float64)
            v3 = np.array([verts[i, 2, 0], verts[i, 2, 1], verts[i, 2, 2]], dtype=np.float64)

            min_x = int(max(0, np.floor(min(v1[0], v2[0], v3[0]))))
            max_x = int(min(self.canvas_width - 1, np.ceil(max(v1[0], v2[0], v3[0]))))
            min_y = int(max(0, np.floor(min(v1[1], v2[1], v3[1]))))
            max_y = int(min(self.canvas_height - 1, np.ceil(max(v1[1], v2[1], v3[1]))))

            if min_x >= max_x or min_y >= max_y:
                continue

            xs = self._raster_x[:, min_x:max_x + 1]
            ys = self._raster_y[min_y:max_y + 1, :]
            region_y = slice(min_y, max_y + 1)
            region_x = slice(min_x, max_x + 1)

            inside, visible, z = _rasterize_triangle_numba(xs, ys, v1, v2, v3, self.z_buffer, depth_test, 35)

            if not np.any(inside):
                continue

            region = np.s_[region_y, region_x]
            self.grid[region][inside] = "#"

            if depth_test:
                z_view = self.z_buffer[region_y, region_x]
                depth_visible = (z < z_view) & inside
                np.copyto(self.z_buffer[region_y, region_x], z, where=depth_visible)
                visible = depth_visible  # Only visible pixels pass depth test
            else:
                visible = inside

            if colors is not None:
                color = colors[i]
                self.color[region][visible] = color
                self.color_mask[region][visible] = True
            else:
                self.color_mask[region][visible] = False

    def draw_plane(self, v0, v1, v2, v3, char=None, color=None, two_sided=False, gamma=True):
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
        """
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

        self.draw_triangle(v0, v1, v2, char=char, color=color)
        self.draw_triangle(v0, v2, v3, char=char, color=color)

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


    
    def draw_mesh(
    self,
    mesh,
    position=(0, 0, 0),
    color=None,
    shading="flat",
    cull="none"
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
        position : tuple of float, optional
            World-space translation offset (x, y, z).
        color : tuple of int, optional
            RGB override for the entire mesh. If None, the mesh's
            per-mesh or per-face colors are used. If neither exists,
            ASCII Lambert shading is used.
        shading : str, optional
            Shading mode. Currently supports "flat".
        cull : str, optional
            Culling mode. Currently supports "none".

        Returns
        -------
        None

        Notes
        -----
        The original mesh geometry is not modified.

        Near-plane clipping uses the renderer's configurable near
        distance and preserves the original triangle's shading.

        General model transformations and back-face culling will
        be integrated when their corresponding features land.
        """

        # Validate supported rendering modes.
        if shading != "flat":
            raise NotImplementedError(
                "Only flat shading is currently supported"
            )

        # (#37): Integrate back-face culling.
        if cull != "none":
            raise NotImplementedError(
                "Back-face culling is not yet supported"
            )

        if len(mesh.faces) == 0:
            return

        # --------------------------------------------------
        # 1. Model space -> World space
        # --------------------------------------------------

        # (#15): Replace with the general Transform system.
        world_vertices = mesh.vertices + np.asarray(
            position, dtype=float
        )

        # --------------------------------------------------
        # 2. World space -> Camera space
        # --------------------------------------------------

        camera_vertices = self._world_to_camera_batch(
            world_vertices
        )

        # --------------------------------------------------
        # 3. Classify vertices relative to the near plane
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
        # 3b. Frustum culling (per-face)
        # --------------------------------------------------
        #
        # Compute a bounding sphere for each face and cull
        # faces that are entirely outside the view frustum.
        # This is a conservative test: when in doubt, we draw.
        #
        # For each face, compute the bounding sphere from its
        # three vertices in camera space, then test against
        # the view frustum.

        face_centers = np.empty((len(mesh.faces), 3), dtype=np.float64)
        face_radii = np.empty(len(mesh.faces), dtype=np.float64)

        for i, face in enumerate(mesh.faces):
            if not np.all(finite[face]):
                face_centers[i] = np.array([0.0, 0.0, 0.0])
                face_radii[i] = -1.0  # Mark as invalid
                continue

            v0 = camera_vertices[face[0]]
            v1 = camera_vertices[face[1]]
            v2 = camera_vertices[face[2]]

            # Compute bounding sphere center (centroid)
            center = (v0 + v1 + v2) / 3.0

            # Compute radius as max distance from centroid to vertices
            r0 = np.linalg.norm(v0 - center)
            r1 = np.linalg.norm(v1 - center)
            r2 = np.linalg.norm(v2 - center)
            radius = max(r0, r1, r2)

            face_centers[i] = center
            face_radii[i] = radius

        # Conservative frustum culling using Camera.can_see()
        # Build a mask of potentially visible faces.
        frustum_visible = np.zeros(len(mesh.faces), dtype=bool)

        for i, face in enumerate(mesh.faces):
            if face_radii[i] < 0:
                # Face has non-finite vertices, skip frustum test
                # but let it through to the existing finite check
                frustum_visible[i] = True
                continue

            # Use Camera.can_see() for conservative frustum culling
            if self.camera.can_see(
                Point3d(*face_centers[i]),
                face_radii[i],
                self.canvas_width,
                self.canvas_height,
                near=self.near
            ):
                frustum_visible[i] = True

        # Combine with near-plane visibility
        face_visible = frustum_visible

        # --------------------------------------------------
        # 4. Vectorized perspective projection
        # --------------------------------------------------

        # Preserve the original vertex indexing.
        projected_vertices = np.full_like(
            camera_vertices, np.nan
        )

        # Project each original visible vertex exactly once.
        projected_vertices[valid] = self._project_camera_batch(
            camera_vertices[valid]
        )

        projected_points = [
            Point3d(*vertex) if is_valid else None
            for vertex, is_valid in zip(
                projected_vertices, valid
            )
        ]

        # The coordinate-based cache is initialized only when
        # a triangle actually requires near-plane clipping.
        #
        # Fully visible meshes therefore avoid constructing
        # an additional projection dictionary.
        projection_cache = None

        # --------------------------------------------------
        # 5. Calculate flat Lambert lighting
        # --------------------------------------------------

        # Translation does not change surface normals.
        # Both the cached normals and light direction are
        # expressed in world space.

        light_dir = self.light.direction
        ambient = self.light.ambient

        diffuse = np.maximum(
            0.0,
            mesh.face_normals @ light_dir
        )

        intensities = np.clip(
            ambient + (1 - ambient) * diffuse,
            0.0,
            1.0
        )

        # --------------------------------------------------
        # 6. Iterate over indexed triangular faces
        # --------------------------------------------------

        for i, face in enumerate(mesh.faces):

            # Frustum culling: skip faces outside the view frustum
            if not face_visible[i]:
                continue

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
            # 7. Resolve base face color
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
            # 8. Apply flat Lambert shading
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
            # 9. Rasterize the resulting triangles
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
