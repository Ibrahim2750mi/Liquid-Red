import os
import sys

import numpy as np

from .geometry import Point3d, compute_surface_normal, get_lambert_char, point_position_wrt_line
from .light import Light


def project(func):
    """
    Decorator to project 3D input points to 2D screen space before rendering.

    This applies ``Renderer.plot_point`` to all positional arguments.

    Parameters
    ----------
    func : callable
        Rendering function that operates on projected points.

    Returns
    -------
    callable
        Wrapped function with automatic projection.
    """
    def wrapper(self, *args, **kwargs):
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

    def __init__(self, camera, light_direction_vector, canvas_width, canvas_height):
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
        Project a 3D point onto the 2D screen using perspective projection.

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
        base = max(point.z, 0.01)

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

    def plot_point(self, p):
        """
        Transform a world-space point into screen-space.

        Applies:
        - camera translation
        - yaw rotation
        - pitch rotation
        - perspective projection

        Parameters
        ----------
        p : Point3d

        Returns
        -------
        Point3d
        """
        p = self.project_3d(
            self.camera.pitch(
                self.camera.yaw(
                    Point3d(p.x - self.camera.x, p.y - self.camera.y, p.z - self.camera.z)
                )
            )
        )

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
        e3 = (
            (xs - v1.x) * (v2.y - v1.y)
            - (ys - v1.y) * (v2.x - v1.x)
        )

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

        inv_area = 1.0 / area
        z = e1 * v1.z
        z += e2 * v2.z
        z += e3 * v3.z
        z *= inv_area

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
