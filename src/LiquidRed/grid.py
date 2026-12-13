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
    z_buffer : np.ndarray
        Depth buffer storing nearest z-values per pixel.
    overlay_mask : np.ndarray or None
        Boolean array marking HUD pixels, or ``None`` before the overlay pass.
    """

    def __init__(self, camera, light_direction_vector, canvas_width, canvas_height):
        self.grid = np.full((canvas_height, canvas_width), " ", dtype="<U1")
        self.camera = camera
        self.light = light_direction_vector if isinstance(light_direction_vector, Light) else Light(light_direction_vector)
        self.light_direction_vector = self.light.direction
        self.z_buffer = np.full((canvas_height, canvas_width), np.inf, dtype=float)

        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        self.color = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
        self.overlay_mask = None

    def clear_grid(self, background=(0,0,0)):
        """
        End the overlay pass, clear the grid, reset the z-buffer, and fill ``color``.

        Parameters
        ----------
        background : tuple of int, optional
            RGB fill value ``(r, g, b)`` for ``color``. Defaults to ``(0, 0, 0)``.
        """
        self.grid[:] = " "
        self.z_buffer[:] = np.inf
        self.color[:] = background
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

    def show_grid(self):
        """
        Render the grid to the terminal.
        """
        lines = []
        width = 2 * self.canvas_width + 3
        lines.append("-" * width)

        for row in self.grid:
            lines.append("| " + " ".join(row) + " |")

        lines.append("-" * width)

        print("\033[H", end="")  # reset cursor
        print("\n".join(lines))

    def project_3d(self, point):
        """
        Project a 3D point onto the 2D screen using perspective projection.

        Parameters
        ----------
        point : Point3d
            Input 3D point.

        Returns
        -------
        Point3d
            Projected 2D point with depth.
        """
        base = max((point.z + self.camera.focal_length), 0.01)

        screen_x = point.x * self.camera.focal_length * self.camera.zoom / base + self.canvas_width / 2
        screen_y = point.y * self.camera.focal_length * self.camera.zoom / base + self.canvas_height / 2

        return Point3d(screen_x, screen_y, point.z * self.camera.zoom)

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
                    if char is not None:
                        self.grid[int(v1.y), int(v1.x)] = char
                    if color is not None:
                        self.color[int(v1.y), int(v1.x)] = color
            return

        t = np.arange(steps + 1) / steps
        xi = (v1.x + t * delta_x).astype(int)
        yi = (v1.y + t * delta_y).astype(int)
        zi = v1.z + t * delta_z

        in_bounds = self.is_in_bounds(xi, yi)
        xi, yi, zi = xi[in_bounds], yi[in_bounds], zi[in_bounds]
        visible = self.is_visible(xi, yi, zi)
        if char is not None:
            self.grid[yi[visible], xi[visible]] = char
        if color is not None:
            self.color[yi[visible], xi[visible]] = color

    @project
    def draw_triangle(self, v1, v2, v3, char=None, color=None):
        """
        Rasterize a filled triangle using barycentric coordinates.

        Parameters
        ----------
        v1, v2, v3 : Point3d
            Triangle vertices.
        char : str, optional
            Fill character.
        color : tuple of int, optional
            RGB color ``(r, g, b)`` written to ``self.color``.
        """
        min_x = int(max(0, np.floor(min(v1.x, v2.x, v3.x))))
        max_x = int(min(self.canvas_width - 1, np.ceil(max(v1.x, v2.x, v3.x))))
        min_y = int(max(0, np.floor(min(v1.y, v2.y, v3.y))))
        max_y = int(min(self.canvas_height - 1, np.ceil(max(v1.y, v2.y, v3.y))))

        if min_x >= max_x or min_y >= max_y:
            return

        # build pixel coordinate grids, make vector for numpy speedup
        xs = np.arange(min_x, max_x + 1)
        ys = np.arange(min_y, max_y + 1)
        gx, gy = np.meshgrid(xs, ys)

        # vectorized barycentric, all points at once
        area = point_position_wrt_line(v1, v2, v3.x, v3.y)
        if area == 0:
            return

        w1 = point_position_wrt_line(v2, v3, gx, gy) / area
        w2 = point_position_wrt_line(v3, v1, gx, gy) / area
        w3 = point_position_wrt_line(v1, v2, gx, gy) / area

        # mask of pixels inside triangle, barrycentric condition of point lying inside triangle
        inside = (w1 >= 0) & (w2 >= 0) & (w3 >= 0)

        # depth interpolation across all pixels at once
        z = w1 * v1.z + w2 * v2.z + w3 * v3.z

        abs_gy = gy[inside]
        abs_gx = gx[inside]
        abs_z = z[inside]
        if char is None and color is None:
            char="#"
        visible = self.is_visible(abs_gx, abs_gy, abs_z, char or "+")
        if char is not None:
            self.grid[abs_gy[visible], abs_gx[visible]] = char
        if color is not None:
            self.color[abs_gy[visible], abs_gx[visible]] = color
        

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
