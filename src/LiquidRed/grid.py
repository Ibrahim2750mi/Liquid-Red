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
        self._raster_x = np.arange(canvas_width)[None, :]
        self._raster_y = np.arange(canvas_height)[:, None]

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
        """

        # Calculate focal length once
        fov_deg = self.camera.effective_fov(
            self.canvas_width
        )

        focal_px = (
            (self.canvas_width / 2.0)
            / np.tan(np.radians(fov_deg) / 2.0)
        )

        # Extract coordinate arrays
        x = vertices[:, 0]
        y = vertices[:, 1]
        z = vertices[:, 2]

        # Vectorized equivalent of max(point.z, 0.01)
        base = np.maximum(z, 0.01)

        # Perspective projection
        screen_x = (
            x * focal_px / base
            + self.canvas_width / 2.0
        )

        screen_y = (
            y * focal_px / base
            + self.canvas_height / 2.0
        )

        # Preserve original camera-space depth
        return np.column_stack((screen_x, screen_y, z))

    
    def _rasterize_triangle(
        self, v1, v2, v3, char=None, color=None, depth_test=True
    ):
        """
        Rasterize a triangle whose vertices are already projected.

        Unlike draw_triangle(), this method does not perform camera
        transformations or perspective projection. It is intended for
        rendering indexed meshes whose shared vertices have already
        been transformed and projected in a batch.

        Parameters
        ----------
        v1, v2, v3 : Point3d
            Projected triangle vertices. The x and y coordinates
            represent screen-space positions, while z represents
            camera-space depth.
        char : str, optional
            Fill character written to the character grid.
        color : tuple of int, optional
            RGB color (r, g, b) written to the color buffer.
            Each component must be in the range [0, 255].
        depth_test : bool, optional
            Enable or disable z-buffer depth testing.

        Returns
        -------
        None

        Notes
        -----
        This method intentionally mirrors the rasterization behaviour
        of draw_triangle() without its @project decorator.

        Passing world-space vertices directly to this method will
        produce incorrect results.
        """

        # Calculate the triangle's screen-space bounding box,
        # restricting it to the boundaries of the canvas.
        min_x = int(max(0, np.floor(min(v1.x, v2.x, v3.x))))
        max_x = int(min(
            self.canvas_width - 1,
            np.ceil(max(v1.x, v2.x, v3.x))
        ))

        min_y = int(max(0, np.floor(min(v1.y, v2.y, v3.y))))
        max_y = int(min(
            self.canvas_height - 1,
            np.ceil(max(v1.y, v2.y, v3.y))
        ))

        # Reject empty or collapsed bounding regions.
        if min_x >= max_x or min_y >= max_y:
            return

        # Extract pixel coordinates for the bounding region.
        # NumPy broadcasting evaluates the edge functions
        # simultaneously for all candidate pixels.
        xs = self._raster_x[:, min_x:max_x + 1]
        ys = self._raster_y[min_y:max_y + 1, :]

        # Calculate twice the signed area of the triangle.
        area = point_position_wrt_line(v1, v2, v3.x, v3.y)

        # Reject degenerate triangles.
        if area == 0:
            return

        # Floating-point tolerance for pixels on triangle edges.
        eps = -1e-9
        threshold = eps * area

        # Create a reusable slice of the rendering buffers.
        region = np.s_[min_y:max_y + 1, min_x:max_x + 1]

        # --------------------------------------------------
        # Painter mode: rasterization without depth testing.
        # --------------------------------------------------

        if not depth_test:

            edge = np.empty(
                (max_y - min_y + 1, max_x - min_x + 1)
            )
            edge2 = np.empty_like(edge)

            inside = np.empty(edge.shape, dtype=bool)
            scratch = np.empty_like(inside)

            # Evaluate the edge opposite v1.
            np.subtract(
                (xs - v2.x) * (v3.y - v2.y),
                (ys - v2.y) * (v3.x - v2.x),
                out=edge,
            )

            if area > 0:
                np.greater_equal(edge, threshold, out=inside)
            else:
                np.less_equal(edge, threshold, out=inside)

            # Evaluate the edge opposite v2.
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

            # Use e1 + e2 + e3 = area to test the third edge
            # without evaluating another full edge function.
            np.add(edge, edge2, out=edge)

            if area > 0:
                np.less_equal(
                    edge, area - threshold, out=scratch
                )
            else:
                np.greater_equal(
                    edge, area - threshold, out=scratch
                )

            inside &= scratch

            # Preserve the default fill behaviour.
            if char is None and color is None:
                char = "#"

            # Write directly to the rendering buffers.
            if char is not None:
                self.grid[region][inside] = char

            if color is not None:
                self.color[region][inside] = color

            return

        # --------------------------------------------------
        # Standard rasterization with depth testing.
        # --------------------------------------------------

        # Evaluate the three directed edge functions.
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

        # Determine which pixels lie inside the triangle,
        # accounting for both vertex winding orders.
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

        # Interpolate camera-space depth using
        # screen-space barycentric coordinates.
        inv_area = 1.0 / area

        z = e1 * v1.z
        z += e2 * v2.z
        z += e3 * v3.z
        z *= inv_area

        # Determine visible pixels and update the depth buffer.
        # Preserve the existing draw_triangle() behaviour.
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

        # Update the character grid.
        if char is not None:
            self.grid[region][visible] = char

        # Update the RGB color buffer.
        if color is not None:
            self.color[region][visible] = color


    
    def draw_mesh(
        self,
        mesh,
        position=(0, 0, 0),
        color=None,
        shading="flat",
        cull="none"
    ):
        """
        Render an indexed mesh using shared, vectorized vertex
        transformation and perspective projection.

        Each valid mesh vertex is transformed and projected only
        once per draw call. The resulting screen-space vertices
        are reused by all triangles that reference them.

        Parameters
        ----------
        mesh : Mesh
            Indexed triangular mesh containing vertices, faces,
            cached face normals and optional RGB colors.
        position : tuple of float, optional
            World-space translation offset (x, y, z).
        color : tuple of int, optional
            RGB color override for the entire mesh. When None,
            the mesh's stored per-mesh or per-face colors are used.
            If no color is available, ASCII shading is used.
        shading : str, optional
            Shading mode. Currently supports "flat".
        cull : str, optional
            Face culling mode. Currently supports "none".

        Returns
        -------
        None

        Notes
        -----
        The mesh geometry is not modified during rendering.

        Until near-plane clipping is implemented, triangles with
        any vertex behind the near plane are discarded.

        Back-face culling and general model transformations will
        be integrated when their corresponding features land.
        """

        # Validate currently supported rendering modes.
        if shading != "flat":
            raise NotImplementedError(
                "Only flat shading is currently supported"
            )

        # (#37): Integrate back-face culling.
        if cull != "none":
            raise NotImplementedError(
                "Back-face culling is not yet supported"
            )

        # Nothing to render for an empty mesh.
        if len(mesh.faces) == 0:
            return

        # --------------------------------------------------
        # 1. Model space -> World space
        # --------------------------------------------------

        # Apply the position offset to every vertex using
        # NumPy broadcasting, without modifying mesh.vertices.
        # (#15): Replace with the general Transform system.

        world_vertices = mesh.vertices + np.asarray(
            position, dtype=float
        )

        # --------------------------------------------------
        # 2. World space -> Camera space
        # --------------------------------------------------

        # Apply camera translation, yaw and pitch to all
        # vertices simultaneously.

        camera_vertices = self._world_to_camera_batch(
            world_vertices
        )

        # --------------------------------------------------
        # 3. Near-plane handling
        # --------------------------------------------------

        # Temporary near-plane distance, matching the minimum
        # projection denominator used by project_3d().
        # (#18): Replace rejection with near-plane clipping.

        near = 0.01

        valid = camera_vertices[:, 2] >= near

        # --------------------------------------------------
        # 4. Vectorized perspective projection
        # --------------------------------------------------

        # Preserve the original vertex indexing while leaving
        # invalid vertices unprojected.

        projected_vertices = np.full_like(
            camera_vertices, np.nan
        )

        projected_vertices[valid] = self._project_camera_batch(
            camera_vertices[valid]
        )

        # Construct each projected Point3d only once so that
        # it can be reused by multiple indexed triangles.

        projected_points = [
            Point3d(*vertex) if is_valid else None
            for vertex, is_valid in zip(
                projected_vertices, valid
            )
        ]

        # --------------------------------------------------
        # 5. Calculate flat Lambert lighting intensities
        # --------------------------------------------------

        # Translation does not change surface normals.
        # Use the cached geometric normals of the mesh.
        # Both normals and light direction are in world space.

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

            # Temporarily discard triangles with any vertex
            # behind the near plane.
            if not np.all(valid[face]):
                continue

            # Retrieve the three already projected vertices.
            # No additional projection is performed here.
            v1, v2, v3 = (
                projected_points[j] for j in face
            )

            intensity = intensities[i]

            # ----------------------------------------------
            # 7. Resolve base face color
            # ----------------------------------------------

            # Explicit color takes precedence over mesh colors.
            if color is not None:
                face_color = color

            elif mesh.colors is None:
                face_color = None

            # A single RGB color for the entire mesh.
            elif mesh.colors.ndim == 1:
                face_color = mesh.colors

            # Individual RGB color for each triangular face.
            else:
                face_color = mesh.colors[i]

            # ----------------------------------------------
            # 8. Apply shading
            # ----------------------------------------------

            char = None
            shaded_color = None

            if face_color is None:

                # ASCII shading path.
                char = get_lambert_char(intensity)

            else:

                # RGB shading path.
                # Match the existing gamma-corrected shading
                # behaviour of draw_plane().

                base_color = np.asarray(
                    face_color, dtype=float
                ) / 255.0

                # Convert encoded RGB to approximate linear RGB.
                base_color = base_color ** 2.2

                # Apply Lambert illumination and light color.
                shaded = np.clip(
                    base_color * intensity * self.light.color,
                    0.0,
                    1.0
                )

                # Convert back to display-encoded RGB.
                shaded = shaded ** (1.0 / 2.2)

                # Convert normalized RGB to integer components.
                shaded_color = tuple(
                    int(c) for c in np.clip(
                        np.round(shaded * 255.0),
                        0,
                        255
                    ).astype(np.uint8)
                )

            # ----------------------------------------------
            # 9. Rasterize the projected triangle
            # ----------------------------------------------

            # Bypass draw_triangle() and its @project decorator
            # to avoid projecting shared vertices again.

            self._rasterize_triangle(
                v1,
                v2,
                v3,
                char=char,
                color=shaded_color
            )

