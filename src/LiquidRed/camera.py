import warnings

import numpy as np

from .geometry import Point3d
from .transform import compose_rigid, invert_rigid, rotation_matrix


class Camera:
    """
    Camera representing the viewer/player in the 3D scene.

    This class handles position, orientation (yaw and pitch),
    and simple movement physics such as jumping.

    Parameters
    ----------
    position : tuple of float, optional
        Initial ``(x, y, z)`` coordinates of the camera (eye position).
        Default is ``(0, 0, -1)``.
    yaw : float, optional
        Initial yaw rotation around the vertical axis, in radians. Default is 0.0.
    pitch : float, optional
        Initial pitch rotation around the horizontal axis, in radians. Default is 0.0.
    fov : float, optional
        Horizontal field of view in degrees (``0 < fov < 180``). Default is 75.0.
    x, y, z : float, optional
        Deprecated coordinate overrides. Pass ``position=(x, y, z)`` instead.
    focal_length : float, optional
        Deprecated. Use ``fov`` instead.
    zoom : float, optional
        Deprecated. Use ``fov`` instead.
    gravity : float, optional
        Gravity constant used for jump physics. Default is 5.

    Attributes
    ----------
    x : float
        Current x-coordinate.
    y : float
        Current y-coordinate.
    z : float
        Current z-coordinate.
    yaw_angle : float
        Rotation around the vertical axis (left-right), in radians.
    pitch_angle : float
        Rotation around the horizontal axis (up-down), in radians.
    jump : float
        Timestamp when jump started (0 if grounded).
    """

    def __init__(
        self,
        position=(0, 0, -1),
        yaw=0.0,
        pitch=0.0,
        fov=75.0,
        *,
        x=None,
        y=None,
        z=None,
        focal_length=None,
        zoom=None,
        gravity=5,
    ):
        if isinstance(position, (int, float)):
            # Camera(x, y, z) with positional numbers was the 1.x signature.
            raise TypeError(
                "Camera's first argument is now position=(x, y, z); "
                "write Camera(position=(x, y, z)) instead of Camera(x, y, z)"
            )
        if len(position) != 3:
            raise ValueError("position must have 3 coordinates (x, y, z)")

        px, py, pz = float(position[0]), float(position[1]), float(position[2])
        if x is not None or y is not None or z is not None:
            warnings.warn(
                "x, y, z parameters are deprecated; pass position=(x, y, z) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if x is not None:
                px = float(x)
            if y is not None:
                py = float(y)
            if z is not None:
                pz = float(z)

        self.x = px
        self.y = py
        self.z = pz
        self.yaw_angle = float(yaw)
        self.pitch_angle = float(pitch)
        self.jump = 0
        self.gravity = gravity

        if not 0 < fov < 180:
            raise ValueError("fov must be between 0 and 180 deg")
        self._fov = fov


        if focal_length is not None or zoom is not None:
            warnings.warn(
                "focal_length and zoom are deprecated; use fov (in degrees) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._use_legacy_projection = True
            self._focal_length = 5.0 if focal_length is None else float(focal_length)
            self._zoom = 1.0 if zoom is None else float(zoom)
        else:
            self._use_legacy_projection = False
            self._focal_length = None
            self._zoom = None

    @property
    def position(self):
        """Current ``(x, y, z)`` eye position of the camera."""
        return (self.x, self.y, self.z)

    @position.setter
    def position(self, value):
        if len(value) != 3:
            raise ValueError("position must have 3 coordinates (x, y, z)")
        self.x, self.y, self.z = float(value[0]), float(value[1]), float(value[2])

    @property
    def fov(self):
        """Horizontal field of view in degrees."""
        return self._fov

    @fov.setter
    def fov(self, value):
        if 0 < value < 180:
            self._fov = float(value)
            self._use_legacy_projection = False
        else:
            raise ValueError("Fov must be between 0 and 180 deg")

    @property
    def focal_length(self):
        """Deprecated focal length. Use ``fov`` instead."""
        warnings.warn("Camera.focal_length is deprecated; use Camera.fov instead.",DeprecationWarning,stacklevel=2,)
        if self._focal_length is not None:
            return self._focal_length
        return 5.0

    @focal_length.setter
    def focal_length(self, value):
        warnings.warn("Camera.focal_length is deprecated; use Camera.fov instead.", DeprecationWarning, stacklevel=2)
        self._focal_length = float(value)
        if self._zoom is None:
            self._zoom = 1.0
        self._use_legacy_projection = True

    @property
    def zoom(self):
        """Deprecated zoom factor. Use ``fov`` instead."""
        warnings.warn("Camera.zoom is deprecated; use Camera.fov instead.", DeprecationWarning, stacklevel=2)
        if self._zoom is not None:
            return self._zoom
        return 1.0 / np.tan(np.radians(self._fov) / 2.0)

    @zoom.setter
    def zoom(self, value):
        warnings.warn("Camera.zoom is deprecated; use Camera.fov instead.", DeprecationWarning, stacklevel=2)
        self._zoom = float(value)
        if self._focal_length is None:
            self._focal_length = 5.0
        self._use_legacy_projection = True

    def effective_fov(self, canvas_width):
        """
        Return the horizontal FOV in degrees for a given canvas width.

        When the camera uses legacy ``focal_length`` / ``zoom``, converts them
        using ``2 * atan((canvas_width / 2) / (focal_length * zoom))``.
        """
        if canvas_width <= 0:
            raise ValueError(f"canvas_width must be positive, got {canvas_width}")
        if self._use_legacy_projection:
            pixel_focal = self._focal_length * self._zoom
            return 2.0 * float(np.degrees(np.arctan((canvas_width / 2.0) / pixel_focal)))
        return self._fov

    def vertical_fov(self, aspect_ratio):
        """
        Compute the vertical FOV in degrees from the horizontal FOV and aspect ratio.

        Parameters
        ----------
        aspect_ratio : float
            Canvas aspect ratio ``width / height`` (must be positive).
        """
        if aspect_ratio <= 0:
            raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")
        half_hfov_rad = np.radians(self._fov) / 2.0
        return 2.0 * float(np.degrees(np.arctan(np.tan(half_hfov_rad) / aspect_ratio)))

    def can_see(
        self,
        center,
        radius,
        *,
        canvas_width,
        canvas_height,
        near,
    ):
        """
        Check whether a camera-space bounding sphere intersects the view frustum.

        Parameters
        ----------
        center : array-like of float
            Bounding sphere center in camera-space coordinates (x, y, z).
        radius : float
            Bounding sphere radius.
        canvas_width : int
            Renderer canvas width in pixels.
        canvas_height : int
            Renderer canvas height in pixels.
        near : float
            Near-plane distance.

        Returns
        -------
        bool
            False if the sphere is completely outside the frustum,
            otherwise True.
        """
        radius = float(radius)

        if radius < 0:
            raise ValueError("radius must be non-negative")

        if canvas_width <= 0 or canvas_height <= 0:
            raise ValueError("Canvas dimensions must be positive")

        if near <= 0:
            raise ValueError("near must be positive")

        center = np.asarray(center, dtype=float)

        if center.shape != (3,):
            raise ValueError("center must contain exactly three coordinates")

        # Conservatively keep objects with non-finite bounds.
        if not np.all(np.isfinite(center)) or not np.isfinite(radius):
            return True

        x, y, z = center

        # Entire sphere is behind the near plane.
        if z + radius < near:
            return False

        half_hfov = np.radians(
            self.effective_fov(canvas_width)
        ) / 2.0

        aspect_ratio = canvas_width / canvas_height
        half_vfov = np.arctan(
            np.tan(half_hfov) / aspect_ratio
        )

        sin_h = np.sin(half_hfov)
        cos_h = np.cos(half_hfov)
        sin_v = np.sin(half_vfov)
        cos_v = np.cos(half_vfov)

        # Reject spheres completely outside the horizontal or vertical planes.
        if abs(x) * cos_h - z * sin_h > radius:
            return False

        if abs(y) * cos_v - z * sin_v > radius:
            return False

        return True

    def horizon_row(self, canvas_height, focal_px):
        """
        Calculate the screen row of the horizon for the current camera pitch.

        Parameters
        ----------
        canvas_height : int
            Canvas height in pixels.
        focal_px : float
            Vertical focal length in pixels.
        """
        if canvas_height <= 0:
            raise ValueError("canvas_height must be positive")
        if focal_px <= 0:
            raise ValueError("focal_px must be positive")

        return canvas_height / 2.0 - focal_px * np.tan(self.pitch_angle)

    def look_at(self, target):
        """
        Aim the camera so that ``target`` projects to the center of the screen.

        Parameters
        ----------
        target : Point3d or sequence of 3 floats
            World-space target ``(x, y, z)`` to look at.

        Returns
        -------
        Camera
            ``self`` for method chaining.
        """
        if isinstance(target, Point3d):
            tx, ty, tz = target.x, target.y, target.z
        else:
            if len(target) != 3:
                raise ValueError("target must be a Point3d or 3-element sequence")
            tx, ty, tz = float(target[0]), float(target[1]), float(target[2])

        dx = tx - self.x
        dy = ty - self.y
        dz = tz - self.z

        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            return self

        r_xz = float(np.hypot(dx, dz))
        self.yaw_angle = float(np.arctan2(dx, dz))
        self.pitch_angle = float(np.arctan2(dy, r_xz))
        return self

    def view_matrix(self):
        """
        Return the 4x4 world-to-camera view matrix ``[R^T | -R^T t]``.

        Built as the analytical inverse of the camera's rigid object-to-world
        transform ``[R | t]`` using the same rotation primitives as
        :class:`LiquidRed.Transform`.
        """
        r_cam_to_world = rotation_matrix(self.yaw_angle, self.pitch_angle, 0.0)
        cam_to_world = compose_rigid(r_cam_to_world, self.position)
        return invert_rigid(cam_to_world)

    def screen_ray(self, sx, sy, canvas_width, canvas_height):
        """
        Return a world-space :class:`LiquidRed.raycast.Ray` from the camera eye through pixel ``(sx, sy)``.

        Parameters
        ----------
        sx, sy : float
            Screen-space pixel coordinates matching :meth:`LiquidRed.grid.Renderer.project_3d`.
        canvas_width : int
            Canvas width in pixels.
        canvas_height : int
            Canvas height in pixels.

        Returns
        -------
        Ray
            World-space ray with origin at ``self.position`` and unit-length direction.
        """
        from .raycast import Ray

        if canvas_width <= 0 or canvas_height <= 0:
            raise ValueError("Canvas dimensions must be positive")

        fov_deg = self.effective_fov(canvas_width)
        focal_px = (canvas_width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
        cam_dir = np.array(
            [
                (sx - canvas_width / 2.0) / focal_px,
                (sy - canvas_height / 2.0) / focal_px,
                1.0,
            ],
            dtype=np.float64,
        )
        r_world_to_cam = self.view_matrix()[:3, :3]
        world_dir = r_world_to_cam.T @ cam_dir
        world_dir /= np.linalg.norm(world_dir)
        return Ray(
            origin=self.position,
            direction=(float(world_dir[0]), float(world_dir[1]), float(world_dir[2])),
        )

    def yaw(self, p):
        """
        Apply rotation in the XZ plane (yaw rotation).

        Parameters
        ----------
        p : Point3d
            Input point to be rotated.

        Returns
        -------
        Point3d
            Rotated point after applying yaw transformation.
        """
        return Point3d(
            p.x * np.cos(self.yaw_angle) - p.z * np.sin(self.yaw_angle),
            p.y,
            p.x * np.sin(self.yaw_angle) + p.z * np.cos(self.yaw_angle),
        )

    def pitch(self, p):
        """
        Apply rotation in the YZ plane (pitch rotation).

        Parameters
        ----------
        p : Point3d
            Input point to be rotated.

        Returns
        -------
        Point3d
            Rotated point after applying pitch transformation.
        """
        return Point3d(
            p.x,
            p.y * np.cos(self.pitch_angle) - p.z * np.sin(self.pitch_angle),
            p.y * np.sin(self.pitch_angle) + p.z * np.cos(self.pitch_angle),
        )

    def update(self, pressed, now):
        """
        Update the camera state based on user input and physics.

        This method should be called every frame. It handles movement,
        rotation, and jumping behavior.

        Parameters
        ----------
        pressed : set[str]
            Set of currently pressed keys.
        now : float
            Current timestamp (e.g., from ``time.time()``).

        Notes
        -----
        Default controls:

        - **W / S** → Move forward / backward
        - **A / D** → Strafe left / right
        - **, / .** → Yaw left / right
        - **J** → Jump
        - **Arrow keys** → Look left / right / up / down (sent by :class:`LiquidRed.gui.Window`)
        """
        warnings.warn(
            "Camera.update() is deprecated. Use FlyController.update() instead.", DeprecationWarning, stacklevel=2
        )
        if self.jump:
            self.y = -(5 * (now - self.jump) - self.gravity / 2 * (now - self.jump) ** 2)

        if self.y > 0:
            self.jump = 0
            self.y = 0

        speed = 0.1

        if "w" in pressed:
            self.x += speed * np.sin(self.yaw_angle)
            self.z += speed * np.cos(self.yaw_angle)

        if "s" in pressed:
            self.x -= speed * np.sin(self.yaw_angle)
            self.z -= speed * np.cos(self.yaw_angle)

        if "a" in pressed:
            self.x -= speed * np.cos(self.yaw_angle)
            self.z += speed * np.sin(self.yaw_angle)

        if "d" in pressed:
            self.x += speed * np.cos(self.yaw_angle)
            self.z -= speed * np.sin(self.yaw_angle)

        if "," in pressed:
            self.yaw_angle += 0.002

        if "." in pressed:
            self.yaw_angle -= 0.002

        if "left" in pressed:
            self.yaw_angle -= 0.03

        if "right" in pressed:
            self.yaw_angle += 0.03

        if "up" in pressed:
            self.pitch_angle = max(-1.4, self.pitch_angle - 0.03)

        if "down" in pressed:
            self.pitch_angle = min(1.4, self.pitch_angle + 0.03)

        if "j" in pressed and self.jump == 0:
            self.jump = now



class FlyController:
    """
    Controller that converts keyboard input into time-based camera movement.

    Parameters
    ----------
    camera : Camera
        Camera instance to control.
    speed : float
        Movement speed in world units per second. Default is 6.
    turn_rate : float
        Turn and look speed for the arrow keys, in radians per second. Default is 1.8.
    fine_turn_rate : float
        Slow turn speed for ``,`` and ``.``, in radians per second. Default is 0.12.

    Notes
    -----
    Default controls:

    - **W / S** → Move forward / backward
    - **A / D** → Strafe left / right
    - **, / .** → Turn left / right slowly
    - **Arrow keys** → Look left / right / up / down
    - **J** (or **Space**) → Jump

    A jump uses the camera's ``gravity`` and lands back at the height it started from.
    """

    def __init__(self, camera, speed=6.0, turn_rate=1.8, fine_turn_rate=0.12):
        self.camera = camera
        self.speed = speed
        self.turn_rate = turn_rate
        self.fine_turn_rate = fine_turn_rate
        self.t = 0.0
        self._jump_start = None
        self._jump_base = 0.0

    def update(self, keys, dt):
        """Update camera movement using elapsed time since the previous frame."""
        camera = self.camera
        self.t += dt

        # Jumping
        if self._jump_start is not None:
            t = self.t - self._jump_start
            rise = 5 * t - camera.gravity / 2 * t ** 2
            if rise <= 0:
                camera.y = self._jump_base
                self._jump_start = None
            else:
                camera.y = self._jump_base - rise

        if "j" in keys and self._jump_start is None:
            self._jump_start = self.t
            self._jump_base = camera.y

        # Forward and backward movement
        if "w" in keys:
            camera.x += self.speed * dt * np.sin(camera.yaw_angle)
            camera.z += self.speed * dt * np.cos(camera.yaw_angle)

        if "s" in keys:
            camera.x -= self.speed * dt * np.sin(camera.yaw_angle)
            camera.z -= self.speed * dt * np.cos(camera.yaw_angle)

        # Left and right strafing
        if "a" in keys:
            camera.x -= self.speed * dt * np.cos(camera.yaw_angle)
            camera.z += self.speed * dt * np.sin(camera.yaw_angle)

        if "d" in keys:
            camera.x += self.speed * dt * np.cos(camera.yaw_angle)
            camera.z -= self.speed * dt * np.sin(camera.yaw_angle)

        # Turning left and right
        if "," in keys:
            camera.yaw_angle += self.fine_turn_rate * dt

        if "." in keys:
            camera.yaw_angle -= self.fine_turn_rate * dt

        if "left" in keys:
            camera.yaw_angle -= self.turn_rate * dt

        if "right" in keys:
            camera.yaw_angle += self.turn_rate * dt

        # Looking up and down
        if "up" in keys:
            camera.pitch_angle = max(
                -1.4, camera.pitch_angle - self.turn_rate * dt
            )

        if "down" in keys:
            camera.pitch_angle = min(
                1.4, camera.pitch_angle + self.turn_rate * dt
            )


class FollowCamera:
    """
    Camera controller that smoothly follows a target from behind.

    Parameters
    ----------
    camera : Camera
        Camera instance to control.
    distance : float
        Distance behind the target. Default is 6.
    height : float
        Height above the target. Default is 2.5.
    lag : float
        Exponential smoothing rate. Default is 7.
    """

    def __init__(self, camera, distance=6, height=2.5, lag=7):
        self.camera = camera
        self.distance = distance
        self.height = height
        self.lag = lag

        self._position = np.array(camera.position, dtype=float)
        self._heading = camera.yaw_angle

    @staticmethod
    def _wrap_angle(angle):
        """Wrap an angle to the range [-pi, pi)."""
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def update(self, target_position, target_heading, dt):
        """
        Smoothly follow a target using frame-rate-independent smoothing.

        Parameters
        ----------
        target_position : sequence of 3 floats
            Target position (x, y, z).
        target_heading : float
            Target heading in radians.
        dt : float
            Time elapsed since the previous update.
        """
        target_position = np.asarray(target_position, dtype=float)

        if target_position.shape != (3,):
            raise ValueError("target_position must have 3 coordinates")

        if dt < 0:
            raise ValueError("dt must not be negative")

        fraction = 1.0 - np.exp(-self.lag * dt)

        # Calculate the desired camera position behind the target.
        desired_position = target_position + np.array([
            -self.distance * np.sin(target_heading),
            self.height,
            -self.distance * np.cos(target_heading),
        ])

        # Smooth the camera position.
        self._position += (desired_position - self._position) * fraction

        # Smooth heading using the shortest angular path.
        heading_difference = self._wrap_angle(
            target_heading - self._heading
        )
        self._heading += heading_difference * fraction
        self._heading = self._wrap_angle(self._heading)

        self.camera.position = self._position
        self.camera.yaw_angle = self._heading

        # Keep the camera looking towards the target vertically.
        dx = target_position[0] - self.camera.x
        dy = target_position[1] - self.camera.y
        dz = target_position[2] - self.camera.z

        self.camera.pitch_angle = float(
            np.arctan2(dy, np.hypot(dx, dz))
        )

        return self.camera
