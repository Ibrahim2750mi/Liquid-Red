"""Pooled particle emitter drawn with spherical billboards."""

import numpy as np


class ParticleEmitter:
    """
    Fixed-size pool of short-lived particles (fire, smoke, dust, sparks).

    All particle data lives in NumPy arrays allocated once in ``__init__``. A ring
    buffer decides which slot the next particle uses, so the oldest particle is
    recycled when the pool is full and the pool never grows. ``update`` is
    vectorized, uses a fixed time step and allocates no memory. ``emit`` and
    ``draw`` make short-lived temporary arrays (converting arguments, building the
    quads to draw), which are freed straight away, so memory use stays flat
    however long the emitter runs.

    Parameters
    ----------
    max_particles : int
        Size of the pool. Must be at least 1.
    gravity : sequence of 3 floats, optional
        Acceleration in world units per second squared. Up is negative ``y``, so a
        positive ``y`` pulls particles down. Default is ``(0, 5, 0)``.
    dt : float, optional
        Fixed time step in seconds used by ``update()``. Default is ``1 / 60``.
    seed : int or None, optional
        Seed for the random generator. The same seed and the same calls give the
        same particles.
    color_start, color_end : sequence of 3 floats, optional
        RGB color at birth and at the end of life. Particles blend linearly between
        them, which also acts as the fade-out because there is no alpha channel.
    size_start, size_end : float, optional
        Billboard size (width and height) at birth and at the end of life.
    velocity, velocity_spread, life, life_spread, position_spread : optional
        Defaults used by ``emit`` when it is called without those arguments.
        ``velocity_spread`` and ``position_spread`` may be a number or 3 numbers
        and mean "random offset in ``[-spread, +spread]`` per axis".

    Attributes
    ----------
    position, velocity, color : np.ndarray
        Arrays of shape ``(max_particles, 3)``.
    life, life0, size : np.ndarray
        Arrays of shape ``(max_particles,)``. ``life`` is the remaining seconds and
        ``life0`` the lifetime at birth. A particle is alive while ``life > 0``.
    """

    def __init__(
        self,
        max_particles,
        gravity=(0.0, 5.0, 0.0),
        dt=1.0 / 60.0,
        seed=None,
        color_start=(255.0, 255.0, 255.0),
        color_end=(0.0, 0.0, 0.0),
        size_start=0.3,
        size_end=0.05,
        velocity=(0.0, 0.0, 0.0),
        velocity_spread=0.5,
        life=1.0,
        life_spread=0.0,
        position_spread=0.0,
    ):
        if isinstance(max_particles, bool) or int(max_particles) != max_particles or max_particles < 1:
            raise ValueError(f"max_particles must be a positive integer, got {max_particles!r}")
        if not dt > 0 or not np.isfinite(dt):
            raise ValueError(f"dt must be a positive finite number, got {dt!r}")
        n = int(max_particles)
        self.max_particles = n
        self.dt = float(dt)
        self.gravity = np.array(gravity, dtype=float)
        if self.gravity.shape != (3,):
            raise ValueError("gravity must have 3 components (x, y, z)")
        self.color_start = np.array(color_start, dtype=float)
        self.color_end = np.array(color_end, dtype=float)
        if self.color_start.shape != (3,) or self.color_end.shape != (3,):
            raise ValueError("color_start and color_end must have 3 components (r, g, b)")
        self.size_start = float(size_start)
        self.size_end = float(size_end)
        self.velocity_default = np.array(velocity, dtype=float)
        self.velocity_spread_default = velocity_spread
        self.life_default = float(life)
        self.life_spread_default = float(life_spread)
        self.position_spread_default = position_spread
        self._rng = np.random.default_rng(seed)

        # Everything below is allocated once and reused.
        self.position = np.zeros((n, 3))
        self.velocity = np.zeros((n, 3))
        self.color = np.zeros((n, 3))
        self.life = np.zeros(n)
        self.life0 = np.ones(n)
        self.size = np.zeros(n)
        self._color_start = np.zeros((n, 3))
        self._color_end = np.zeros((n, 3))
        self._size_start = np.zeros(n)
        self._size_end = np.zeros(n)
        self._alive = np.zeros(n)  # 1.0 while alive, 0.0 when dead
        self._frac = np.zeros(n)
        self._tmp1 = np.zeros(n)
        self._rand3 = np.zeros((n, 3))
        self._rand1 = np.zeros(n)
        self._head = 0
        # One 1-D view per axis. Per-axis ufuncs on 1-D views never need a temporary,
        # whereas broadcasting an (n, 1) column against (n, 3) allocates one.
        self._axes = tuple(
            (
                self.position[:, k],
                self.velocity[:, k],
                self.color[:, k],
                self._color_start[:, k],
                self._color_end[:, k],
            )
            for k in range(3)
        )

    # ------------------------------------------------------------------ presets
    @classmethod
    def flame(cls, max_particles=300, seed=None, **overrides):
        """Rising orange-to-red flame particles that shrink as they burn out."""
        settings = dict(
            gravity=(0.0, -3.0, 0.0),
            color_start=(255, 220, 80),
            color_end=(190, 25, 10),
            size_start=0.5,
            size_end=0.05,
            velocity=(0.0, -1.5, 0.0),
            velocity_spread=(0.3, 0.3, 0.3),
            life=0.8,
            life_spread=0.3,
            position_spread=0.1,
        )
        settings.update(overrides)
        return cls(max_particles, seed=seed, **settings)

    @classmethod
    def dust(cls, max_particles=300, seed=None, **overrides):
        """Slow grey-brown puffs that drift up and grow while they fade."""
        settings = dict(
            gravity=(0.0, 0.3, 0.0),
            color_start=(160, 140, 110),
            color_end=(70, 62, 55),
            size_start=0.2,
            size_end=0.7,
            velocity=(0.0, -0.3, 0.0),
            velocity_spread=(0.6, 0.1, 0.6),
            life=1.5,
            life_spread=0.5,
            position_spread=0.2,
        )
        settings.update(overrides)
        return cls(max_particles, seed=seed, **settings)

    @classmethod
    def sparks(cls, max_particles=300, seed=None, **overrides):
        """Small fast bright sparks that arc upward and fall back under gravity."""
        settings = dict(
            gravity=(0.0, 9.0, 0.0),
            color_start=(255, 240, 150),
            color_end=(255, 80, 0),
            size_start=0.12,
            size_end=0.02,
            velocity=(0.0, -4.0, 0.0),
            velocity_spread=(2.0, 1.5, 2.0),
            life=0.7,
            life_spread=0.3,
            position_spread=0.0,
        )
        settings.update(overrides)
        return cls(max_particles, seed=seed, **settings)

    # ------------------------------------------------------------------ emitting
    @property
    def alive_count(self):
        """Number of particles that are currently alive."""
        return int(np.count_nonzero(self.life > 0.0))

    def emit(
        self,
        n,
        position,
        velocity_spread=None,
        velocity=None,
        life=None,
        life_spread=None,
        position_spread=None,
    ):
        """
        Spawn ``n`` particles at ``position``, reusing the oldest slots if needed.

        Parameters
        ----------
        n : int
            Number of particles to spawn. At most ``max_particles`` are used.
        position : sequence of 3 floats
            World-space spawn point.
        velocity_spread : float or sequence of 3 floats, optional
            Each velocity axis gets a random offset in ``[-spread, +spread]``.
        velocity : sequence of 3 floats, optional
            Base velocity. Defaults to the emitter's default.
        life, life_spread : float, optional
            Lifetime in seconds, plus or minus a random amount.
        position_spread : float or sequence of 3 floats, optional
            Random offset of the spawn point per axis.

        Returns
        -------
        int
            How many particles were actually spawned.
        """
        n = int(n)
        if n <= 0:
            return 0
        n = min(n, self.max_particles)
        base_position = np.asarray(position, dtype=float)
        if base_position.shape != (3,) or not np.all(np.isfinite(base_position)):
            raise ValueError("position must be 3 finite numbers (x, y, z)")
        base_velocity = self.velocity_default if velocity is None else np.asarray(velocity, dtype=float)
        v_spread = np.asarray(self.velocity_spread_default if velocity_spread is None else velocity_spread, float)
        p_spread = np.asarray(self.position_spread_default if position_spread is None else position_spread, float)
        life_mean = self.life_default if life is None else float(life)
        life_var = self.life_spread_default if life_spread is None else float(life_spread)
        if base_velocity.shape != (3,):
            raise ValueError("velocity must have 3 components (x, y, z)")
        if not life_mean > 0.0:
            raise ValueError(f"life must be positive, got {life_mean!r}")

        start = self._head
        first = min(n, self.max_particles - start)
        for seg_start, seg_n, offset in ((start, first, 0), (0, n - first, first)):
            if seg_n == 0:
                continue
            sl = slice(seg_start, seg_start + seg_n)
            rows = slice(offset, offset + seg_n)
            r3 = self._rand3[rows]
            r1 = self._rand1[rows]

            self._rng.random(out=r3)
            r3 *= 2.0
            r3 -= 1.0
            np.multiply(r3, v_spread, out=self.velocity[sl])
            self.velocity[sl] += base_velocity

            self._rng.random(out=r3)
            r3 *= 2.0
            r3 -= 1.0
            np.multiply(r3, p_spread, out=self.position[sl])
            self.position[sl] += base_position

            self._rng.random(out=r1)
            r1 *= 2.0
            r1 -= 1.0
            r1 *= life_var
            r1 += life_mean
            np.maximum(r1, 1e-3, out=self.life0[sl])
            self.life[sl] = self.life0[sl]

            self._color_start[sl] = self.color_start
            self._color_end[sl] = self.color_end
            self._size_start[sl] = self.size_start
            self._size_end[sl] = self.size_end
            self.color[sl] = self.color_start
            self.size[sl] = self.size_start

        self._head = (start + n) % self.max_particles
        return n

    # ------------------------------------------------------------------ updating
    def update(self, dt=None):
        """
        Advance every living particle by one fixed time step.

        Does ``velocity += gravity * dt``, ``position += velocity * dt`` and
        ``life -= dt``, then blends color and size from their start to end values.
        Dead particles are left untouched. No memory is allocated.

        Parameters
        ----------
        dt : float, optional
            Time step in seconds. Defaults to the emitter's fixed ``dt``.
        """
        dt = self.dt if dt is None else float(dt)
        # The alive mask is 1.0 or 0.0, so multiplying by it leaves dead particles frozen.
        # Only plain 1-D ufuncs with ``out=`` are used, so nothing is allocated.
        np.greater(self.life, 0.0, out=self._alive)
        np.multiply(self._alive, dt, out=self._tmp1)
        np.subtract(self.life, self._tmp1, out=self.life)

        # t = 0 at birth, 1 at the end of life
        np.divide(self.life, self.life0, out=self._frac)
        np.subtract(1.0, self._frac, out=self._frac)
        np.maximum(self._frac, 0.0, out=self._frac)
        np.minimum(self._frac, 1.0, out=self._frac)

        for k, (pos, vel, col, col_start, col_end) in enumerate(self._axes):
            np.multiply(self._alive, float(self.gravity[k]) * dt, out=self._tmp1)
            np.add(vel, self._tmp1, out=vel)  # velocity += gravity * dt
            np.multiply(vel, self._alive, out=self._tmp1)
            np.multiply(self._tmp1, dt, out=self._tmp1)
            np.add(pos, self._tmp1, out=pos)  # position += velocity * dt
            np.subtract(col_end, col_start, out=self._tmp1)
            np.multiply(self._tmp1, self._frac, out=self._tmp1)
            np.add(col_start, self._tmp1, out=col)  # color = lerp(start, end, t)

        np.subtract(self._size_end, self._size_start, out=self._tmp1)
        np.multiply(self._tmp1, self._frac, out=self._tmp1)
        np.add(self._size_start, self._tmp1, out=self.size)

    # ------------------------------------------------------------------ drawing
    def draw(self, renderer):
        """
        Draw every living particle as a spherical billboard.

        Particles are opaque and depth-tested, so no sorting is needed. All living
        particles are drawn in one :meth:`~LiquidRed.grid.Renderer.draw_triangles`
        call, two triangles each, which matches calling
        :meth:`~LiquidRed.grid.Renderer.draw_billboard` with ``anchor="center"`` and
        ``mode="spherical"`` for every particle but is much faster, especially with
        numba installed (``pip install "LiquidRed[fast]"``). Particles smaller than
        one pixel on screen are skipped, as in ``draw_billboard``.

        Parameters
        ----------
        renderer : Renderer
            The renderer to draw into.

        Returns
        -------
        int
            Number of particles sent to the rasterizer (not culled).
        """
        alive = np.flatnonzero(self.life > 0.0)
        if len(alive) == 0:
            return 0
        position = self.position[alive]
        size = self.size[alive]

        # Skip particles under one pixel wide: depth > F * size, with F the focal length in pixels.
        depth = renderer._world_to_camera_batch(position)[:, 2]
        fov = renderer.camera.effective_fov(renderer.canvas_width)
        focal_px = (renderer.canvas_width / 2.0) / np.tan(np.radians(fov) / 2.0)
        keep = depth <= focal_px * size
        if not keep.any():
            return 0
        position = position[keep]
        half = (size[keep] / 2.0)[:, None]

        right, up = renderer._camera_axes()
        side = right * half
        rise = up * half
        bottom_left = position - rise - side
        bottom_right = position - rise + side
        top_right = position + rise + side
        top_left = position + rise - side

        # Two triangles per quad, in the same order and winding as draw_billboard.
        triangles = np.empty((len(position), 2, 3, 3))
        triangles[:, 0] = np.stack((bottom_left, bottom_right, top_right), axis=1)
        triangles[:, 1] = np.stack((bottom_left, top_right, top_left), axis=1)
        colors = np.repeat(np.trunc(self.color[alive][keep]), 2, axis=0)
        renderer.draw_triangles(triangles.reshape(-1, 3, 3), colors)
        return len(position)
