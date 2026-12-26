from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from .collision import AABB, OBB, _to_local


@dataclass(frozen=True)
class Ray:
    """A 3D ray defined by an origin point and a non-zero direction vector."""

    origin: tuple[float, float, float]
    direction: tuple[float, float, float]

    def __post_init__(self) -> None:
        ox, oy, oz = (float(v) for v in self.origin)
        dx, dy, dz = (float(v) for v in self.direction)
        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            raise ValueError("Ray direction must be non-zero")
        object.__setattr__(self, "origin", (ox, oy, oz))
        object.__setattr__(self, "direction", (dx, dy, dz))

    def at(self, t: float) -> tuple[float, float, float]:
        """Return the point ``origin + t * direction``."""
        ox, oy, oz = self.origin
        dx, dy, dz = self.direction
        return (ox + t * dx, oy + t * dy, oz + t * dz)


@dataclass(frozen=True)
class Sphere:
    """A 3D sphere defined by a center point and non-negative radius."""

    center: tuple[float, float, float]
    radius: float

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError("Sphere radius must be non-negative")
        cx, cy, cz = (float(v) for v in self.center)
        object.__setattr__(self, "center", (cx, cy, cz))
        object.__setattr__(self, "radius", float(self.radius))


@dataclass(frozen=True)
class RayHit:
    """Result of a ray intersecting a shape."""

    distance: float
    t_enter: float
    t_exit: float
    point: tuple[float, float, float]
    shape: Any


def _slab_hit(
    ray: Ray,
    axes: Iterable[tuple[float, float, float, float]],
    shape: Any,
) -> RayHit | None:
    t_enter = -math.inf
    t_exit = math.inf

    for origin, direction, min_bound, max_bound in axes:
        if direction == 0.0:
            if origin < min_bound or origin > max_bound:
                return None
            continue
        t1 = (min_bound - origin) / direction
        t2 = (max_bound - origin) / direction
        t_enter = max(t_enter, min(t1, t2))
        t_exit = min(t_exit, max(t1, t2))

    if t_enter > t_exit or t_exit < 0.0:
        return None

    distance = max(0.0, t_enter)
    return RayHit(
        distance=distance,
        t_enter=t_enter,
        t_exit=t_exit,
        point=ray.at(distance),
        shape=shape,
    )


def ray_aabb(ray: Ray, box: AABB) -> RayHit | None:
    """Intersect a ray against an XZ-plane :class:`~LiquidRed.collision.AABB` using the slab method."""
    ox, _, oz = ray.origin
    dx, _, dz = ray.direction
    return _slab_hit(
        ray,
        (
            (ox, dx, box.min_x, box.max_x),
            (oz, dz, box.min_z, box.max_z),
        ),
        box,
    )


def ray_obb(ray: Ray, box: OBB) -> RayHit | None:
    """Intersect a ray against an XZ-plane :class:`~LiquidRed.collision.OBB` in its local frame."""
    ox, _, oz = ray.origin
    dx, _, dz = ray.direction
    local_ox, local_oz = _to_local(ox, oz, box)
    local_dx, local_dz = _to_local(box.x + dx, box.z + dz, box)
    return _slab_hit(
        ray,
        (
            (local_ox, local_dx, -box.half_width, box.half_width),
            (local_oz, local_dz, -box.half_height, box.half_height),
        ),
        box,
    )


def ray_sphere(ray: Ray, sphere: Sphere) -> RayHit | None:
    """Intersect a 3D ray against a :class:`Sphere`."""
    ox, oy, oz = ray.origin
    dx, dy, dz = ray.direction
    cx, cy, cz = sphere.center
    ocx = ox - cx
    ocy = oy - cy
    ocz = oz - cz

    a = dx * dx + dy * dy + dz * dz
    b = 2.0 * (ocx * dx + ocy * dy + ocz * dz)
    c = ocx * ocx + ocy * ocy + ocz * ocz - sphere.radius * sphere.radius

    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None

    sqrt_disc = math.sqrt(disc)
    inv_2a = 1.0 / (2.0 * a)
    t_enter = (-b - sqrt_disc) * inv_2a
    t_exit = (-b + sqrt_disc) * inv_2a

    if t_exit < 0.0:
        return None

    distance = t_enter if t_enter >= 0.0 else 0.0
    return RayHit(
        distance=distance,
        t_enter=t_enter,
        t_exit=t_exit,
        point=ray.at(distance),
        shape=sphere,
    )


def raycast(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    shapes: Iterable[AABB | OBB | Sphere],
) -> RayHit | None:
    """Cast a ray against ``shapes`` and return the nearest :class:`RayHit`, or ``None``."""
    ray = Ray(origin=origin, direction=direction)
    nearest: RayHit | None = None

    for shape in shapes:
        if isinstance(shape, AABB):
            hit = ray_aabb(ray, shape)
        elif isinstance(shape, OBB):
            hit = ray_obb(ray, shape)
        elif isinstance(shape, Sphere):
            hit = ray_sphere(ray, shape)
        else:
            raise TypeError(f"Unsupported shape type for raycast: {type(shape).__name__}")

        if hit is not None and (nearest is None or hit.distance < nearest.distance):
            nearest = hit

    return nearest
