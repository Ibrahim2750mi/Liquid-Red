from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Circle:
    x: float
    z: float
    radius: float

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError("Circle radius must be non-negative")


@dataclass(frozen=True)
class AABB:
    min_x: float
    max_x: float
    min_z: float
    max_z: float

    def __post_init__(self) -> None:
        if self.min_x > self.max_x or self.min_z > self.max_z:
            raise ValueError("AABB min bounds must not exceed max bounds")


@dataclass(frozen=True)
class Hit:
    normal: tuple[float, float]
    depth: float


def _flip_hit(hit: Hit | None) -> Hit | None:
    if hit is None:
        return None
    nx, nz = hit.normal
    return Hit(normal=(-nx, -nz), depth=hit.depth)


def _collide_circle_circle(a: Circle, b: Circle) -> Hit | None:
    dx = b.x - a.x
    dz = b.z - a.z
    r_sum = a.radius + b.radius
    dist_sq = dx * dx + dz * dz
    if dist_sq >= r_sum * r_sum:
        return None
    if dist_sq == 0.0:
        return Hit(normal=(1.0, 0.0), depth=r_sum)
    dist = math.sqrt(dist_sq)
    return Hit(normal=(dx / dist, dz / dist), depth=r_sum - dist)


def _collide_aabb_aabb(a: AABB, b: AABB) -> Hit | None:
    push_pos_x = a.max_x - b.min_x  # move b toward +x
    push_neg_x = b.max_x - a.min_x  # move b toward -x
    push_pos_z = a.max_z - b.min_z
    push_neg_z = b.max_z - a.min_z
    if min(push_pos_x, push_neg_x, push_pos_z, push_neg_z) <= 0.0:
        return None

    depth_x, nx = (push_pos_x, 1.0) if push_pos_x <= push_neg_x else (push_neg_x, -1.0)
    depth_z, nz = (push_pos_z, 1.0) if push_pos_z <= push_neg_z else (push_neg_z, -1.0)

    if depth_x < depth_z:
        return Hit(normal=(nx, 0.0), depth=depth_x)
    return Hit(normal=(0.0, nz), depth=depth_z)


def _collide_circle_aabb(circle: Circle, box: AABB) -> Hit | None:
    closest_x = min(max(circle.x, box.min_x), box.max_x)
    closest_z = min(max(circle.z, box.min_z), box.max_z)

    dx = circle.x - closest_x
    dz = circle.z - closest_z
    dist_sq = dx * dx + dz * dz

    if dist_sq > 0.0:
        if dist_sq >= circle.radius * circle.radius:
            return None
        dist = math.sqrt(dist_sq)
        # Normal points from circle toward box (opposite of closest->circle)
        return Hit(normal=(-dx / dist, -dz / dist), depth=circle.radius - dist)

    # Circle center is inside or on the boundary of the AABB.
    if box.min_x <= circle.x <= box.max_x and box.min_z <= circle.z <= box.max_z:
        left_pen = circle.x - box.min_x
        right_pen = box.max_x - circle.x
        bottom_pen = circle.z - box.min_z
        top_pen = box.max_z - circle.z
        min_pen = min(left_pen, right_pen, bottom_pen, top_pen)

        if min_pen == right_pen:
            return Hit(normal=(1.0, 0.0), depth=circle.radius + right_pen)
        if min_pen == left_pen:
            return Hit(normal=(-1.0, 0.0), depth=circle.radius + left_pen)
        if min_pen == top_pen:
            return Hit(normal=(0.0, 1.0), depth=circle.radius + top_pen)
        return Hit(normal=(0.0, -1.0), depth=circle.radius + bottom_pen)

    return None


def collide(a: Circle | AABB, b: Circle | AABB) -> Hit | None:
    if isinstance(a, Circle) and isinstance(b, Circle):
        return _collide_circle_circle(a, b)
    if isinstance(a, AABB) and isinstance(b, AABB):
        return _collide_aabb_aabb(a, b)
    if isinstance(a, Circle) and isinstance(b, AABB):
        return _collide_circle_aabb(a, b)
    if isinstance(a, AABB) and isinstance(b, Circle):
        return _flip_hit(_collide_circle_aabb(b, a))
    raise TypeError(f"Unsupported collision pair: {type(a).__name__} vs {type(b).__name__}")


def _translate(shape: Circle | AABB, dx: float, dz: float) -> Circle | AABB:
    if isinstance(shape, Circle):
        return Circle(x=shape.x + dx, z=shape.z + dz, radius=shape.radius)
    return AABB(
        min_x=shape.min_x + dx,
        max_x=shape.max_x + dx,
        min_z=shape.min_z + dz,
        max_z=shape.max_z + dz,
    )


def resolve(
    a: Circle | AABB,
    b: Circle | AABB,
    hit: Hit,
    mass_a: float = 1.0,
    mass_b: float = 1.0,
) -> tuple[Circle | AABB, Circle | AABB]:
    inv_a = 0.0 if mass_a <= 0 or math.isinf(mass_a) else 1.0 / mass_a
    inv_b = 0.0 if mass_b <= 0 or math.isinf(mass_b) else 1.0 / mass_b
    total_inv = inv_a + inv_b
    if total_inv == 0.0:
        return a, b

    share_a = inv_a / total_inv
    share_b = inv_b / total_inv
    nx, nz = hit.normal
    depth = hit.depth

    new_a = _translate(a, -nx * depth * share_a, -nz * depth * share_a)
    new_b = _translate(b, nx * depth * share_b, nz * depth * share_b)
    return new_a, new_b
