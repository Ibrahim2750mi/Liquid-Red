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
class OBB:
    x: float
    z: float
    half_width: float
    half_height: float
    angle: float = 0.0

    def __post_init__(self) -> None:
        if self.half_width < 0 or self.half_height < 0:
            raise ValueError("OBB half extents must be non-negative")


@dataclass(frozen=True)
class Hit:
    normal: tuple[float, float]
    depth: float


@dataclass(frozen=True)
class SweepHit:
    time: float
    hit: Hit


def _flip_hit(hit: Hit | None) -> Hit | None:
    if hit is None:
        return None
    nx, nz = hit.normal
    return Hit(normal=(-nx, -nz), depth=hit.depth)


def _to_local(x: float, z: float, box: OBB) -> tuple[float, float]:
    """Transform a world-space point into an OBB's local coordinates."""
    dx = x - box.x
    dz = z - box.z
    cos_a = math.cos(box.angle)
    sin_a = math.sin(box.angle)
    return dx * cos_a - dz * sin_a, dx * sin_a + dz * cos_a


def _to_world_direction(x: float, z: float, box: OBB) -> tuple[float, float]:
    """Rotate a local-space direction into world coordinates using engine yaw."""
    cos_a = math.cos(box.angle)
    sin_a = math.sin(box.angle)
    return x * cos_a + z * sin_a, -x * sin_a + z * cos_a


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

        # Normal points from circle toward box, so resolve() pushes the circle out through the nearest side.
        if min_pen == right_pen:
            return Hit(normal=(-1.0, 0.0), depth=circle.radius + right_pen)
        if min_pen == left_pen:
            return Hit(normal=(1.0, 0.0), depth=circle.radius + left_pen)
        if min_pen == top_pen:
            return Hit(normal=(0.0, -1.0), depth=circle.radius + top_pen)
        return Hit(normal=(0.0, 1.0), depth=circle.radius + bottom_pen)

    return None


def _obb_axes(box: OBB) -> tuple[tuple[float, float], tuple[float, float]]:
    cos_a = math.cos(box.angle)
    sin_a = math.sin(box.angle)
    return (cos_a, -sin_a), (sin_a, cos_a)


def _collide_box_box(a: OBB, b: OBB) -> Hit | None:
    axes_a = _obb_axes(a)
    axes_b = _obb_axes(b)
    axes = (*axes_a, *axes_b)

    dx = b.x - a.x
    dz = b.z - a.z
    min_depth = math.inf
    best_normal = (0.0, 0.0)

    for axis_x, axis_z in axes:
        center_distance = dx * axis_x + dz * axis_z

        radius_a = (
            a.half_width
            * abs(axis_x * axes_a[0][0] + axis_z * axes_a[0][1])
            + a.half_height
            * abs(axis_x * axes_a[1][0] + axis_z * axes_a[1][1])
        )
        radius_b = (
            b.half_width
            * abs(axis_x * axes_b[0][0] + axis_z * axes_b[0][1])
            + b.half_height
            * abs(axis_x * axes_b[1][0] + axis_z * axes_b[1][1])
        )

        overlap = radius_a + radius_b - abs(center_distance)
        if overlap <= 0.0:
            return None

        if overlap < min_depth:
            min_depth = overlap
            direction = 1.0 if center_distance >= 0.0 else -1.0
            best_normal = (axis_x * direction, axis_z * direction)

    return Hit(normal=best_normal, depth=min_depth)


def _collide_circle_obb(circle: Circle, box: OBB) -> Hit | None:
    local_x, local_z = _to_local(circle.x, circle.z, box)
    local_circle = Circle(local_x, local_z, circle.radius)
    local_box = AABB(
        -box.half_width, box.half_width,
        -box.half_height, box.half_height,
    )
    hit = _collide_circle_aabb(local_circle, local_box)
    if hit is None:
        return None
    return Hit(normal=_to_world_direction(*hit.normal, box), depth=hit.depth)


def _as_obb(box: AABB | OBB) -> OBB:
    if isinstance(box, OBB):
        return box
    return OBB(
        x=(box.min_x + box.max_x) / 2.0,
        z=(box.min_z + box.max_z) / 2.0,
        half_width=(box.max_x - box.min_x) / 2.0,
        half_height=(box.max_z - box.min_z) / 2.0,
    )


def sweep_circle(
    circle: Circle,
    dx: float,
    dz: float,
    target: Circle | AABB | OBB,
) -> SweepHit | None:
    """Find the earliest collision while moving a circle by (dx, dz)."""
    if dx == 0.0 and dz == 0.0:
        hit = collide(circle, target)
        return SweepHit(0.0, hit) if hit is not None else None

    if isinstance(target, OBB):
        local_x, local_z = _to_local(circle.x, circle.z, target)
        local_dx, local_dz = _to_local(
            circle.x + dx, circle.z + dz, target
        )
        local_circle = Circle(local_x, local_z, circle.radius)
        local_target = AABB(
            -target.half_width,
            target.half_width,
            -target.half_height,
            target.half_height,
        )
        result = sweep_circle(
            local_circle,
            local_dx - local_x,
            local_dz - local_z,
            local_target,
        )
        if result is None:
            return None
        return SweepHit(
            result.time,
            Hit(
                _to_world_direction(*result.hit.normal, target),
                result.hit.depth,
            ),
        )

    if isinstance(target, Circle):
        px = circle.x - target.x
        pz = circle.z - target.z
        radius = circle.radius + target.radius
        a = dx * dx + dz * dz
        b = 2.0 * (px * dx + pz * dz)
        c = px * px + pz * pz - radius * radius
        if c <= 0.0:
            if c < 0.0:
                hit = collide(circle, target)
                return SweepHit(0.0, hit) if hit is not None else None

            # Initially touching: report contact only when moving inward.
            if px * dx + pz * dz < 0.0:
                normal_x = (target.x - circle.x) / radius
                normal_z = (target.z - circle.z) / radius
                return SweepHit(
                    0.0,
                    Hit(normal=(normal_x, normal_z), depth=0.0),
                )
            return None
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            return None
        time = (-b - math.sqrt(discriminant)) / (2.0 * a)
        if not 0.0 <= time <= 1.0:
            return None
        x = circle.x + dx * time
        z = circle.z + dz * time
        normal_x = (target.x - x) / radius
        normal_z = (target.z - z) / radius
        hit = Hit(normal=(normal_x, normal_z), depth=0.0)
        return SweepHit(time, hit)

    if collide(circle, target) is not None:
        return SweepHit(0.0, collide(circle, target))

    candidates: list[tuple[float, tuple[float, float]]] = []

    # Test the four straight sides of the rounded rectangle.
    faces = (
        (target.min_x - circle.radius, circle.x, dx, target.min_z, target.max_z, (1.0, 0.0)),
        (target.max_x + circle.radius, circle.x, dx, target.min_z, target.max_z, (-1.0, 0.0)),
        (target.min_z - circle.radius, circle.z, dz, target.min_x, target.max_x, (0.0, 1.0)),
        (target.max_z + circle.radius, circle.z, dz, target.min_x, target.max_x, (0.0, -1.0)),
    )

    for boundary, position, movement, low, high, normal in faces:
        if movement == 0.0:
            continue
        time = (boundary - position) / movement
        if not 0.0 <= time <= 1.0:
            continue

        other_position = (
            circle.z + dz * time
            if normal[0] != 0.0
            else circle.x + dx * time
        )
        if low <= other_position <= high:
            if dx * normal[0] + dz * normal[1] > 0.0:
                candidates.append((time, normal))

    # Test the four rounded corners.
    corners = (
        (target.min_x, target.min_z, -1, -1),
        (target.min_x, target.max_z, -1, 1),
        (target.max_x, target.min_z, 1, -1),
        (target.max_x, target.max_z, 1, 1),
    )

    a = dx * dx + dz * dz
    if a > 0.0:
        for corner_x, corner_z, sign_x, sign_z in corners:
            px = circle.x - corner_x
            pz = circle.z - corner_z
            b = 2.0 * (px * dx + pz * dz)
            c = px * px + pz * pz - circle.radius**2
            discriminant = b * b - 4.0 * a * c

            if discriminant < 0.0:
                continue

            time = (-b - math.sqrt(discriminant)) / (2.0 * a)
            if not 0.0 <= time <= 1.0:
                continue

            contact_x = circle.x + dx * time
            contact_z = circle.z + dz * time

            if (
                sign_x * (contact_x - corner_x) < 0.0
                or sign_z * (contact_z - corner_z) < 0.0
            ):
                continue

            nx = (corner_x - contact_x) / circle.radius
            nz = (corner_z - contact_z) / circle.radius

            if dx * nx + dz * nz > 0.0:
                candidates.append((time, (nx, nz)))

    if not candidates:
        return None

    time, normal = min(candidates, key=lambda candidate: candidate[0])
    return SweepHit(time, Hit(normal, 0.0))


def collide(a: Circle | AABB | OBB, b: Circle | AABB | OBB) -> Hit | None:
    if isinstance(a, Circle) and isinstance(b, Circle):
        return _collide_circle_circle(a, b)

    if isinstance(a, Circle) and isinstance(b, (AABB, OBB)):
        if isinstance(b, AABB):
            return _collide_circle_aabb(a, b)
        return _collide_circle_obb(a, b)

    if isinstance(a, (AABB, OBB)) and isinstance(b, Circle):
        return _flip_hit(collide(b, a))

    if isinstance(a, AABB) and isinstance(b, AABB):
        return _collide_aabb_aabb(a, b)

    if isinstance(a, (AABB, OBB)) and isinstance(b, (AABB, OBB)):
        return _collide_box_box(_as_obb(a), _as_obb(b))

    raise TypeError(f"Unsupported collision pair: {type(a).__name__} vs {type(b).__name__}")


def _translate(shape: Circle | AABB | OBB, dx: float, dz: float) -> Circle | AABB | OBB:
    if isinstance(shape, Circle):
        return Circle(x=shape.x + dx, z=shape.z + dz, radius=shape.radius)
    if isinstance(shape, OBB):
        return OBB(
            x=shape.x + dx,
            z=shape.z + dz,
            half_width=shape.half_width,
            half_height=shape.half_height,
            angle=shape.angle,
        )
    return AABB(
        min_x=shape.min_x + dx,
        max_x=shape.max_x + dx,
        min_z=shape.min_z + dz,
        max_z=shape.max_z + dz,
    )


def resolve(
    a: Circle | AABB | OBB,
    b: Circle | AABB | OBB,
    hit: Hit,
    mass_a: float = 1.0,
    mass_b: float = 1.0,
) -> tuple[Circle | AABB | OBB, Circle | AABB | OBB]:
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
