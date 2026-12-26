import math

import numpy as np
import pytest

from LiquidRed.camera import Camera
from LiquidRed.collision import AABB, OBB
from LiquidRed.geometry import Point3d
from LiquidRed.grid import Renderer
from LiquidRed.raycast import Box, Ray, Sphere, ray_aabb, ray_box, ray_obb, ray_sphere, raycast


def _point_to_ray_distance(point, ray: Ray) -> float:
    p = np.asarray(point, dtype=np.float64)
    o = np.asarray(ray.origin, dtype=np.float64)
    d = np.asarray(ray.direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    v = p - o
    proj = np.dot(v, d)
    closest = o + proj * d
    return float(np.linalg.norm(p - closest))


class TestRayAndSphereValidation:
    def test_zero_direction_raises(self):
        with pytest.raises(ValueError):
            Ray((0, 0, 0), (0, 0, 0))

    def test_ray_at(self):
        ray = Ray((1, 2, 3), (0, 0, 2))
        assert ray.at(2.5) == (1.0, 2.0, 5.5)

    def test_direction_is_scaled_to_length_one(self):
        ray = Ray((0, 0, 0), (3, 0, 4))
        assert ray.direction == pytest.approx((0.6, 0.0, 0.8))

    def test_distance_is_in_world_units_for_any_direction_length(self):
        sphere = Sphere((0, 0, 10), 1.0)
        for length in (0.01, 1.0, 5.0, 1000.0):
            hit = raycast((0, 0, 0), (0, 0, length), [sphere])
            assert hit.distance == pytest.approx(9.0)
            assert hit.point == pytest.approx((0.0, 0.0, 9.0))

    def test_box_negative_half_extent_raises(self):
        with pytest.raises(ValueError):
            Box((0, 0, 0), (1, -1, 1))

    def test_sphere_negative_radius_raises(self):
        with pytest.raises(ValueError):
            Sphere((0, 0, 0), -1.0)


class TestRayAABB:
    def test_hit_front_face(self):
        ray = Ray((0, 0, 0), (0, 0, 1))
        box = AABB(min_x=-1, max_x=1, min_z=4, max_z=6)
        hit = ray_aabb(ray, box)
        assert hit is not None
        assert hit.shape is box
        assert hit.t_enter == pytest.approx(4.0)
        assert hit.t_exit == pytest.approx(6.0)
        assert hit.distance == pytest.approx(4.0)
        assert hit.point == pytest.approx((0.0, 0.0, 4.0))

    def test_miss(self):
        ray = Ray((5, 0, 0), (0, 0, 1))
        box = AABB(min_x=-1, max_x=1, min_z=4, max_z=6)
        assert ray_aabb(ray, box) is None

    def test_behind_ray_misses(self):
        ray = Ray((0, 0, 10), (0, 0, 1))
        box = AABB(min_x=-1, max_x=1, min_z=4, max_z=6)
        assert ray_aabb(ray, box) is None

    def test_parallel_inside_and_outside_slab(self):
        box = AABB(min_x=-1, max_x=1, min_z=4, max_z=6)
        inside_slab = ray_aabb(Ray((0, 0, 0), (0, 0, 1)), box)
        assert inside_slab is not None
        outside_slab = ray_aabb(Ray((2, 0, 0), (0, 0, 1)), box)
        assert outside_slab is None

    def test_start_inside_reports_negative_t_enter(self):
        ray = Ray((0, 0, 5), (0, 0, 1))
        box = AABB(min_x=-1, max_x=1, min_z=4, max_z=6)
        hit = ray_aabb(ray, box)
        assert hit is not None
        assert hit.t_enter < 0.0
        assert hit.t_enter == pytest.approx(-1.0)
        assert hit.t_exit == pytest.approx(1.0)
        assert hit.distance == pytest.approx(0.0)


class TestRayOBB:
    def test_rotated_box_hit_and_miss(self):
        box = OBB(x=0, z=5, half_width=2.0, half_height=0.5, angle=math.pi / 4)
        hit = ray_obb(Ray((0, 0, 0), (0, 0, 1)), box)
        assert hit is not None
        assert hit.shape is box
        # Closest face/edge distance along +z is 5 - sqrt(2) * 0.5
        assert hit.t_enter == pytest.approx(5.0 - math.sqrt(2.0) * 0.5)

        # Ray far off to the side misses
        assert ray_obb(Ray((5, 0, 0), (0, 0, 1)), box) is None

    def test_start_inside_obb_reports_negative_t_enter(self):
        box = OBB(x=0, z=5, half_width=2.0, half_height=2.0, angle=math.pi / 6)
        hit = ray_obb(Ray((0, 0, 5), (1, 0, 0)), box)
        assert hit is not None
        assert hit.t_enter < 0.0
        assert hit.t_exit > 0.0


class TestRaySphere:
    def test_hit_sphere(self):
        sphere = Sphere((0, 0, 5), 1.0)
        hit = ray_sphere(Ray((0, 0, 0), (0, 0, 1)), sphere)
        assert hit is not None
        assert hit.shape is sphere
        assert hit.t_enter == pytest.approx(4.0)
        assert hit.t_exit == pytest.approx(6.0)
        assert hit.point == pytest.approx((0.0, 0.0, 4.0))

    def test_miss_sphere(self):
        sphere = Sphere((0, 0, 5), 1.0)
        assert ray_sphere(Ray((2, 0, 0), (0, 0, 1)), sphere) is None

    def test_behind_sphere_misses(self):
        sphere = Sphere((0, 0, -5), 1.0)
        assert ray_sphere(Ray((0, 0, 0), (0, 0, 1)), sphere) is None

    def test_start_inside_sphere(self):
        sphere = Sphere((0, 0, 0), 2.0)
        hit = ray_sphere(Ray((0, 0, 0), (0, 0, 1)), sphere)
        assert hit is not None
        assert hit.t_enter < 0.0
        assert hit.t_exit == pytest.approx(2.0)


class TestRaycast:
    def test_returns_nearest_hit(self):
        far_box = AABB(-1, 1, 8, 10)
        near_sphere = Sphere((0, 0, 4), 1.0)
        mid_obb = OBB(0, 6, 1.0, 1.0, angle=0.3)

        hit = raycast((0, 0, 0), (0, 0, 1), [far_box, mid_obb, near_sphere])
        assert hit is not None
        assert hit.shape is near_sphere
        assert hit.distance == pytest.approx(3.0)

    def test_returns_none_when_no_hit(self):
        assert raycast((0, 0, 0), (0, 1, 0), [Sphere((5, 0, 5), 1.0)]) is None

    def test_unsupported_shape_raises(self):
        with pytest.raises(TypeError):
            raycast((0, 0, 0), (0, 0, 1), ["not-a-shape"])


class TestCameraScreenRay:
    def test_center_pixel_matches_forward_direction(self):
        w, h = 128, 64
        for yaw, pitch in [(0.0, 0.0), (0.6, 0.0), (-0.4, 0.35), (1.2, -0.25)]:
            cam = Camera(position=(1, 2, -3), yaw=yaw, pitch=pitch, fov=70)
            ray = cam.screen_ray(w / 2.0, h / 2.0, w, h)
            expected_forward = cam.view_matrix()[:3, :3].T @ np.array([0.0, 0.0, 1.0])
            assert ray.origin == cam.position
            assert ray.direction == pytest.approx(tuple(expected_forward), abs=1e-12)

    @pytest.mark.parametrize(
        "cam_pos,yaw,pitch,fov,world_pt",
        [
            ((0, 0, -5), 0.0, 0.0, 75.0, (1.5, -0.8, 6.0)),
            ((3, 1.5, -4), 0.45, -0.2, 60.0, (8.0, 0.2, 7.5)),
            ((-2, -1, 2), -1.1, 0.3, 90.0, (-8.5, 2.5, 5.0)),
        ],
    )
    def test_round_trip_projection_and_screen_ray(self, cam_pos, yaw, pitch, fov, world_pt):
        w, h = 160, 100
        cam = Camera(position=cam_pos, yaw=yaw, pitch=pitch, fov=fov)
        renderer = Renderer(cam, np.array([0.0, 0.0, -1.0]), w, h)
        p_cam = renderer.world_to_camera(Point3d(*world_pt))
        assert p_cam.z > 0.0
        screen_pt = renderer.project_3d(p_cam)

        ray = cam.screen_ray(screen_pt.x, screen_pt.y, w, h)
        assert _point_to_ray_distance(world_pt, ray) < 1e-6

    def test_pick_box_at_projected_position(self):
        w, h = 128, 64
        cam = Camera(position=(0, 0, -6), yaw=0.1, pitch=-0.05, fov=65)
        renderer = Renderer(cam, np.array([0.0, 0.0, -1.0]), w, h)

        left_box = AABB(min_x=-4.0, max_x=-2.0, min_z=4.0, max_z=6.0)
        right_box = AABB(min_x=2.0, max_x=4.0, min_z=4.0, max_z=6.0)

        target_world = Point3d(3.0, 0.0, 5.0)
        projected = renderer.project_3d(renderer.world_to_camera(target_world))

        ray = cam.screen_ray(projected.x, projected.y, w, h)
        hit = raycast(ray.origin, ray.direction, [left_box, right_box])
        assert hit is not None
        assert hit.shape is right_box


class TestBox:
    def test_aabb_is_a_column_but_box_has_a_height(self):
        # A ray passing 5 units above the box.
        ray = Ray((0, -5, 0), (0, 0, 1))
        assert ray_aabb(ray, AABB(-1, 1, 4, 6)) is not None
        assert ray_box(ray, Box((0, 0, 5), (1, 1, 1))) is None

    def test_hit_front_face(self):
        hit = ray_box(Ray((0, 0, 0), (0, 0, 1)), Box((0, 0, 5), (1, 1, 1)))
        assert hit is not None
        assert hit.distance == pytest.approx(4.0)
        assert hit.t_exit == pytest.approx(6.0)
        assert hit.point == pytest.approx((0.0, 0.0, 4.0))

    def test_hit_from_above(self):
        hit = ray_box(Ray((0, -10, 5), (0, 1, 0)), Box((0, 0, 5), (1, 2, 1)))
        assert hit is not None
        assert hit.distance == pytest.approx(8.0)

    def test_start_inside_reports_negative_t_enter(self):
        hit = ray_box(Ray((0, 0, 5), (1, 0, 0)), Box((0, 0, 5), (1, 1, 1)))
        assert hit is not None
        assert hit.distance == 0.0
        assert hit.t_enter == pytest.approx(-1.0)
        assert hit.t_exit == pytest.approx(1.0)

    def test_rotated_box_follows_engine_yaw(self):
        # A long box turned to heading h points along (sin h, cos h), like the camera's forward.
        h = 0.6
        box = Box((0, 0, 0), (0.5, 0.5, 4.0), angle=h)
        forward = (math.sin(h), 0.0, math.cos(h))
        right = (math.cos(h), 0.0, -math.sin(h))
        start = tuple(-10 * c for c in forward)
        hit = ray_box(Ray(start, forward), box)
        assert hit is not None
        assert hit.distance == pytest.approx(6.0)

        side_start = tuple(3.0 * f + 2.0 * r for f, r in zip(forward, right, strict=True))
        assert ray_box(Ray(side_start, forward), box) is None

    def test_zero_angle_box_with_tall_height_matches_aabb(self):
        rng = np.random.default_rng(5)
        for _ in range(500):
            cx, cz = rng.uniform(-5, 5, 2)
            hx, hz = rng.uniform(0.1, 3, 2)
            origin = tuple(rng.uniform(-10, 10, 3))
            direction = tuple(rng.normal(size=3))
            ray = Ray(origin, direction)
            flat = ray_aabb(ray, AABB(cx - hx, cx + hx, cz - hz, cz + hz))
            tall = ray_box(ray, Box((cx, 0, cz), (hx, 1e9, hz)))
            assert (flat is None) == (tall is None)
            if flat is not None:
                assert tall.distance == pytest.approx(flat.distance)

    def test_raycast_picks_nearest_box(self):
        near = Box((0, 0, 4), (1, 1, 1))
        far = Box((0, 0, 9), (1, 1, 1))
        hit = raycast((0, 0, 0), (0, 0, 1), [far, near])
        assert hit.shape is near
        assert hit.distance == pytest.approx(3.0)
