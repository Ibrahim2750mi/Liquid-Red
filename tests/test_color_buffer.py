import random
import unittest

import numpy as np

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d
from LiquidRed.grid import Renderer


def make_renderer(width=64, height=48):
    camera = Camera(position=(0, 0, 0))
    light = np.array([0.0, 0.0, -1.0])
    return Renderer(camera, light, width, height)

def old_triangle_coverage(width, height, v1, v2, v3):
    """Reproduce the original meshgrid-based triangle coverage."""

    min_x = int(max(0, np.floor(min(v1.x, v2.x, v3.x))))
    max_x = int(min(width - 1, np.ceil(max(v1.x, v2.x, v3.x))))
    min_y = int(max(0, np.floor(min(v1.y, v2.y, v3.y))))
    max_y = int(min(height - 1, np.ceil(max(v1.y, v2.y, v3.y))))

    coverage = np.zeros((height, width), dtype=bool)

    if min_x >= max_x or min_y >= max_y:
        return coverage

    xs = np.arange(min_x, max_x + 1)
    ys = np.arange(min_y, max_y + 1)
    gx, gy = np.meshgrid(xs, ys)

    def edge(a, b, x, y):
        return ((x - a.x) * (b.y - a.y)
                - (y - a.y) * (b.x - a.x))

    area = edge(v1, v2, v3.x, v3.y)
    if area == 0:
        return coverage

    w1 = edge(v2, v3, gx, gy) / area
    w2 = edge(v3, v1, gx, gy) / area
    w3 = edge(v1, v2, gx, gy) / area

    eps = -1e-9
    inside = (w1 >= eps) & (w2 >= eps) & (w3 >= eps)

    coverage[gy[inside], gx[inside]] = True
    return coverage

class TestColorBuffer(unittest.TestCase):
    def test_overlapping_triangles_keep_nearer_color(self):
        near_color = (220, 30, 40)
        far_color = (30, 140, 220)
        near_tri = (Point3d(-1, -1, 5), Point3d(1, -1, 5), Point3d(0, 1, 5))
        far_tri = (Point3d(-1, -1, 10), Point3d(1, -1, 10), Point3d(0, 1, 10))

        r = make_renderer(64, 48)
        cx, cy = 32, 24

        # Far first, then near
        r.draw_triangle(*far_tri, color=far_color)
        r.draw_triangle(*near_tri, color=near_color)
        np.testing.assert_array_equal(r.color[cy, cx], near_color)

        # Near first, then far: z-test must reject the farther triangle
        r.clear_grid()
        r.draw_triangle(*near_tri, color=near_color)
        r.draw_triangle(*far_tri, color=far_color)
        np.testing.assert_array_equal(r.color[cy, cx], near_color)
        self.assertAlmostEqual(r.z_buffer[cy, cx], 5)

    def test_perspective_correct_depth_interpolation(self):
        r = make_renderer(64, 48)
        focal_px = (64 / 2) / np.tan(
            np.radians(r.camera.effective_fov(64)) / 2
        )

        def point_at_screen(x, y, z):
            return Point3d(
                (x - 32) * z / focal_px,
                (y - 24) * z / focal_px,
                z,
            )

        v1 = point_at_screen(12, 24, 2)
        v2 = point_at_screen(52, 12, 50)
        v3 = point_at_screen(52, 36, 50)

        r.draw_triangle(v1, v2, v3, color=(220, 30, 40))

        expected_depth = 1 / ((0.5 / 2) + (0.25 / 50) + (0.25 / 50))

        self.assertAlmostEqual(
            r.z_buffer[24, 32],
            expected_depth,
            delta=expected_depth * 0.01,
        )

    def test_ground_occludes_farther_box_at_midpoint(self):
        r = make_renderer(64, 48)
        focal_px = (64 / 2) / np.tan(
            np.radians(r.camera.effective_fov(64)) / 2
        )

        def point_at_screen(x, y, z):
            return Point3d(
                (x - 32) * z / focal_px,
                (y - 24) * z / focal_px,
                z,
            )

        # Ground quad: depth changes from 2 to 50.
        v0 = point_at_screen(12, 12, 2)
        v1 = point_at_screen(52, 12, 50)
        v2 = point_at_screen(52, 36, 50)
        v3 = point_at_screen(12, 36, 2)

        ground_color = (220, 30, 40)
        box_color = (30, 140, 220)

        r.draw_triangle(v0, v1, v2, color=ground_color)
        r.draw_triangle(v0, v2, v3, color=ground_color)

        # A farther box surface covering the midpoint.
        box = (
            point_at_screen(30, 22, 10),
            point_at_screen(34, 22, 10),
            point_at_screen(32, 26, 10),
        )
        r.draw_triangle(*box, color=box_color)

        np.testing.assert_array_equal(r.color[24, 32], ground_color)
        self.assertAlmostEqual(r.z_buffer[24, 32], 3.84615, delta=0.04)

    def test_char_path_unchanged_without_color(self):
        r = make_renderer(64, 48)
        cx, cy = 32, 24

        r.draw_plane_xy(-1, 1, -1, 1, 8, char="X")
        self.assertEqual(r.grid[cy, cx], "X")
        np.testing.assert_array_equal(r.color[cy, cx], (0, 0, 0))

    def test_200_distinct_rgb_colors_without_palette(self):
        r = make_renderer(192, 108)
        r.clear_grid(background=(0, 0, 0))

        rng = random.Random(42)
        expected_colors = set()
        while len(expected_colors) < 200:
            color = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            if color != (0, 0, 0):
                expected_colors.add(color)

        for i, color in enumerate(expected_colors):
            col = i % 20
            row = i // 20
            x_world = (col - 10) * 0.25
            y_world = (row - 5) * 0.25
            r.draw_line(Point3d(x_world, y_world, 5), Point3d(x_world, y_world, 5), color=color)

        unique_colors = {tuple(int(c) for c in px) for px in r.color.reshape(-1, 3)} - {(0, 0, 0)}
        self.assertEqual(unique_colors, expected_colors)


    def test_triangle_coverage_matches_old_implementation(self):
        rng = random.Random(42)
        width, height = 64, 48

        for iteration in range(10000):
            vertices = [
                Point3d(
                    rng.uniform(-10, width + 10),
                    rng.uniform(-10, height + 10),
                    rng.uniform(1, 20),
                )
                for _ in range(3)
            ]

            r = make_renderer(width, height)

            # Project vertices into screen coordinates
            projected_vertices = [
                r.plot_point(v) for v in vertices
            ]

            # Draw using the new implementation
            r.draw_triangle(*vertices, char="X", depth_test=False)

            new_coverage = r.grid == "X"

            # Compare against the old implementation
            old_coverage = old_triangle_coverage(
                width, height, *projected_vertices
            )

            np.testing.assert_array_equal(
                new_coverage,
                old_coverage,
                err_msg=f"Coverage mismatch at iteration {iteration}",
            )

    def test_painter_triangle_updates_buffers_without_depth_writes(self):
        r = make_renderer(64, 48)
        triangle = (
            Point3d(-1, -1, 5),
            Point3d(1, -1, 5),
            Point3d(0, 1, 5),
        )
        color = (12, 34, 56)

        r.draw_triangle(*triangle, char="P", color=color, depth_test=False)

        self.assertEqual(r.grid[24, 32], "P")
        np.testing.assert_array_equal(r.color[24, 32], color)
        self.assertTrue(np.isinf(r.z_buffer).all())

    def test_degenerate_and_offscreen_triangles_draw_nothing(self):
        r = make_renderer(64, 48)
        degenerate = (
            Point3d(-1, 0, 5),
            Point3d(0, 0, 5),
            Point3d(1, 0, 5),
        )
        offscreen = (
            Point3d(100, 100, 5),
            Point3d(101, 100, 5),
            Point3d(100, 101, 5),
        )

        r.draw_triangle(*degenerate, char="X", depth_test=False)
        r.draw_triangle(*offscreen, char="X", depth_test=False)

        self.assertFalse(np.any(r.grid == "X"))

    def test_clipped_boundary_coverage_matches_old_for_both_windings(self):
        width, height = 64, 48
        r = make_renderer(width, height)
        z = 5.0
        focal_px = (width / 2) / np.tan(
            np.radians(r.camera.effective_fov(width)) / 2
        )
        screen_points = [(-4, 8), (36, 8), (8, 40)]
        vertices = [
            Point3d(
                (sx - width / 2) * z / focal_px,
                (sy - height / 2) * z / focal_px,
                z,
            )
            for sx, sy in screen_points
        ]

        for triangle in (vertices, list(reversed(vertices))):
            r.clear_grid()
            projected = [r.plot_point(vertex) for vertex in triangle]
            r.draw_triangle(*triangle, char="X", depth_test=False)

            np.testing.assert_array_equal(
                r.grid == "X",
                old_triangle_coverage(width, height, *projected),
            )

    def test_draw_sky_fills_color_buffer_with_gradient(self):
        r = make_renderer(64, 48)
        stops = [
            (0.0, (0, 0, 255)),
            (0.5, (0, 255, 0)),
            (1.0, (255, 0, 0)),
        ]

        r.draw_sky(stops=stops, horizon=False)

        np.testing.assert_array_equal(r.color[0, 0], (0, 0, 255))
        np.testing.assert_array_equal(r.color[47, 0], (255, 0, 0))
        self.assertTrue(r.color_mask.all())


    def test_draw_sky_does_not_modify_depth_buffer(self):
        r = make_renderer()
        original_depth = r.z_buffer.copy()

        r.draw_sky()

        np.testing.assert_array_equal(r.z_buffer, original_depth)


    def test_horizon_row_matches_distant_point_projection(self):
        r = make_renderer(160, 80)
        r.camera.pitch_angle = 0.2

        fov_deg = r.camera.effective_fov(r.canvas_width)
        focal_px = (r.canvas_width / 2.0) / np.tan(
            np.radians(fov_deg) / 2.0
        )

        expected_row = r.camera.horizon_row(r.canvas_height, focal_px)
        distant_point = r.plot_point(Point3d(0, 0, 1_000_000))

        self.assertAlmostEqual(expected_row, distant_point.y, delta=1.0)

if __name__ == "__main__":
    unittest.main()
