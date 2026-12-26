
"""
Benchmark for triangle rasterization.

Compares:
1. Original meshgrid-based rasterizer with depth testing.
2. Optimized broadcasting rasterizer with depth testing.
3. Optimized broadcasting rasterizer without depth testing.

Uses a fixed scene containing 800 triangles.
"""

import gc
import random
import statistics
import time

import numpy as np

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d, point_position_wrt_line
from LiquidRed.grid import Renderer

WIDTH = 192
HEIGHT = 108
TRIANGLE_COUNT = 800
REPEATS = 15
WARMUPS = 2
SEED = 42


def make_renderer():
    camera = Camera(position=(0, 0, 0))
    return Renderer(
        camera,
        np.array([0.0, 0.0, -1.0]),
        WIDTH,
        HEIGHT,
    )


def make_scene():
    """Create a deterministic scene with triangle sizes from 2px to full screen."""
    rng = random.Random(SEED)
    camera = Camera(position=(0, 0, 0))

    fov = camera.effective_fov(WIDTH)
    focal_px = (WIDTH / 2.0) / np.tan(np.radians(fov) / 2.0)

    triangles = []

    for i in range(TRIANGLE_COUNT):
        # Progressively cover sizes from tiny to nearly full-screen.
        fraction = i / (TRIANGLE_COUNT - 1)
        size = 2.0 + fraction * max(WIDTH, HEIGHT)

        center_x = rng.uniform(0, WIDTH)
        center_y = rng.uniform(0, HEIGHT)
        z = rng.uniform(5.0, 20.0)

        points = [
            (
                center_x - size * 0.5,
                center_y - size * 0.35,
            ),
            (
                center_x + size * 0.5,
                center_y - size * 0.35,
            ),
            (
                center_x,
                center_y + size * 0.5,
            ),
        ]

        vertices = []

        for sx, sy in points:
            world_x = (sx - WIDTH / 2.0) * z / focal_px
            world_y = (sy - HEIGHT / 2.0) * z / focal_px
            vertices.append(Point3d(world_x, world_y, z))

        triangles.append(tuple(vertices))

    return triangles


def draw_old_triangle(renderer, v1, v2, v3, depth_test=True):
    """Reference implementation using meshgrid and the original edge function."""
    v1, v2, v3 = (
        renderer.plot_point(v1),
        renderer.plot_point(v2),
        renderer.plot_point(v3),
    )

    min_x = int(max(0, np.floor(min(v1.x, v2.x, v3.x))))
    max_x = int(min(WIDTH - 1, np.ceil(max(v1.x, v2.x, v3.x))))
    min_y = int(max(0, np.floor(min(v1.y, v2.y, v3.y))))
    max_y = int(min(HEIGHT - 1, np.ceil(max(v1.y, v2.y, v3.y))))

    if min_x >= max_x or min_y >= max_y:
        return

    xs = np.arange(min_x, max_x + 1)
    ys = np.arange(min_y, max_y + 1)
    gx, gy = np.meshgrid(xs, ys)

    area = point_position_wrt_line(v1, v2, v3.x, v3.y)

    if area == 0:
        return

    w1 = point_position_wrt_line(v2, v3, gx, gy) / area
    w2 = point_position_wrt_line(v3, v1, gx, gy) / area
    w3 = point_position_wrt_line(v1, v2, gx, gy) / area

    eps = -1e-9
    inside = (w1 >= eps) & (w2 >= eps) & (w3 >= eps)

    abs_gy = gy[inside]
    abs_gx = gx[inside]

    if depth_test:
        z = w1 * v1.z + w2 * v2.z + w3 * v3.z
        visible = renderer.is_visible(
            abs_gx, abs_gy, z[inside], "X"
        )
    else:
        visible = np.ones(len(abs_gx), dtype=bool)

    renderer.grid[abs_gy[visible], abs_gx[visible]] = "X"


def run_old(triangles):
    renderer = make_renderer()

    for triangle in triangles:
        draw_old_triangle(renderer, *triangle, depth_test=True)

    return renderer


def run_new(triangles, depth_test=True):
    renderer = make_renderer()

    for triangle in triangles:
        renderer.draw_triangle(
            *triangle,
            char="X",
            depth_test=depth_test,
        )

    return renderer


def main():
    triangles = make_scene()
    implementations = {
        "old": run_old,
        "depth": lambda scene: run_new(scene, depth_test=True),
        "painter": lambda scene: run_new(scene, depth_test=False),
    }
    timings = {name: [] for name in implementations}
    order_rng = random.Random(SEED + 1)

    print(f"Canvas: {WIDTH} x {HEIGHT}")
    print(f"Triangles per scene: {TRIANGLE_COUNT}")
    print(f"Warm-up runs per mode: {WARMUPS}")
    print(f"Measured runs per mode: {REPEATS}")
    print()

    gc.collect()
    for function in implementations.values():
        for _ in range(WARMUPS):
            function(triangles)

    # Measure matched trials and rotate their order so no implementation is
    # consistently favored by warm CPU/cache state or background load.
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        names = list(implementations)
        for _ in range(REPEATS):
            order_rng.shuffle(names)
            trial = {}
            for name in names:
                start = time.perf_counter()
                implementations[name](triangles)
                trial[name] = time.perf_counter() - start
            for name, elapsed in trial.items():
                timings[name].append(elapsed)
    finally:
        if gc_was_enabled:
            gc.enable()

    old_time = statistics.median(timings["old"])
    new_depth_time = statistics.median(timings["depth"])
    new_painter_time = statistics.median(timings["painter"])
    paired_depth_speedup = statistics.median(
        old / depth for old, depth in zip(timings["old"], timings["depth"], strict=True)
    )
    paired_painter_improvement = statistics.median(
        (1 - painter / depth) * 100
        for depth, painter in zip(timings["depth"], timings["painter"], strict=True)
    )

    print("Individual timings (seconds)")
    print("----------------------------")
    for index in range(REPEATS):
        print(
            f"{index + 1:2d}: old={timings['old'][index]:.6f}, "
            f"depth={timings['depth'][index]:.6f}, "
            f"painter={timings['painter'][index]:.6f}"
        )
    print()
    print("Benchmark results")
    print("-----------------")
    print(f"Original meshgrid:       {old_time:.6f} seconds")
    print(f"Broadcast + depth test:  {new_depth_time:.6f} seconds")
    print(f"Broadcast + painter:     {new_painter_time:.6f} seconds")
    print()

    print(f"Depth-tested speedup:     {old_time / new_depth_time:.2f}x")
    print(f"Paired depth speedup:     {paired_depth_speedup:.2f}x")
    print(
        "Depth-tested reduction:   "
        f"{(1 - new_depth_time / old_time) * 100:.2f}%"
    )
    print(f"Painter speedup vs old:   {old_time / new_painter_time:.2f}x")
    print(
        "Painter reduction vs old: "
        f"{(1 - new_painter_time / old_time) * 100:.2f}%"
    )
    print(
        "Painter improvement vs depth: "
        f"{(1 - new_painter_time / new_depth_time) * 100:.2f}%"
    )
    print(
        "Paired painter improvement: "
        f"{paired_painter_improvement:.2f}%"
    )


if __name__ == "__main__":
    main()
