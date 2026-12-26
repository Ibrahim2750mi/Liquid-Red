"""Benchmark individual versus batched triangle rendering.

Run from the repository root:
    python examples/benchmark_draw_triangles.py
"""

import time

import numpy as np

from LiquidRed import Camera
from LiquidRed.geometry import Point3d
from LiquidRed.grid import Renderer, njit

TRIANGLE_COUNT = 200
W, H = 160, 100
WARMUP_RUNS = 2
BENCHMARK_RUNS = 7


def build_scene():
    """Create a deterministic grid of small visible triangles."""
    triangles = []
    colors = []

    for row in range(10):
        for col in range(20):
            x = -7.6 + col * 0.8
            y = -3.6 + row * 0.8
            z = 20.0

            triangles.append([
                [x - 0.25, y - 0.2, z],
                [x + 0.25, y - 0.2, z],
                [x, y + 0.25, z],
            ])

            colors.append([
                (col * 13) % 256,
                (row * 23) % 256,
                180,
            ])

    return (
        np.asarray(triangles, dtype=float),
        np.asarray(colors, dtype=np.uint8),
    )


def make_renderer():
    """Create a fresh renderer."""
    camera = Camera(position=(0, 0, 0), fov=65)
    return Renderer(camera, (0.5, -0.7, -1.0), W, H)


def render_individually(renderer, vertices, colors):
    """Draw triangles using repeated public API calls."""
    for triangle, color in zip(vertices, colors, strict=False):
        points = [Point3d(*vertex) for vertex in triangle]
        renderer.draw_triangle(
            *points,
            color=tuple(int(channel) for channel in color),
        )


def render_batch(renderer, vertices, colors):
    """Draw all triangles using the batch API."""
    renderer.draw_triangles(vertices, colors)


def benchmark(render_function, vertices, colors):
    """Return median rendering time across repeated runs."""
    renderer = make_renderer()

    for _ in range(WARMUP_RUNS):
        renderer.clear_grid()
        render_function(renderer, vertices, colors)

    timings = []

    for _ in range(BENCHMARK_RUNS):
        renderer.clear_grid()

        start = time.perf_counter()
        render_function(renderer, vertices, colors)
        timings.append(time.perf_counter() - start)

    return float(np.median(timings))


def main():
    """Run and report the benchmark."""
    vertices, colors = build_scene()

    # Verify both public APIs produce identical output.
    individual_renderer = make_renderer()
    batch_renderer = make_renderer()

    render_individually(individual_renderer, vertices, colors)
    render_batch(batch_renderer, vertices, colors)

    np.testing.assert_array_equal(
        individual_renderer.color,
        batch_renderer.color,
    )
    np.testing.assert_array_equal(
        individual_renderer.color_mask,
        batch_renderer.color_mask,
    )
    np.testing.assert_allclose(
        individual_renderer.z_buffer,
        batch_renderer.z_buffer,
        rtol=1e-6,
        atol=1e-6,
    )

    individual_time = benchmark(
        render_individually, vertices, colors
    )
    batch_time = benchmark(
        render_batch, vertices, colors
    )

    individual_us = individual_time * 1e6 / TRIANGLE_COUNT
    batch_us = batch_time * 1e6 / TRIANGLE_COUNT
    speedup = individual_time / batch_time

    print(f"Triangles: {TRIANGLE_COUNT}")
    print(f"Numba enabled: {njit is not None}")
    print(f"Individual: {individual_time * 1000:.3f} ms")
    print(f"Batch:      {batch_time * 1000:.3f} ms")
    print(f"Individual per triangle: {individual_us:.3f} us")
    print(f"Batch per triangle:      {batch_us:.3f} us")
    print(f"Speedup: {speedup:.2f}x")
    print("Rendered buffers: identical")


if __name__ == "__main__":
    main()
