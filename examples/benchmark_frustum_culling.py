"""Benchmark whole-mesh frustum culling with 200 boxes.

Run from the repository root:
    python examples/benchmark_frustum_culling.py
"""

import time

import numpy as np

from LiquidRed import Camera, Mesh
from LiquidRed.grid import Renderer

BOX_COUNT = 200
W, H = 160, 100
WARMUP_RUNS = 3
BENCHMARK_RUNS = 20


def build_scene():
    """Create 100 visible and 100 off-screen boxes."""
    mesh = Mesh.box(1, 1, 1)
    positions = []

    # 100 boxes distributed across the visible area.
    for i in range(100):
        x = ((i % 10) - 4.5) * 0.7
        y = ((i // 10) - 4.5) * 0.7
        positions.append((x, y, 12.0))

    # 100 boxes well outside the horizontal frustum.
    for i in range(100):
        x = 100.0 + i
        positions.append((x, 0.0, 12.0))

    return mesh, positions


def render_scene(renderer, mesh, positions):
    """Render the complete scene."""
    renderer.clear_grid()

    for position in positions:
        renderer.draw_mesh(mesh, position=position)

    return renderer.to_image()


def benchmark(renderer, mesh, positions, culling_enabled):
    """Measure repeated scene rendering."""
    original_culling = renderer._mesh_is_outside_frustum

    if not culling_enabled:
        renderer._mesh_is_outside_frustum = (
            lambda *args, **kwargs: False
        )

    try:
        # Warm-up runs are excluded from the measurements.
        for _ in range(WARMUP_RUNS):
            render_scene(renderer, mesh, positions)

        timings = []

        for _ in range(BENCHMARK_RUNS):
            start = time.perf_counter()
            render_scene(renderer, mesh, positions)
            timings.append(time.perf_counter() - start)

        return float(np.mean(timings))

    finally:
        renderer._mesh_is_outside_frustum = original_culling


def main():
    """Run and report the benchmark."""
    camera = Camera(position=(0, 0, 0), fov=65)
    renderer = Renderer(
        camera,
        light_direction_vector=(0.5, -0.7, -1.0),
        canvas_width=W,
        canvas_height=H,
    )

    mesh, positions = build_scene()

    # Verify that both modes produce the same rendered image.
    culled_image = render_scene(renderer, mesh, positions)

    original_culling = renderer._mesh_is_outside_frustum
    renderer._mesh_is_outside_frustum = lambda *args, **kwargs: False

    try:
        uncullled_image = render_scene(renderer, mesh, positions)
    finally:
        renderer._mesh_is_outside_frustum = original_culling

    if not np.array_equal(culled_image, uncullled_image):
        raise AssertionError(
            "Culling changed the rendered output."
        )

    culled_time = benchmark(
        renderer, mesh, positions, culling_enabled=True
    )
    uncullled_time = benchmark(
        renderer, mesh, positions, culling_enabled=False
    )

    speedup = uncullled_time / culled_time

    print(f"Boxes: {BOX_COUNT}")
    print("Visible boxes: 100")
    print("Off-screen boxes: 100")
    print(f"Average with culling:    {culled_time * 1000:.3f} ms")
    print(f"Average without culling: {uncullled_time * 1000:.3f} ms")
    print(f"Speedup: {speedup:.2f}x")
    print("Rendered output: identical")


if __name__ == "__main__":
    main()
