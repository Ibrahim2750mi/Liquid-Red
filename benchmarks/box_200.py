#!/usr/bin/env python3
"""
Benchmark for 200 box frustum culling (Issue #36 / #38).

Tests frustum culling performance with 200 boxes using draw_mesh.
Compares rendering with and without frustum culling.
"""

import gc
import random
import statistics
import time

import numpy as np

from LiquidRed import Camera, Renderer
from LiquidRed.mesh import Mesh


WIDTH = 192
HEIGHT = 108
BOX_COUNT = 200
REPEATS = 10
WARMUPS = 2
SEED = 42


def make_renderer():
    camera = Camera(position=(0, 0, 0), fov=75.0)
    return Renderer(
        camera,
        np.array([0.0, 0.0, -1.0]),
        WIDTH,
        HEIGHT,
    )


def make_box_scene():
    """Create a scene with 200 randomly positioned boxes."""
    rng = random.Random(SEED)
    camera = Camera(position=(0, 0, 0), fov=75.0)

    # Create a box mesh
    box = Mesh.box(1.0, 1.0, 1.0)

    boxes = []
    for _ in range(BOX_COUNT):
        # Random position in a 100x100x100 area
        x = random.uniform(-50, 50)
        y = random.uniform(-10, 10)
        z = random.uniform(5, 100)

        # Random color
        color = (
            random.randint(50, 255),
            random.randint(50, 255),
            random.randint(50, 255),
        )

        boxes.append((x, y, z, color))

    return box, boxes


def run_with_culling(box, boxes):
    """Render with frustum culling enabled."""
    renderer = Renderer(
        Camera(position=(0, 0, 0), fov=75.0),
        np.array([0.0, 0.0, -1.0]),
        192,
        108,
    )

    for x, y, z, color in boxes:
        renderer.draw_mesh(
            box,
            position=(x, y, z),
            color=color,
        )

    return renderer


def run_without_culling(box, boxes):
    """Render without frustum culling (by temporarily disabling camera.can_see)."""
    # We'll simulate no culling by modifying the camera.can_see to always return True
    camera = Camera(position=(0, 0, 0), fov=75.0)
    renderer = Renderer(
        camera,
        np.array([0.0, 0.0, -1.0]),
        192,
        108,
    )

    # Monkey-patch can_see to always return True
    original_can_see = camera.can_see
    camera.can_see = lambda *args, **kwargs: True

    for x, y, z, color in boxes:
        renderer.draw_mesh(
            box,
            position=(x, y, z),
            color=color,
        )

    camera.can_see = original_can_see
    return renderer


def main():
    print("=" * 60)
    print("200 Box Frustum Culling Benchmark")
    print("=" * 60)

    box, boxes = make_box_scene()

    print(f"Canvas: {192} x {108}")
    print(f"Boxes: {len(boxes)}")
    print(f"Warm-up runs: 2")
    print(f"Measured runs: 10")
    print()

    implementations = {
        "with_culling": run_with_culling,
        "without_culling": run_without_culling,
    }
    timings = {name: [] for name in implementations}

    rng = random.Random(SEED + 1)

    # Warmup
    for function in implementations.values():
        for _ in range(2):
            function(Mesh.box(1, 1, 1), [(0, 0, 10, (255, 255, 255))])

    # Measure
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()

    try:
        names = list(implementations)
        for _ in range(10):
            order = list(names)
            random.Random(42).shuffle(order)
            trial = {}
            for name in order:
                start = time.perf_counter()
                implementations[name](Mesh.box(1, 1, 1), boxes)
                trial[name] = time.perf_counter() - start
            for name, elapsed in trial.items():
                timings[name].append(elapsed)
    finally:
        gc.enable()

    culling_time = statistics.median(timings["with_culling"])
    no_culling_time = statistics.median(timings["without_culling"])
    speedup = no_culling_time / culling_time

    print("Individual timings (seconds)")
    print("----------------------------")
    for index in range(10):
        print(
            f"{index + 1:2d}: with={timings['with_culling'][index]:.6f}, "
            f"without={timings['without_culling'][index]:.6f}"
        )
    print()
    print("Benchmark results")
    print("-----------------")
    print(f"With culling:    {culling_time:.6f} seconds")
    print(f"Without culling: {no_culling_time:.6f} seconds")
    print()
    print(f"Culling speedup: {speedup:.2f}x")
    print(
        f"Time saved:      {(1 - culling_time / no_culling_time) * 100:.2f}%"
    )


if __name__ == "__main__":
    main()