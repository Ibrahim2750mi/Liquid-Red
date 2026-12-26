"""
Benchmark for back-face culling on a scene of closed boxes.

Draws the same grid of boxes with ``cull="none"`` and ``cull="back"`` and reports the
median frame time and how many triangles reach the rasterizer.

Run with: python benchmarks/backface_culling.py
"""

import gc
import statistics
import time

import numpy as np

from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.mesh import Mesh

WIDTH = 192
HEIGHT = 108
BOXES_PER_SIDE = 7
REPEATS = 30
WARMUPS = 3


def build_scene():
    """Return a renderer, a box mesh and the positions of a grid of boxes in front of the camera."""
    camera = Camera(position=(0.0, -6.0, -8.0), fov=70)
    camera.look_at((0.0, 0.0, 6.0))
    renderer = Renderer(camera, np.array([0.3, -1.0, -0.4]), WIDTH, HEIGHT)
    box = Mesh.box(1.0, 1.0, 1.0)
    half = BOXES_PER_SIDE // 2
    positions = [(3.0 * x, -0.5, 3.0 * z + 6.0) for x in range(-half, half + 1) for z in range(-half, half + 1)]
    return renderer, box, positions


def run_frame(renderer, box, positions, cull):
    """Draw every box once and return the number of triangles sent to the rasterizer."""
    sent = 0
    original = renderer._rasterize_triangle

    def counting(*args, **kwargs):
        nonlocal sent
        sent += 1
        return original(*args, **kwargs)

    renderer._rasterize_triangle = counting
    try:
        renderer.clear_grid()
        for position in positions:
            renderer.draw_mesh(box, position=position, color=(200, 120, 60), cull=cull)
    finally:
        del renderer._rasterize_triangle
    return sent


def main():
    """Print the median time per frame and triangle counts with and without culling."""
    renderer, box, positions = build_scene()
    print(f"{len(positions)} closed boxes ({len(box.faces)} triangles each), canvas {WIDTH}x{HEIGHT}")
    results = {}
    for cull in ("none", "back"):
        for _ in range(WARMUPS):
            run_frame(renderer, box, positions, cull)
        gc.collect()
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            sent = run_frame(renderer, box, positions, cull)
            times.append((time.perf_counter() - start) * 1000.0)
        results[cull] = (statistics.median(times), sent)
        print(f'cull="{cull}": {results[cull][0]:8.2f} ms/frame, {sent} triangles rasterized')
    print(f"speed-up: {results['none'][0] / results['back'][0]:.2f}x")


if __name__ == "__main__":
    main()
