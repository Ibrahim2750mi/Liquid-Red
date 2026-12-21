"""
Benchmark for the particle emitter with 500 particles.

Measures the cost of one frame's worth of work for each stage:
1. ``emit`` of 10 particles into a full pool (ring-buffer recycling).
2. ``update`` of all 500 particles (vectorized physics, no allocation).
3. ``draw`` of 500 spherical billboards (dominated by the renderer, not the emitter).

Run with: python benchmarks/particles.py
"""

import gc
import statistics
import time

import numpy as np

from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.particles import ParticleEmitter

WIDTH = 192
HEIGHT = 108
PARTICLES = 500
REPEATS = 30
WARMUPS = 3
SEED = 42


def timed(function):
    """Return the median run time of ``function`` in milliseconds."""
    for _ in range(WARMUPS):
        function()
    gc.collect()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def main():
    """Print the median time per stage for a pool of 500 particles."""
    camera = Camera(position=(0, -1, 0), fov=70)
    renderer = Renderer(camera, np.array([0.0, 0.0, -1.0]), WIDTH, HEIGHT)
    emitter = ParticleEmitter.flame(PARTICLES, seed=SEED)
    emitter.emit(PARTICLES, (0.0, 1.0, 10.0))
    emitter.update()

    def draw():
        renderer.clear_grid()
        emitter.draw(renderer)

    print(f"{PARTICLES} particles, canvas {WIDTH}x{HEIGHT}, median of {REPEATS} runs")
    print(f"emit 10 : {timed(lambda: emitter.emit(10, (0.0, 1.0, 10.0))):8.4f} ms")
    print(f"update  : {timed(emitter.update):8.4f} ms")
    print(f"draw    : {timed(draw):8.4f} ms")


if __name__ == "__main__":
    main()
