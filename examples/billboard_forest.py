"""Forest of 500 billboards. Run: python examples/billboard_forest.py

Controls: W/A/S/D to move, arrow keys to look, Esc to quit.
"""

import sys
import time

import numpy as np

from LiquidRed.camera import Camera, FlyController
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window

W, H = 128, 72
TREES = 500


def main(max_frames=None):
    """Draw a forest of billboards. ``max_frames`` stops early (used for headless checks)."""
    rng = np.random.default_rng(6)
    spots = rng.uniform([-80.0, 5.0], [80.0, 160.0], size=(TREES, 2))
    greens = rng.integers(90, 190, size=TREES)

    camera = Camera(position=(0, -1.6, 0), fov=70)
    controller = FlyController(camera, speed=8.0)
    renderer = Renderer(camera, np.array([0.0, -1.0, -0.5]), W, H)
    window = Window(renderer, title="Billboard forest", fps=60)

    previous = time.perf_counter()
    frames = 0
    while window.poll():
        now = time.perf_counter()
        controller.update(window.pressed, now - previous)
        previous = now

        renderer.clear_grid()
        renderer.draw_sky()
        renderer.draw_plane_xz(-200, 200, -50, 300, 0, color=(40, 90, 40), two_sided=True)
        for (x, z), green in zip(spots, greens, strict=True):
            renderer.draw_billboard((x, 0.0, z), 2.5, 5.0, (30, int(green), 50))
        window.present()
        window.tick()

        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
    window.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
