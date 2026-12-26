"""Boxes with blob shadows on a floor. Run: python examples/blob_shadows.py

Controls: W/A/S/D to move, arrow keys to look, Esc to quit.
"""

import sys
import time

import numpy as np

from LiquidRed import Camera, Cube, Renderer
from LiquidRed.camera import FlyController
from LiquidRed.gui import Window

BOXES = (
    # (size, x, z, color)
    (2.0, -4.0, 8.0, (200, 80, 70)),
    (1.5, 0.0, 6.0, (80, 170, 90)),
    (3.0, 4.5, 10.0, (80, 120, 210)),
    (1.0, 1.5, 12.0, (220, 190, 80)),
)


def main(max_frames=None):
    """Run the demo. ``max_frames`` stops early (used for headless checks)."""
    camera = Camera(position=(0.0, -7.0, -3.0), pitch=0.55, fov=70)
    controller = FlyController(camera, speed=4.0)
    renderer = Renderer(camera, np.array([0.3, -1.0, -0.4]), 128, 72)
    window = Window(renderer, title="Blob shadows", fps=60)

    cubes = [Cube(size, x, -size / 2, z) for size, x, z, _ in BOXES]  # y=0 is the floor; up is negative y

    previous = time.perf_counter()
    frames = 0
    while window.poll():
        now = time.perf_counter()
        controller.update(window.pressed, now - previous)
        previous = now

        renderer.clear_grid()
        renderer.draw_sky()
        renderer.draw_plane_xz(-40, 40, -10, 60, 0.0, color=(70, 110, 70), two_sided=True)  # the floor
        for size, x, z, _ in BOXES:  # shadows go right after the floor and before the objects
            renderer.draw_shadow((x, -size / 2, z), size * 1.8, ground_y=0.0)
        for cube, (_, _, _, color) in zip(cubes, BOXES, strict=True):
            for face in cube.faces:
                renderer.draw_plane(*face, color=color)
        window.present()
        window.tick()

        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
    window.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
