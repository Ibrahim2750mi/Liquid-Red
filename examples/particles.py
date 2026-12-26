"""Flame, sparks and dust particles. Run: python examples/particles.py

Controls: W/A/S/D to move, arrow keys to look, Esc to quit.
"""

import sys
import time

import numpy as np

from LiquidRed import Camera, ParticleEmitter, Renderer
from LiquidRed.camera import FlyController
from LiquidRed.gui import Window


def main(max_frames=None):
    """Run the particle demo. ``max_frames`` stops early (used for headless checks)."""
    camera = Camera(position=(0.0, -1.5, 0.0), fov=70)
    controller = FlyController(camera, speed=4.0)
    renderer = Renderer(camera, np.array([0.0, -1.0, -0.5]), 128, 72)
    window = Window(renderer, title="Particles", fps=60)

    flame = ParticleEmitter.flame(300, seed=1)
    sparks = ParticleEmitter.sparks(300, seed=2)
    dust = ParticleEmitter.dust(300, seed=3)

    previous = time.perf_counter()
    frames = 0
    while window.poll():
        now = time.perf_counter()
        controller.update(window.pressed, now - previous)
        previous = now

        flame.emit(4, (-3.0, 0.0, 9.0))
        sparks.emit(2, (0.0, 0.0, 9.0))
        dust.emit(1, (3.0, 0.0, 9.0))
        for emitter in (flame, sparks, dust):
            emitter.update()

        renderer.clear_grid()
        renderer.draw_sky()
        renderer.draw_plane_xz(-30, 30, 0, 40, 0, color=(45, 70, 45), two_sided=True)
        for emitter in (flame, sparks, dust):
            emitter.draw(renderer)
        window.present()
        window.tick()

        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
    window.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
