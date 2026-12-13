"""Use Left/Right for health, Down/Up for energy, and Escape to quit."""

import time

import numpy as np

from LiquidRed import Camera, Cube, Renderer
from LiquidRed.gui import Window


def draw_hud(renderer, health, energy):
    """
    Draw a fixed panel over the rotating cube.

    Parameters
    ----------
    renderer : Renderer
        Renderer containing the finished 3D scene.
    health, energy : float
        Fractions of the two bars to fill, from 0 to 1.
    """
    green = (57, 226, 158)
    gold = (255, 193, 71)
    track = (44, 58, 82)

    renderer.begin_overlay()
    renderer.draw_panel(5, 5, 72, 25, (14, 23, 40), border=(101, 131, 167))
    renderer.draw_rect(9, 11, 7, 3, green)
    renderer.draw_rect(11, 9, 3, 7, green)
    renderer.draw_bar(20, 10, 52, 5, health, green, track)
    renderer.draw_rect(9, 20, 6, 5, gold)
    renderer.draw_rect(15, 21, 1, 3, gold)
    renderer.draw_bar(20, 20, 52, 5, energy, gold, track)


def main():
    """Run the interactive HUD example."""
    camera = Camera(z=0, zoom=26)
    camera.pitch_angle = -0.35
    renderer = Renderer(camera, np.array([0.4, -0.6, -0.7]), 192, 108)
    cube = Cube(2)
    title = "LiquidRed | Left/Right: health | Down/Up: energy | Esc: quit"
    window = Window(renderer, title=title, scale=5, palette=lambda t: (86 * t, 178 * t, 255 * t))
    window.lut[ord(" ")] = (6, 12, 25)
    health, energy = 75, 50
    start = time.perf_counter()

    try:
        while window.poll():
            if window.just_pressed("left"):
                health = max(0, health - 5)
            if window.just_pressed("right"):
                health = min(100, health + 5)
            if window.just_pressed("down"):
                energy = max(0, energy - 5)
            if window.just_pressed("up"):
                energy = min(100, energy + 5)

            renderer.clear_grid()
            camera.yaw_angle = 0.65 + (time.perf_counter() - start) * 0.6
            for face in cube.faces:
                renderer.draw_plane(*face)
            draw_hud(renderer, health / 100, energy / 100)
            window.present()
            window.tick()
    finally:
        window.close()


if __name__ == "__main__":
    main()
