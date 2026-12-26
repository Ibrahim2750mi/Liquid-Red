"""Render an indexed mesh in an SDL2 window.

Run: python examples/gui_mesh.py
Headless: SDL_VIDEODRIVER=dummy python examples/gui_mesh.py --frames 1
"""

import argparse
import time
from pathlib import Path

import numpy as np

from LiquidRed import Mesh
from LiquidRed.camera import Camera, FlyController
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window
from LiquidRed.image import save_png

parser = argparse.ArgumentParser()
parser.add_argument(
    "--frames", type=int, default=None,
    help="Stop after rendering the specified number of frames."
)
args = parser.parse_args()

W, H = 128, 64

camera = Camera(position=(0, 0, -6), fov=65)
controller = FlyController(camera)

light = np.array([0.5, -0.7, -1.0])
light /= np.linalg.norm(light)

renderer = Renderer(camera, light, W, H)

mesh = Mesh.box(2, 2, 2)
"""
Other examples can be:
mesh = Mesh.sphere(2, 20)
mesh = Mesh.cylinder(1, 3, 16)
mesh = Mesh.cone(2, 3, 16)
"""

win = Window(renderer, palette="red", fps=60)

previous_time = time.perf_counter()
frame_count = 0

try:
    while win.poll():

        current_time = time.perf_counter()
        dt = current_time - previous_time
        previous_time = current_time

        controller.update(win.pressed, dt)
        renderer.clear_grid()

        # mesh 1
        renderer.draw_mesh(
            mesh,
            position=(0, 1, 8)
        )

        # mesh 2
        renderer.draw_mesh(
            mesh,
            position=(15, 1, 8)
        )

        win.present()
        
        win.tick()

        frame_count += 1

        if args.frames is not None and frame_count >= args.frames:
            frame = win.to_rgb()
            
            output_path = Path(__file__).resolve().parent / "mesh_render.png"

            save_png(output_path, frame)

            print(f"Frame saved to: {output_path}")
            break

finally:
    win.close()
