
"""Render an OBJ model in an SDL2 window.

Run:
    python examples/gui_obj.py

Load a custom model:
    python examples/gui_obj.py --model path/to/model.obj

Headless:
    SDL_VIDEODRIVER=dummy python examples/gui_obj.py --frames 1
"""

import argparse
import time
from pathlib import Path

import numpy as np

from LiquidRed import Mesh
from LiquidRed.camera import Camera, FlyController
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window


EXAMPLE_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model", type=Path,
    default=EXAMPLE_DIR / "assets" / "gem.obj",
    help="Path to the OBJ model to render."
)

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


# Load geometry from the OBJ file.
mesh = Mesh.from_obj(str(args.model))

print(f"Loaded model: {args.model}")
print(f"Vertices: {len(mesh.vertices)}")
print(f"Triangles: {len(mesh.faces)}")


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

        # Render the loaded OBJ model.
        renderer.draw_mesh(
            mesh,
            position=(0, 0, 4)
        )

        win.present()
        win.tick()

        frame_count += 1

        if args.frames is not None and frame_count >= args.frames:

            # Pillow is only required for exporting images.
            from PIL import Image

            output_path = EXAMPLE_DIR / "obj_render.png"

            frame = win.to_rgb()
            Image.fromarray(frame).save(output_path)

            print(f"Frame saved to: {output_path}")

            break

finally:

    win.close()
