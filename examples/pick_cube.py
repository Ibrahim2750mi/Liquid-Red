"""Click to highlight a cube using Camera.screen_ray and raycast.

Run: pip install 'LiquidRed[gui]' && python examples/pick_cube.py
"""
import numpy as np

from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window
from LiquidRed.objects import Cube
from LiquidRed.raycast import Box, raycast

W, H = 128, 64

camera = Camera(position=(0, 0, -6), fov=65)
light = np.array([0.5, -0.7, -1.0])
light /= np.linalg.norm(light)
renderer = Renderer(camera, light, W, H)

# Each cube is picked with a Box of the same size: half extents of 1 for a 2-unit cube.
cubes = [
    (Cube(size=2, cx=-3.0, cy=0.0, cz=6.0), Box((-3.0, 0.0, 6.0), (1.0, 1.0, 1.0))),
    (Cube(size=2, cx=0.0, cy=0.0, cz=8.0), Box((0.0, 0.0, 8.0), (1.0, 1.0, 1.0))),
    (Cube(size=2, cx=3.0, cy=0.0, cz=6.0), Box((3.0, 0.0, 6.0), (1.0, 1.0, 1.0))),
]
shapes = [box for _, box in cubes]
selected = None

win = Window(renderer, title="LiquidRed - Click to Pick Cube", palette="red", fps=60)

while win.poll():
    if win.mouse.just_pressed("left") and win.mouse.position is not None:
        mx, my = win.mouse.position
        ray = camera.screen_ray(mx, my, W, H)
        hit = raycast(ray.origin, ray.direction, shapes)
        selected = hit.shape if hit is not None else None

    renderer.clear_grid()
    for cube, box in cubes:
        is_selected = box is selected
        for v0, v1, v2, v3 in cube.faces:
            renderer.draw_plane(v0, v1, v2, v3)
        edge_char = "#" if is_selected else "@"
        for i, j in cube.edges:
            renderer.draw_line(cube.vertices[i], cube.vertices[j], char=edge_char)

    win.present()
    win.tick()

win.close()
