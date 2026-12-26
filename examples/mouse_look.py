"""Mouse-look camera in an SDL2 window. Run: pip install 'LiquidRed[gui]' && python examples/mouse_look.py"""
import numpy as np

from LiquidRed.camera import Camera, FlyController
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window
from LiquidRed.objects import Cube

W, H = 128, 64
SENSITIVITY = 0.005

camera = Camera(position=(0, 0, -6), fov=65)
controller = FlyController(camera)
light = np.array([0.5, -0.7, -1.0])
light /= np.linalg.norm(light)
renderer = Renderer(camera, light, W, H)

cube = Cube(size=2, cx=0, cy=1, cz=8)
HW, HH = 4, 3

win = Window(renderer, title="LiquidRed - Mouse Look", palette="red", fps=60)
win.set_relative_mouse(True)

dt = 0.0
while win.poll():
    controller.update(win.pressed, dt)
    dx, dy = win.mouse.delta
    camera.yaw_angle += dx * SENSITIVITY
    camera.pitch_angle = float(np.clip(camera.pitch_angle + dy * SENSITIVITY, -1.4, 1.4))

    renderer.clear_grid()
    renderer.draw_plane_xz(-HW, HW, 0, 30, HH)
    renderer.draw_plane_xz(-HW, HW, 0, 30, -HH)
    renderer.draw_plane_yz(-HH, HH, 0, 30, -HW)
    renderer.draw_plane_yz(-HH, HH, 0, 30, HW)
    renderer.draw_plane_xy(-HW, HW, -HH, HH, 30)
    for v0, v1, v2, v3 in cube.faces:
        renderer.draw_plane(v0, v1, v2, v3)
    for i, j in cube.edges:
        renderer.draw_line(cube.vertices[i], cube.vertices[j], char="@")

    win.present()
    dt = win.tick()

win.close()
