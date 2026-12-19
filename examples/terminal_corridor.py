"""ASCII corridor example. Run with: python examples/terminal_corridor.py"""
import time

import numpy as np

from LiquidRed.camera import Camera, FlyController
from LiquidRed.events import pressed
from LiquidRed.grid import Renderer

camera = Camera(position=(0, 0, -6), fov=75)
controller = FlyController(camera)
renderer = Renderer(camera, np.array([0, 0, -1]), 64, 32)
half_width, half_height = 4, 3

previous_time = time.perf_counter()

while True:
    current_time = time.perf_counter()
    dt = current_time - previous_time
    previous_time = current_time
    controller.update(pressed, dt)
    renderer.clear_grid()

    renderer.draw_plane_xz(-half_width, half_width, 0, 30, half_height)
    renderer.draw_plane_xz(-half_width, half_width, 0, 30, -half_height)
    renderer.draw_plane_yz(-half_height, half_height, 0, 30, -half_width)
    renderer.draw_plane_yz(-half_height, half_height, 0, 30, half_width)

    renderer.show_grid()
    time.sleep(1 / 60)
