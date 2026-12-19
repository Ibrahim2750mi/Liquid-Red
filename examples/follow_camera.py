"""Follow camera example. Run: python examples/follow_camera.py"""

import time

import numpy as np

from LiquidRed.camera import Camera, FollowCamera
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window
from LiquidRed.objects import Cube

W, H = 128, 64

camera = Camera(position=(0, 3.5, -6), fov=65)
follow_camera = FollowCamera(camera)

light = np.array([0.5, -0.7, -1.0])
light /= np.linalg.norm(light)

renderer = Renderer(camera, light, W, H)

cube = Cube(size=2, cx=0, cy=1, cz=8)

target_x = 0.0
target_z = 8.0
target_heading = 0.0

speed = 5.0
turn_rate = 1.8

win = Window(renderer, palette="red", fps=60)

previous_time = time.perf_counter()

while win.poll():
    current_time = time.perf_counter()
    dt = current_time - previous_time
    previous_time = current_time

    old_position = np.array([target_x, 1.0, target_z])

    if "left" in win.pressed:
        target_heading -= turn_rate * dt

    if "right" in win.pressed:
        target_heading += turn_rate * dt

    if "up" in win.pressed:
        target_x += speed * np.sin(target_heading) * dt
        target_z += speed * np.cos(target_heading) * dt

    if "down" in win.pressed:
        target_x -= speed * np.sin(target_heading) * dt
        target_z -= speed * np.cos(target_heading) * dt

    new_position = np.array([target_x, 1.0, target_z])
    movement = new_position - old_position

    if np.any(movement):
        old_vertices = cube.vertices

        new_vertices = [
            type(vertex)(
                vertex.x + movement[0],
                vertex.y + movement[1],
                vertex.z + movement[2],
            )
            for vertex in old_vertices
        ]

        vertex_map = dict(zip(old_vertices, new_vertices, strict=True))

        cube.vertices = new_vertices
        cube.faces = [
            tuple(vertex_map[vertex] for vertex in face)
            for face in cube.faces
        ]

        cube.min_x += movement[0]
        cube.max_x += movement[0]
        cube.min_y += movement[1]
        cube.max_y += movement[1]
        cube.min_z += movement[2]
        cube.max_z += movement[2]

    follow_camera.update(
        new_position,
        target_heading,
        dt,
    )

    renderer.clear_grid()

    renderer.draw_plane_xz(
        -20, 20, -20, 40,
        y=0,
        char=".",
    )

    for face in cube.faces:
        v0, v1, v2, v3 = face
        renderer.draw_plane(v0, v1, v2, v3)

    for i, j in cube.edges:
        renderer.draw_line(
            cube.vertices[i],
            cube.vertices[j],
            char="@",
        )

    win.present()
    win.tick()

win.close()
