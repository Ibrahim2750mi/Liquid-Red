# Liquid-Red

Liquid-Red is a Python 3D rasterizer with an SDL2 graphical window and an optional ASCII terminal renderer. It uses perspective projection, barycentric rasterization, a z-buffer, and Lambert shading.

## Install

```bash
python -m pip install LiquidRed
```

This installs everything: the SDL2 window (PySDL2, with SDL2 itself bundled, so there is nothing else to install) and numba, which compiles the triangle drawing and spreads it over all your CPU cores (set `NUMBA_NUM_THREADS` to use fewer). The first run takes a few seconds longer while numba compiles; later runs reuse the compiled code.

## GUI quick start

```python
import time

import numpy as np

from LiquidRed.camera import Camera, FlyController
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window

camera = Camera(position=(0, 0, -6), fov=75)
controller = FlyController(camera)
previous_time = time.perf_counter()
renderer = Renderer(camera, np.array([0, 0, -1]), 64, 32)
window = Window(renderer)

try:
    while window.poll():
        current_time = time.perf_counter()
        dt = current_time - previous_time
        previous_time = current_time
        controller.update(window.pressed, dt)
        renderer.clear_grid()
        renderer.draw_plane_xz(-4, 4, 0, 20, 2)
        window.present()
        window.tick()
finally:
    window.close()
```

The full GUI corridor example is in [`examples/gui_corridor.py`](https://github.com/Ibrahim2750mi/Liquid-Red/blob/release/examples/gui_corridor.py).

## Example games

[`examples/games`](https://github.com/Ibrahim2750mi/Liquid-Red/tree/release/examples/games) has four small games made with low-poly models from [Kenney](https://kenney.nl)'s 3D kits (CC0): an arcade space shooter, a kart race, a dungeon crawler and a shooting gallery. From a clone of the repository:

```bash
python examples/games/kart_dash.py
```

![Star Lane, Kart Dash, Cave Crawler and Target Range](https://raw.githubusercontent.com/Ibrahim2750mi/Liquid-Red/release/docs/img/example_games.png)

## Terminal option

The same renderer can print its character grid in the terminal. Importing `LiquidRed.events` starts the keyboard listener used by this example:

```python
import time

import numpy as np

from LiquidRed.camera import Camera, FlyController
from LiquidRed.events import pressed
from LiquidRed.grid import Renderer

camera = Camera(position=(0, 0, -6), fov=75)
controller = FlyController(camera)
previous_time = time.perf_counter()
renderer = Renderer(camera, np.array([0, 0, -1]), 64, 32)

while True:
    current_time = time.perf_counter()
    dt = current_time - previous_time
    previous_time = current_time
    controller.update(pressed, dt)
    renderer.clear_grid()
    renderer.draw_plane_xz(-4, 4, 0, 20, 2)
    renderer.show_grid()
    time.sleep(1 / 60)
```

## Features

- SDL2 GUI window with keyboard input, resizable display, and red or grayscale palettes
- Optional ASCII terminal output and `pynput` keyboard input
- Perspective projection with configurable horizontal FOV
- Z-buffer, barycentric triangle rasterization, and Lambert shading
- Camera yaw, pitch, and jump controls, plus a follow camera
- Mouse input, with just-pressed and just-released keys and buttons
- Plane helpers, cube geometry, meshes, and OBJ loading with material and texture colours (works with Kenney kits)
- Transforms, billboards, blob shadows, fog, and particles
- 2D collision (circles and boxes) and raycasting for mouse picking

For API documentation and more examples, see the [docs](https://liquidred.readthedocs.io/en/latest/). Changes between versions are in the [changelog](https://github.com/Ibrahim2750mi/Liquid-Red/blob/release/CHANGELOG.md).
