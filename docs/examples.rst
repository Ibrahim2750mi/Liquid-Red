Examples
========

GUI Corridor
------------

Install ``LiquidRed[gui]`` to run the SDL2 example. It draws a corridor and a cube, and uses the window keyboard controls:

.. literalinclude:: ../examples/gui_corridor.py
   :language: python

.. _terminal-example:

Terminal Corridor
-----------------

Install ``LiquidRed`` to run the ASCII terminal version. It uses ``pynput`` for keyboard input:

.. literalinclude:: ../examples/terminal_corridor.py
   :language: python

Cube Geometry
-------------

The cube exposes vertices, edges, and faces so it can be rendered in either mode:

.. code-block:: python

   from LiquidRed.objects import Cube

   cube = Cube(size=2, cx=0, cy=0, cz=5)

   for v0, v1, v2, v3 in cube.faces:
       renderer.draw_plane(v0, v1, v2, v3)

   for i, j in cube.edges:
       renderer.draw_line(cube.vertices[i], cube.vertices[j])

Full Color
----------

Pass ``color=(r, g, b)`` to write directly to ``Renderer.color`` (``uint8`` array
of shape ``(H, W, 3)``) instead of mapping characters through ``Window.lut``:

.. code-block:: python

   import numpy as np
   from LiquidRed.camera import Camera
   from LiquidRed.geometry import Point3d
   from LiquidRed.grid import Renderer

   renderer = Renderer(Camera(position=(0, 0, -5), fov=75), np.array([0.0, 0.0, -1.0]), 192, 108)
   renderer.clear_grid(background=(20, 18, 58))
   renderer.draw_triangle(
       Point3d(-1, -1, 5), Point3d(1, -1, 5), Point3d(0, 1, 5),
       color=(220, 30, 40),
   )
   renderer.draw_plane_xz(-4, 4, 2, 10, 2, color=(80, 86, 96))

The ``color`` buffer uses ``H * W * 3`` bytes of memory (62,208 bytes at
192x108) and adds one vectorized masked assignment per primitive when
``color`` is given. A boolean mask uses one extra byte per pixel to
distinguish RGB draws (including black) from character draws. In a window,
the closest visible draw determines whether the pixel uses RGB or the
character palette. HUD shapes draw over both.

HUD minimap
-----------

Run ``python examples/gui_hud.py`` to see a green dot follow a track with
a blinking gold checkpoint. Draw the minimap after the 3D scene each frame.
The track sets the scale for both axes, so moving a marker leaves the map
in place. Repeat the first point to close the track.

.. code-block:: python

   route = [(0, 0), (12, 0), (12, 4), (0, 4), (0, 0)]
   markers = [(3, 0, (57, 226, 158)), (12, 4, (255, 193, 71), True)]
   renderer.draw_panel(4, 4, 48, 24, (14, 23, 40))
   renderer.draw_minimap(route, 5, 5, 46, 22, markers)

Each marker contains world x, world z, an RGB color and an optional blink
flag. A blinking dot alternates between visible and hidden every half second.

Rendering without a window
--------------------------

``Renderer.to_image()`` copies the RGB buffer into a NumPy ``uint8`` array
with shape ``(height, width, 3)``. Use ``color=`` to give geometry an RGB
value. A character-only draw gets its display color from the window's
palette, which is separate from the RGB buffer. Clearing the next frame
leaves a captured image unchanged.

``Renderer.save_image(path)`` saves that buffer as a PNG, and
``LiquidRed.image.save_png(path, rgb)`` saves any ``(height, width, 3)``
array, such as ``Window.to_rgb()``. Neither needs extra packages, SDL or a
display. From a checkout, install the engine, then save a shaded cube and a
bar to ``frame.png`` in the current directory:

.. code-block:: console

   python -m pip install -e .
   python examples/headless.py

.. literalinclude:: ../examples/headless.py
   :language: python

Terminal colors
---------------

``renderer.show_grid()`` prints the original character grid.
``renderer.show_grid(color=True)`` maps RGB pixels to ASCII glyphs using
brightness ``0.2126 R + 0.7152 G + 0.0722 B``. It uses 24-bit foreground
colors in interactive terminals that advertise ``COLORTERM=truecolor``,
``COLORTERM=24bit``, a ``-direct`` terminal type or Windows Terminal.
Redirecting output, setting ``NO_COLOR=1`` or using a terminal without
truecolor support keeps the brightness glyphs in monochrome.
