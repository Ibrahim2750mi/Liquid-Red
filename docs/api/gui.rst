GUI (SDL2)
==========

Uses PySDL2, which is installed with LiquidRed.

.. automodule:: LiquidRed.gui
   :members:
   :undoc-members:
   :show-inheritance:

Fixed Timestep Game Loop
------------------------

``GameLoop`` provides a fixed-timestep update system that keeps game
simulation independent of rendering frame rate.

Instead of updating the game by a variable amount of time each frame,
the loop accumulates elapsed time and determines how many fixed updates
are required.

For example:

.. code-block:: python

   loop = GameLoop(window, step=1 / 60)

   for updates, dt, alpha in loop:
       for _ in range(updates):
           world.update(dt)

       world.render(alpha)

The ``alpha`` value can be used to interpolate between the previous
and current simulation states when rendering. This produces smoother
visual movement when the rendering frame rate differs from the
simulation update rate.

Long frames are clamped using ``max_frame_time`` to prevent excessive
updates after a temporary stall.