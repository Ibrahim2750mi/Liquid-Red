"""
SDL2 window backend for LiquidRed.

Replaces the two terminal-bound pieces of the engine:

- output: ``Renderer.show_grid()`` prints ASCII, ``Window.present()`` draws the same grid as pixels
- input:  ``LiquidRed.events`` uses a global pynput listener, ``Window.pressed`` is filled from window events

Requires the optional extra: ``pip install LiquidRed[gui]``.
"""
import ctypes
import time

import numpy as np

try:
    import sdl2
except ImportError as exc:  # pragma: no cover
    raise ImportError("LiquidRed.gui needs PySDL2: pip install 'LiquidRed[gui]'") from exc

#: Characters the renderer can write, darkest to brightest (" " is an empty cell).
#: ``".:-=+*#%@"`` is the ramp used by :func:`LiquidRed.geometry.get_lambert_char`.
RAMP = " .:-=+*#%@"


def _gray(t):
    return 255 * t, 255 * t, 255 * t


def _red(t):
    return 255 * t, 70 * t**2, 50 * t**2


#: Palette name -> function mapping brightness ``t`` in [0, 1] to an (r, g, b) tuple.
PALETTES = {"red": _red, "gray": _gray}

_KEYMAP = {
    sdl2.SDLK_w: "w",
    sdl2.SDLK_a: "a",
    sdl2.SDLK_s: "s",
    sdl2.SDLK_d: "d",
    sdl2.SDLK_j: "j",
    sdl2.SDLK_SPACE: "j",
    sdl2.SDLK_COMMA: ",",
    sdl2.SDLK_PERIOD: ".",
    sdl2.SDLK_LEFT: "left",
    sdl2.SDLK_RIGHT: "right",
    sdl2.SDLK_UP: "up",
    sdl2.SDLK_DOWN: "down",
}


def make_lut(palette="red"):
    """
    Build a lookup table from character code point to RGB.

    Parameters
    ----------
    palette : str or callable
        A key of :data:`PALETTES`, or a function ``t -> (r, g, b)`` with ``t`` in [0, 1].

    Returns
    -------
    np.ndarray
        ``(128, 3)`` uint8 array indexed by ``ord(char)``. Empty cells stay black.
    """
    fn = PALETTES[palette] if isinstance(palette, str) else palette
    lut = np.zeros((128, 3), dtype=np.uint8)
    for i, ch in enumerate(RAMP[1:]):
        t = 0.18 + 0.82 * i / (len(RAMP) - 2)  # darkest lit char is dim, not black
        lut[ord(ch)] = [int(c) for c in fn(t)]
    return lut


class Window:
    """
    SDL2 window that displays a :class:`~LiquidRed.grid.Renderer`.

    Parameters
    ----------
    renderer : Renderer
        Renderer whose ``grid`` is displayed.
    title : str, optional
        Window title.
    scale : int, optional
        Window pixels per grid cell. ``0`` picks a size that gives roughly a 768px wide window.
    palette : str or callable, optional
        See :func:`make_lut`.
    fps : int, optional
        Frame cap used by :meth:`tick`.

    Attributes
    ----------
    pressed : set[str]
        Currently held keys, in the format ``Camera.update`` expects
        (``"w"``, ``"a"``, ``"s"``, ``"d"``, ``","``, ``"."``, ``"j"``, plus
        ``"left"``, ``"right"``, ``"up"``, ``"down"``).

    Examples
    --------
    >>> win = Window(renderer)
    >>> while win.poll():
    ...     camera.update(win.pressed, time.time())
    ...     renderer.clear_grid()
    ...     renderer.draw_plane_xz(-4, 4, 0, 20, 2)
    ...     win.present()
    ...     win.tick()
    >>> win.close()
    """

    def __init__(self, renderer, title="LiquidRed", scale=0, palette="red", fps=60):
        self.renderer = renderer
        self.pressed = set()
        self.just_pressed_keys = set()
        self.just_released_keys = set()
        self.keymap = _KEYMAP.copy()
        self.lut = make_lut(palette)
        self._frame_time = 1.0 / fps
        self._t0 = time.perf_counter()

        w, h = renderer.canvas_width, renderer.canvas_height
        scale = scale or max(1, 768 // w)

        if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO) != 0:
            raise RuntimeError(sdl2.SDL_GetError().decode())
        sdl2.SDL_SetHint(sdl2.SDL_HINT_RENDER_SCALE_QUALITY, b"0")  # nearest-neighbour upscale

        self._win = sdl2.SDL_CreateWindow(
            title.encode(),
            sdl2.SDL_WINDOWPOS_CENTERED,
            sdl2.SDL_WINDOWPOS_CENTERED,
            w * scale,
            h * scale,
            sdl2.SDL_WINDOW_SHOWN | sdl2.SDL_WINDOW_RESIZABLE,
        )
        self._ren = sdl2.SDL_CreateRenderer(
            self._win, -1, sdl2.SDL_RENDERER_ACCELERATED | sdl2.SDL_RENDERER_PRESENTVSYNC
        ) or sdl2.SDL_CreateRenderer(self._win, -1, sdl2.SDL_RENDERER_SOFTWARE)
        sdl2.SDL_RenderSetLogicalSize(self._ren, w, h)  # keeps aspect ratio when resized
        self._tex = sdl2.SDL_CreateTexture(
            self._ren, sdl2.SDL_PIXELFORMAT_RGB24, sdl2.SDL_TEXTUREACCESS_STREAMING, w, h
        )
        self._event = sdl2.SDL_Event()

    def poll(self):
        """
        Process window events and update :attr:`pressed`.

        Returns
        -------
        bool
            ``False`` once the window was closed or Esc was pressed.
        """
        running = True
        previous = self.pressed.copy()
        ev = self._event

        while sdl2.SDL_PollEvent(ctypes.byref(ev)):
            if ev.type == sdl2.SDL_QUIT:
                running = False
            elif ev.type == sdl2.SDL_KEYDOWN:
                if ev.key.keysym.sym == sdl2.SDLK_ESCAPE:
                    running = False
                key = self.keymap.get(ev.key.keysym.sym)
                if key:
                    self.pressed.add(key)
            elif ev.type == sdl2.SDL_KEYUP:
                self.pressed.discard(self.keymap.get(ev.key.keysym.sym))
            elif ev.type == sdl2.SDL_WINDOWEVENT and ev.window.event == sdl2.SDL_WINDOWEVENT_FOCUS_LOST:
                self.pressed.clear()  # no stuck keys after alt-tab
        
        self.just_pressed_keys = self.pressed - previous
        self.just_released_keys = previous - self.pressed        
        return running
    
    def held(self, key):
        """Return True if the key is currently held."""
        return key in self.pressed


    def just_pressed(self, key):
        """Return True if the key was pressed during the current frame."""
        return key in self.just_pressed_keys


    def just_released(self, key):
        """Return True if the key was released during the current frame."""
        return key in self.just_released_keys


    def bind(self, keycode, name):
        """Bind an SDL keycode to a public key name."""
        self.keymap[keycode] = name


    def unbind(self, keycode):
        """Remove an SDL key binding."""
        self.keymap.pop(keycode, None)
    
    def to_rgb(self):
        """
        Combine visible RGB pixels with the window palette for character draws.

        Returns
        -------
        np.ndarray
            ``(height, width, 3)`` uint8 array.
        """
        color = getattr(self.renderer, "color", None)
        mask = getattr(self.renderer, "color_mask", None)
        if color is not None and (mask is None or mask.all()):
            return color.copy()

        # '<U1' stores one uint32 code point per cell, so a view gives the ordinals without a copy
        codes = self.renderer.grid.view(np.uint32)
        if color is None:
            return self.lut[np.minimum(codes, 127)]

        rgb = color.copy()
        palette = ~mask
        if not self.lut[ord(" ")].any():
            palette &= codes != ord(" ")
        rgb[palette] = self.lut[np.minimum(codes[palette], 127)]
        return rgb

    def present(self):
        """
        Draw the current grid to the window. GUI replacement for ``Renderer.show_grid``.
        """
        rgb = self.to_rgb()
        sdl2.SDL_UpdateTexture(self._tex, None, rgb.ctypes.data_as(ctypes.c_void_p), rgb.shape[1] * 3)
        sdl2.SDL_RenderClear(self._ren)
        sdl2.SDL_RenderCopy(self._ren, self._tex, None, None)
        sdl2.SDL_RenderPresent(self._ren)

    def tick(self):
        """
        Sleep so the loop runs at no more than `fps`.
        `FlyController.update` moves a fixed amount per call, so this also sets movement speed.
        Returns the elapsed frame time in seconds.
        """
        spare = self._frame_time - (time.perf_counter() - self._t0)
        if spare > 0:
            sdl2.SDL_Delay(int(spare * 1000))

        current_time = time.perf_counter()
        dt = current_time - self._t0
        self._t0 = current_time

        return dt

    def close(self):
        """
        Destroy the window and shut SDL down.
        """
        sdl2.SDL_DestroyTexture(self._tex)
        sdl2.SDL_DestroyRenderer(self._ren)
        sdl2.SDL_DestroyWindow(self._win)
        sdl2.SDL_Quit()


class GameLoop:
    """
    Manage fixed-timestep updates for a game.

    The game simulation always advances by a fixed amount of time,
    regardless of the rendering frame rate. Any unusually long frame
    is clamped to ``max_frame_time`` to avoid excessive updates.

    Parameters
    ----------
    window : Window
        Window used to poll events and measure frame time.
    step : float, optional
        Fixed simulation timestep in seconds. Defaults to 1/60.
    max_frame_time : float, optional
        Maximum frame time processed per rendered frame. Defaults to 0.1.

    Yields
    ------
    tuple
        ``(updates, step, alpha)`` where:

        - ``updates`` is the number of fixed updates to perform.
        - ``step`` is the fixed timestep in seconds.
        - ``alpha`` is the interpolation fraction between 0 and 1.

    Examples
    --------
    >>> loop = GameLoop(window, step=1 / 60)
    >>> for updates, dt, alpha in loop:
    ...     for _ in range(updates):
    ...         world.update(dt)
    ...     world.render(alpha)
    """

    def __init__(self, window, step=1 / 60, max_frame_time=0.1):
        if step <= 0:
            raise ValueError("step must be greater than zero")
        if max_frame_time <= 0:
            raise ValueError("max_frame_time must be greater than zero")
        self.window = window
        self.step = step
        self.max_frame_time = max_frame_time
        self.accumulator = 0.0
        self.alpha = 0.0

    def __iter__(self):
        return self

    def __next__(self):
        if not self.window.poll():
            raise StopIteration

        frame_time = self.window.tick()
        frame_time = min(frame_time, self.max_frame_time)

        self.accumulator += frame_time

        epsilon = self.step * 1e-9
        updates = int((self.accumulator + epsilon) / self.step)

        self.accumulator = max(0.0, self.accumulator - updates * self.step)

        self.alpha = self.accumulator / self.step

        return updates, self.step, self.alpha
