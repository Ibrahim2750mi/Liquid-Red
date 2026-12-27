"""
Shared helpers for the example games: loading Kenney models, merging static scenery, and HUD text.

The models in ``assets/`` come from Kenney's 3D kits (https://kenney.nl), released under
CC0 1.0 (public domain). Each kit folder keeps Kenney's License.txt.
"""

import os
from functools import cache

import numpy as np

from LiquidRed import Mesh, Transform

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


@cache
def model(kit, name, scale=1.0):
    """Load ``assets/<kit>/<name>.obj`` once, with its material and texture colours."""
    return Mesh.from_obj(os.path.join(ASSETS, kit, f"{name}.obj"), scale=scale)


def merge(parts):
    """
    Merge several placed meshes into one, so static scenery is drawn in one call.

    Parameters
    ----------
    parts : iterable of (Mesh, Transform)
        Each mesh and where it goes in the world.

    Returns
    -------
    Mesh
        One mesh with every part's faces and per-face colours.
    """
    vertices, faces, colors = [], [], []
    offset = 0
    for mesh, transform in parts:
        vertices.append(transform.to_world(mesh.vertices))
        faces.append(mesh.faces + offset)
        offset += len(mesh.vertices)
        face_colors = mesh.colors if mesh.colors is not None else np.array((200, 200, 200), dtype=np.uint8)
        colors.append(np.broadcast_to(face_colors, (len(mesh.faces), 3)))
    if not vertices:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    return Mesh(np.concatenate(vertices), np.concatenate(faces), colors=np.concatenate(colors))


def place(x, y, z, yaw=0.0, scale=1.0):
    """Shorthand for a :class:`Transform` at ``(x, y, z)`` turned by ``yaw`` radians."""
    return Transform(position=(x, y, z), rotation=(yaw, 0.0, 0.0), scale=scale)


def bounds(mesh):
    """Return the ``(min, max)`` corners of a mesh's vertices."""
    return mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)


def banner(renderer, lines, color=(255, 255, 255), scale=2):
    """Draw centred lines of text in the middle of the screen, for title and game-over screens."""
    height = len(lines) * 7 * scale
    y = renderer.canvas_height // 2 - height // 2
    for line in lines:
        renderer.draw_text(renderer.canvas_width // 2, y, line, color, scale=scale, shadow=(0, 0, 0), anchor="center")
        y += 7 * scale


class FakeInput:
    """
    Stand-in for :class:`LiquidRed.gui.Window` input, for tests and demo recordings.

    Set ``held`` to the keys to hold this frame and ``taps`` to the keys pressed this frame.
    """

    class _Mouse:
        def __init__(self):
            self.delta = (0, 0)
            self.buttons = set()
            self.clicks = set()

        def held(self, button):
            return button in self.buttons

        def just_pressed(self, button):
            return button in self.clicks

    def __init__(self):
        self.pressed = set()
        self.taps = set()
        self.mouse = self._Mouse()

    def held(self, key):
        return key in self.pressed

    def just_pressed(self, key):
        return key in self.taps
