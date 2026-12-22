from importlib import import_module

from .camera import Camera
from . import geometry
from .grid import Renderer
from .mesh import Mesh as Mesh
from .objects import Cube, Edge, Object
from .light import Light
from .particles import ParticleEmitter as ParticleEmitter
from .transform import Transform


def __getattr__(name):
    # ``LiquidRed.events`` starts a global pynput keyboard listener when imported, which GUI
    # users (LiquidRed.gui) don't want. Load it on first access instead of at package import.
    # ``from LiquidRed.events import pressed`` is unaffected.
    if name == "events":
        return import_module(".events", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
