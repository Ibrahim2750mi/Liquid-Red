from importlib import import_module

from . import geometry as geometry
from .camera import Camera as Camera
from .camera import FlyController as FlyController
from .camera import FollowCamera as FollowCamera
from .fog import Fog as Fog
from .grid import Renderer as Renderer
from .light import Light as Light
from .mesh import Mesh as Mesh
from .objects import Cube as Cube
from .objects import Edge as Edge
from .objects import Object as Object
from .particles import ParticleEmitter as ParticleEmitter
from .transform import Transform as Transform


def __getattr__(name):
    # ``LiquidRed.events`` starts a global pynput keyboard listener when imported, which GUI
    # users (LiquidRed.gui) don't want. Load it on first access instead of at package import.
    # ``from LiquidRed.events import pressed`` is unaffected.
    if name == "events":
        return import_module(".events", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
