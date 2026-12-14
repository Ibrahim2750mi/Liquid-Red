"""Load a CC0 OBJ model with Mesh.from_obj. Run with: python examples/load_obj.py"""
from pathlib import Path

import numpy as np

from LiquidRed import Mesh

asset_path = Path(__file__).resolve().parent / "assets" / "gem.obj"
mesh = Mesh.from_obj(asset_path)

centres = mesh.vertices[mesh.faces].mean(axis=1) - mesh.vertices.mean(axis=0)
outward = np.all(np.einsum("ij,ij->i", mesh.face_normals, centres) > 0)

print(f"Loaded {asset_path.name}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
print(f"All face normals point outward: {outward}")
assert outward
