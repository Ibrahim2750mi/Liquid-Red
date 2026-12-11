import numpy as np


class Light:
    """
    Directional light source with ambient term and color.

    Parameters
    ----------
    direction : array_like of float
        3D direction vector pointing toward/along the light. Automatically
        normalized to unit length on assignment.
    color : array_like of float, optional
        RGB light color with channels in ``[0, 1]``. Defaults to ``(1, 1, 1)``.
    ambient : float, optional
        Ambient light intensity in ``[0, 1]``. Defaults to ``0.25``.
    """

    def __init__(self, direction, color=(1, 1, 1), ambient=0.25):
        self.direction = direction
        self.color = color
        self.ambient = ambient

    @property
    def direction(self):
        """np.ndarray: Unit 3D direction vector."""
        return self._direction

    @direction.setter
    def direction(self, value):
        arr = np.asarray(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError(f"direction must be a 3-element vector, got shape {arr.shape}")
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            raise ValueError("direction cannot be a zero vector")
        self._direction = arr / norm

    @property
    def color(self):
        """np.ndarray: RGB color with each channel in ``[0, 1]``."""
        return self._color

    @color.setter
    def color(self, value):
        arr = np.asarray(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError(f"color must be a 3-element RGB sequence, got shape {arr.shape}")
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError(f"color channels must be in [0, 1], got {arr.tolist()}")
        self._color = arr

    @property
    def ambient(self):
        """float: Ambient intensity in ``[0, 1]``."""
        return self._ambient

    @ambient.setter
    def ambient(self, value):
        val = float(value)
        if val < 0.0 or val > 1.0:
            raise ValueError(f"ambient must be in [0, 1], got {value!r}")
        self._ambient = val

    def __repr__(self):
        return (
            f"Light(direction={self._direction.tolist()!r}, "
            f"color={self._color.tolist()!r}, ambient={self._ambient!r})"
        )
