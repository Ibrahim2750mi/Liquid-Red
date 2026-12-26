"""Linear and exponential distance fog."""

from math import isfinite
from numbers import Real

import numpy as np


class Fog:
    """Blend scene colors toward a fog color based on camera-space depth.

    Parameters
    ----------
    color : tuple of int
        Fog RGB color.
    near : float, optional
        Distance at which linear fog begins.
    far : float, optional
        Distance at which linear fog reaches full strength.
    density : float, optional
        Exponential fog density. When supplied, exponential fog is used.
    """

    def __init__(self, color, near=10.0, far=100.0, density=None):
        if (
            not isinstance(color, (tuple, list, np.ndarray))
            or len(color) != 3
            or any(
                isinstance(channel, (bool, np.bool_))
                or not isinstance(channel, Real)
                or not isfinite(float(channel))
                or not 0 <= channel <= 255
                for channel in color
            )
        ):
            raise ValueError("color must contain three RGB values between 0 and 255")

        self.color = np.asarray(color, dtype=np.uint8)

        if density is not None:
            if (
                isinstance(density, (bool, np.bool_))
                or not isinstance(density, Real)
                or not isfinite(float(density))
                or density < 0
            ):
                raise ValueError("density must be a finite non-negative number")
            self.density = float(density)
            self.near = None
            self.far = None
        else:
            if (
                isinstance(near, (bool, np.bool_))
                or not isinstance(near, Real)
                or not isfinite(float(near))
                or near < 0
            ):
                raise ValueError("near must be a finite non-negative number")

            if (
                isinstance(far, (bool, np.bool_))
                or not isinstance(far, Real)
                or not isfinite(float(far))
                or far <= near
            ):
                raise ValueError("far must be finite and greater than near")

            self.near = float(near)
            self.far = float(far)
            self.density = None

    def factor(self, depth):
        """Return the fog amount for each camera-space depth."""
        depth = np.asarray(depth, dtype=float)

        if self.density is not None:
            return 1.0 - np.exp(-self.density * np.maximum(depth, 0.0))

        return np.clip(
            (depth - self.near) / (self.far - self.near),
            0.0,
            1.0,
        )
