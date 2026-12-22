import numpy as np


def _vec3(value, name):
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have 3 elements, got shape {arr.shape}")
    return arr


def _validate_scale(value):
    if np.ndim(value) == 0:
        s = float(value)
        if s == 0.0:
            raise ValueError("scale must be non-zero")
        return np.array([s, s, s], dtype=np.float64)
    arr = _vec3(value, "scale")
    if np.any(arr == 0.0):
        raise ValueError("scale components must be non-zero")
    return arr


def rotation_y(angle):
    """Return the 3x3 object-to-world yaw rotation matrix around the Y axis.

    Maps forward ``(0, 0, 1)`` to ``(sin(angle), 0, cos(angle))``.
    Its transpose ``rotation_y(angle).T`` matches :meth:`Camera.yaw`.
    """
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def rotation_x(angle):
    """Return the 3x3 object-to-world pitch rotation matrix around the X axis.

    Maps forward ``(0, 0, 1)`` to ``(0, sin(angle), cos(angle))``.
    Its transpose ``rotation_x(angle).T`` matches :meth:`Camera.pitch`.
    """
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, s],
            [0.0, -s, c],
        ],
        dtype=np.float64,
    )


def rotation_z(angle):
    """Return the 3x3 object-to-world roll rotation matrix around the Z axis."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def rotation_matrix(yaw=0.0, pitch=0.0, roll=0.0):
    """Return the 3x3 object-to-world rotation matrix ``R_y(yaw) @ R_x(pitch) @ R_z(roll)``."""
    return rotation_y(yaw) @ rotation_x(pitch) @ rotation_z(roll)


def translation_matrix(position):
    """Return a 4x4 homogeneous translation matrix for ``(x, y, z)``."""
    x, y, z = _vec3(position, "position")
    mat = np.eye(4, dtype=np.float64)
    mat[0, 3] = x
    mat[1, 3] = y
    mat[2, 3] = z
    return mat


def scale_matrix(scale):
    """Return a 4x4 homogeneous scale matrix for a uniform scalar or ``(sx, sy, sz)``."""
    sx, sy, sz = _validate_scale(scale)
    return np.diag([sx, sy, sz, 1.0]).astype(np.float64)


def compose_rigid(rotation_3x3, translation):
    """Build a 4x4 rigid transform matrix ``[R | t]`` from a 3x3 rotation and 3-vector."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rotation_3x3, dtype=np.float64)
    mat[:3, 3] = _vec3(translation, "translation")
    return mat


def invert_rigid(matrix):
    """Invert a 4x4 rigid transform ``[R | t]`` analytically as ``[R^T | -R^T t]``.

    Does not perform general matrix inversion.
    """
    m = np.asarray(matrix, dtype=np.float64)
    r_t = m[:3, :3].T
    t = m[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_t
    out[:3, 3] = -(r_t @ t)
    return out


def normal_matrix(matrix):
    """Return the 3x3 matrix for transforming surface normals under ``matrix``.

    For pure rotations and uniform scales this equals the upper-left 3x3 (up to
    normalization). For non-uniform scales it computes the inverse-transpose
    ``(M[:3, :3]^{-1})^T`` so transformed normals remain perpendicular to the surface.
    """
    m = np.asarray(matrix, dtype=np.float64)
    linear = m[:3, :3]

    gram = linear.T @ linear
    diag = np.diag(gram)
    if np.allclose(gram, np.diag(diag), atol=1e-12) and np.allclose(diag, diag[0], atol=1e-12):
        return linear.copy()
    return np.linalg.inv(linear).T


def transform_points(matrix, points):
    """Apply a 4x4 homogeneous matrix to a single point ``(3,)`` or batch ``(n, 3)``."""
    m = np.asarray(matrix, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        return m[:3, :3] @ pts + m[:3, 3]
    return pts @ m[:3, :3].T + m[:3, 3]


def transform_normals(matrix, normals):
    """Transform a single normal ``(3,)`` or batch ``(n, 3)`` and re-normalize.

    Zero-length normals remain zero.
    """
    nmat = normal_matrix(matrix)
    vecs = np.asarray(normals, dtype=np.float64)
    if vecs.ndim == 1:
        out = nmat @ vecs
        length = float(np.linalg.norm(out))
        return out / length if length > 0.0 else np.zeros(3, dtype=np.float64)
    out = vecs @ nmat.T
    lengths = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, lengths, out=np.zeros_like(out), where=lengths != 0.0)


class Transform:
    """Object transform with position, Euler rotation, scale, and optional parent.

    Parameters
    ----------
    position : sequence of 3 floats, optional
        Local translation ``(x, y, z)``. Default is ``(0.0, 0.0, 0.0)``.
    rotation : sequence of 3 floats, optional
        Local Euler angles ``(yaw, pitch, roll)`` in radians.
        Default is ``(0.0, 0.0, 0.0)``.
    scale : float or sequence of 3 floats, optional
        Uniform positive/non-zero scale or per-axis ``(sx, sy, sz)``.
        Default is ``1.0``.
    parent : Transform or None, optional
        Optional parent transform. When set, ``world_matrix()`` composes
        ``parent.world_matrix() @ self.matrix()``.
    """

    def __init__(self, position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=1.0, parent=None):
        self.position = position
        self.rotation = rotation
        self.scale = scale
        self.parent = parent

    @property
    def position(self):
        """Local ``(x, y, z)`` translation."""
        return self._position

    @position.setter
    def position(self, value):
        self._position = _vec3(value, "position")

    @property
    def rotation(self):
        """Local ``(yaw, pitch, roll)`` Euler angles in radians."""
        return self._rotation

    @rotation.setter
    def rotation(self, value):
        self._rotation = _vec3(value, "rotation")

    @property
    def scale(self):
        """Local ``(sx, sy, sz)`` scale factors."""
        return self._scale

    @scale.setter
    def scale(self, value):
        self._scale = _validate_scale(value)

    @property
    def parent(self):
        """Optional parent :class:`Transform`."""
        return self._parent

    @parent.setter
    def parent(self, value):
        if value is not None and not isinstance(value, Transform):
            raise TypeError(f"parent must be a Transform or None, got {type(value).__name__}")
        cursor = value
        while cursor is not None:
            if cursor is self:
                raise ValueError("Parent chain cannot contain a cycle")
            cursor = cursor._parent
        self._parent = value

    def matrix(self):
        """Return the 4x4 local model matrix ``T @ R @ S``."""
        yaw, pitch, roll = self._rotation
        r = np.eye(4, dtype=np.float64)
        r[:3, :3] = rotation_matrix(yaw, pitch, roll)
        return translation_matrix(self._position) @ r @ scale_matrix(self._scale)

    def world_matrix(self):
        """Return the 4x4 world model matrix, composing the full parent chain.

        Raises
        ------
        ValueError
            If a cycle is detected in the parent chain.
        """
        chain = []
        seen = set()
        cursor = self
        while cursor is not None:
            if id(cursor) in seen:
                raise ValueError("Parent chain cannot contain a cycle")
            seen.add(id(cursor))
            chain.append(cursor)
            cursor = cursor._parent

        world = np.eye(4, dtype=np.float64)
        for node in reversed(chain):
            world = world @ node.matrix()
        return world

    def normal_matrix(self, world=True):
        """Return the 3x3 normal transformation matrix (world space by default)."""
        mat = self.world_matrix() if world else self.matrix()
        return normal_matrix(mat)

    def to_world(self, points):
        """Transform a point ``(3,)`` or batch ``(n, 3)`` from local to world space."""
        return transform_points(self.world_matrix(), points)

    def to_local(self, points):
        """Transform a point ``(3,)`` or batch ``(n, 3)`` from world to local space."""
        world = self.world_matrix()
        if np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-12):
            inv = invert_rigid(world)
        else:
            inv = np.linalg.inv(world)
        return transform_points(inv, points)
