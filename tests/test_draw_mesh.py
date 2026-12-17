import numpy as np
import pytest

from LiquidRed import Mesh
from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.geometry import Point3d


@pytest.fixture
def renderer():
    camera = Camera()

    light = np.array([0.5, -0.7, -1.0])
    light /= np.linalg.norm(light)

    return Renderer(camera, light, 128, 64)


@pytest.fixture
def vertices():
    return Mesh.box(2, 2, 2).vertices + [0, 0, 10]


@pytest.mark.parametrize(
    "position, yaw, pitch",
    [
        ((0, 0, 0), 0, 0),
        ((2, 1, -3), 0, 0),
        ((0, 0, 0), np.pi / 6, 0),
        ((0, 0, 0), 0, np.pi / 6),
        ((2, 1, -3), np.pi / 6, -np.pi / 8),
    ],
)
def test_batch_camera_transform_matches_scalar(
    renderer, vertices, position, yaw, pitch
):
    camera = renderer.camera

    camera.x, camera.y, camera.z = position
    camera.yaw_angle = yaw
    camera.pitch_angle = pitch

    expected = []

    for x, y, z in vertices:
        point = Point3d(
            x - camera.x,
            y - camera.y,
            z - camera.z,
        )

        point = camera.yaw(point)
        point = camera.pitch(point)

        expected.append([point.x, point.y, point.z])

    actual = renderer._world_to_camera_batch(vertices)

    assert actual.shape == vertices.shape

    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-9
    )


def test_batch_projection_matches_scalar(renderer, vertices):

    expected = []

    for vertex in vertices:
        point = renderer.project_3d(Point3d(*vertex))

        expected.append([point.x, point.y, point.z])

    actual = renderer._project_camera_batch(vertices)

    assert actual.shape == vertices.shape

    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-9
    )


def test_batch_pipeline_matches_plot_point(renderer, vertices):

    renderer.camera.x = 2
    renderer.camera.y = -1
    renderer.camera.z = -3

    renderer.camera.yaw_angle = np.pi / 6
    renderer.camera.pitch_angle = -np.pi / 8

    expected = []

    for vertex in vertices:
        point = renderer.plot_point(Point3d(*vertex))

        expected.append([point.x, point.y, point.z])

    camera_vertices = renderer._world_to_camera_batch(
        vertices
    )

    actual = renderer._project_camera_batch(
        camera_vertices
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-9
    )


def test_batch_projection_preserves_depth(renderer, vertices):

    projected = renderer._project_camera_batch(vertices)

    np.testing.assert_array_equal(
        projected[:, 2],
        vertices[:, 2]
    )


def test_batch_projection_handles_small_depth(renderer):

    vertices = np.array([
        [1.0, 2.0, 0.001],
        [1.0, 2.0, 0.0],
        [1.0, 2.0, -1.0],
    ])

    expected = []

    for vertex in vertices:
        point = renderer.project_3d(Point3d(*vertex))
        expected.append([point.x, point.y, point.z])

    with np.errstate(all="raise"):
        actual = renderer._project_camera_batch(vertices)

    assert np.all(np.isfinite(actual))

    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-9
    )


def test_batch_pipeline_does_not_modify_input(renderer, vertices):

    original = vertices.copy()

    camera_vertices = renderer._world_to_camera_batch(
        vertices
    )

    original_camera_vertices = camera_vertices.copy()

    renderer._project_camera_batch(camera_vertices)

    np.testing.assert_array_equal(vertices, original)

    np.testing.assert_array_equal(
        camera_vertices, original_camera_vertices
    )


def test_batch_pipeline_handles_empty_vertices(renderer):

    vertices = np.empty((0, 3))

    camera_vertices = renderer._world_to_camera_batch(
        vertices
    )

    projected = renderer._project_camera_batch(
        camera_vertices
    )

    assert camera_vertices.shape == (0, 3)
    assert projected.shape == (0, 3)
