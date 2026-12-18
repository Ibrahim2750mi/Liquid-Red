import numpy as np
import pytest
from pathlib import Path

from LiquidRed import Mesh
from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.geometry import Point3d

from LiquidRed.objects import Cube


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

def test_box_projects_only_eight_vertices(renderer, monkeypatch):

    mesh = Mesh.box(2, 2, 2)

    projected_count = 0

    original_project = renderer._project_camera_batch

    def counted_project(vertices):

        nonlocal projected_count

        projected_count += len(vertices)

        return original_project(vertices)

    monkeypatch.setattr(
        renderer,
        "_project_camera_batch",
        counted_project
    )

    renderer.clear_grid()

    renderer.draw_mesh(mesh, position=(0, 0, 8))

    assert projected_count == 8

def test_draw_mesh_matches_existing_cube(renderer):

    position = (0, 1, 8)

    cube = Cube(
        size=2,
        cx=position[0],
        cy=position[1],
        cz=position[2]
    )

    mesh = Mesh.box(2, 2, 2)

    # Render using the existing Cube implementation.
    renderer.clear_grid()

    for v0, v1, v2, v3 in cube.faces:
        renderer.draw_plane(v0, v1, v2, v3)

    expected_grid = renderer.grid.copy()
    expected_color = renderer.color.copy()
    expected_depth = renderer.z_buffer.copy()

    # Render using the new mesh implementation.
    renderer.clear_grid()

    renderer.draw_mesh(mesh, position=position)

    # Compare rendering buffers.
    np.testing.assert_array_equal(
        renderer.grid, expected_grid
    )

    np.testing.assert_array_equal(
        renderer.color, expected_color
    )

    np.testing.assert_allclose(
        renderer.z_buffer,
        expected_depth,
        rtol=1e-9,
        atol=1e-9
    )


def test_draw_mesh_does_not_use_scalar_projection(
    renderer, monkeypatch
):
    mesh = Mesh.box(2, 2, 2)

    def unexpected_projection(*args, **kwargs):
        pytest.fail(
            "draw_mesh performed an unexpected scalar projection"
        )

    monkeypatch.setattr(
        renderer, "plot_point", unexpected_projection
    )

    monkeypatch.setattr(
        renderer, "project_3d", unexpected_projection
    )

    renderer.clear_grid()

    renderer.draw_mesh(mesh, position=(0, 0, 8))



@pytest.mark.parametrize(
    "depths, expected_count",
    [
        ([5.0, 5.0, 5.0], 1),
        ([-1.0, 5.0, 5.0], 0),
        ([-1.0, -1.0, -1.0], 0),
        ([0.001, 5.0, 5.0], 0),
    ],
)
def test_draw_mesh_near_plane_rejection(
    renderer, monkeypatch, depths, expected_count
):

    # this test is valid until near plane clipping is integrated.

    renderer.camera.x = 0
    renderer.camera.y = 0
    renderer.camera.z = 0

    renderer.camera.yaw_angle = 0
    renderer.camera.pitch_angle = 0

    mesh = Mesh(
        [
            [-1, -1, depths[0]],
            [ 1, -1, depths[1]],
            [ 0,  1, depths[2]],
        ],
        [[0, 1, 2]]
    )

    rasterized_count = 0

    def counted_rasterizer(*args, **kwargs):
        nonlocal rasterized_count
        rasterized_count += 1

    monkeypatch.setattr(
        renderer,
        "_rasterize_triangle",
        counted_rasterizer
    )

    renderer.draw_mesh(mesh)

    assert rasterized_count == expected_count


def test_draw_mesh_preserves_mesh_data(renderer):

    mesh = Mesh.box(2, 2, 2)

    original_vertices = mesh.vertices.copy()
    original_faces = mesh.faces.copy()
    original_normals = mesh.face_normals.copy()

    renderer.draw_mesh(mesh, position=(2, 3, 8))
    renderer.draw_mesh(mesh, position=(-2, 1, 10))

    np.testing.assert_array_equal(
        mesh.vertices, original_vertices
    )

    np.testing.assert_array_equal(
        mesh.faces, original_faces
    )

    np.testing.assert_array_equal(
        mesh.face_normals, original_normals
    )

def test_draw_mesh_color_override(renderer, monkeypatch):

    box = Mesh.box(2, 2, 2)

    mesh = Mesh(
        box.vertices,
        box.faces,
        colors=[255, 0, 0]
    )

    rendered_colors = []

    def capture_rasterizer(
        v1, v2, v3, char=None, color=None,
        depth_test=True
    ):
        assert char is None
        rendered_colors.append(color)

    monkeypatch.setattr(
        renderer,
        "_rasterize_triangle",
        capture_rasterizer
    )

    # Override the stored red color with green.
    renderer.draw_mesh(
        mesh,
        position=(0, 0, 8),
        color=(0, 255, 0)
    )

    assert len(rendered_colors) == 12

    # Lighting may reduce brightness, but it should not
    # introduce red or blue components.
    for r, g, b in rendered_colors:
        assert r == 0
        assert b == 0
        assert 0 <= g <= 255

    assert any(g > 0 for r, g, b in rendered_colors)

def test_draw_mesh_handles_empty_mesh(renderer):

    mesh = Mesh(
        np.empty((0, 3)),
        np.empty((0, 3), dtype=np.intp)
    )

    renderer.clear_grid()

    original_grid = renderer.grid.copy()
    original_color = renderer.color.copy()
    original_depth = renderer.z_buffer.copy()

    renderer.draw_mesh(mesh)

    np.testing.assert_array_equal(
        renderer.grid, original_grid
    )

    np.testing.assert_array_equal(
        renderer.color, original_color
    )

    np.testing.assert_array_equal(
        renderer.z_buffer, original_depth
    )


@pytest.mark.parametrize(
    "colors",
    [
        [255, 100, 50],
        [[255, 0, 0], [0, 255, 0]],
    ],
    ids=["per_mesh_color", "per_face_colors"]
)
def test_draw_mesh_rgb_matches_scalar_renderer(
    renderer, colors
):
    vertices = np.array([
        [-2, -1, 8],
        [-2,  1, 8],
        [ 0, -1, 8],

        [ 0, -1, 8],
        [ 0,  1, 8],
        [ 2, -1, 8],
    ])

    faces = [
        [0, 1, 2],
        [3, 4, 5],
    ]

    mesh = Mesh(vertices, faces, colors=colors)

    # Render using the existing scalar renderer.
    renderer.clear_grid()

    blank_color = renderer.color.copy()

    for i, face in enumerate(mesh.faces):

        v0, v1, v2 = (
            Point3d(*mesh.vertices[j]) for j in face
        )

        if mesh.colors.ndim == 1:
            face_color = mesh.colors
        else:
            face_color = mesh.colors[i]

        # Represent a triangle as a quad with a repeated
        # final vertex. The second triangle is degenerate.
        renderer.draw_plane(
            v0, v1, v2, v2,
            color=tuple(face_color)
        )

    expected_color = renderer.color.copy()

    # Ensure the reference actually rendered something.
    assert np.any(expected_color != blank_color)

    # Render using draw_mesh().
    renderer.clear_grid()

    renderer.draw_mesh(mesh)

    np.testing.assert_array_equal(
        renderer.color,
        expected_color
    )


def test_draw_mesh_position_offset(renderer):

    mesh = Mesh.box(2, 2, 2)

    offset = np.array([2, 1, 8])

    translated_mesh = Mesh(
        mesh.vertices + offset,
        mesh.faces
    )

    # Render using the position parameter.
    renderer.clear_grid()

    renderer.draw_mesh(mesh, position=offset)

    expected_grid = renderer.grid.copy()
    expected_depth = renderer.z_buffer.copy()

    # Render using explicitly translated geometry.
    renderer.clear_grid()

    renderer.draw_mesh(translated_mesh)

    np.testing.assert_array_equal(
        renderer.grid, expected_grid
    )

    np.testing.assert_allclose(
        renderer.z_buffer, expected_depth,
        rtol=1e-9, atol=1e-9
    )



def test_cube_preserves_vertex_coordinates():

    cube = Cube(size=2, cx=3, cy=4, cz=5)

    expected = np.array([
        [2, 3, 4],
        [4, 3, 4],
        [4, 5, 4],
        [2, 5, 4],
        [2, 3, 6],
        [4, 3, 6],
        [4, 5, 6],
        [2, 5, 6],
    ])

    actual = np.array([
        [v.x, v.y, v.z] for v in cube.vertices
    ])

    np.testing.assert_array_equal(actual, expected)

def test_cube_preserves_legacy_geometry():

    cube = Cube(size=2)

    assert len(cube.vertices) == 8
    assert len(cube.edges) == 12
    assert len(cube.faces) == 6

    assert all(
        isinstance(v, Point3d)
        for v in cube.vertices
    )

    assert all(
        len(face) == 4
        for face in cube.faces
    )

    assert cube.mesh.vertices.shape == (8, 3)
    assert cube.mesh.faces.shape == (12, 3)

def test_cube_preserves_collision_detection():

    cube = Cube(size=2, cx=3, cy=4, cz=5)

    camera = Camera(position=(3, 4, 5))

    assert cube.check_collision(camera)

    camera.x = 4.4

    # Inside the existing 0.5-unit collision margin.
    assert cube.check_collision(camera)

    camera.x = 4.6

    assert not cube.check_collision(camera)


def test_draw_mesh_from_obj(renderer):

    obj_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "assets"
        / "gem.obj"
    )

    mesh = Mesh.from_obj(str(obj_path))

    # Verify loaded geometry.
    assert mesh.vertices.shape == (6, 3)
    assert mesh.faces.shape == (8, 3)

    renderer.clear_grid()

    empty_grid = renderer.grid.copy()
    empty_depth = renderer.z_buffer.copy()

    # Render the loaded OBJ.
    renderer.draw_mesh(
        mesh,
        position=(0, 0, 8)
    )

    # Verify that pixels were actually rendered.
    assert np.any(renderer.grid != empty_grid)

    # Verify that the depth buffer was updated.
    assert np.any(renderer.z_buffer != empty_depth)