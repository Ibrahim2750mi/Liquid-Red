from pathlib import Path

import numpy as np
import pytest

from LiquidRed import Mesh
from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d, get_lambert_char
from LiquidRed.grid import Renderer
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
    """
    Verify that vectorized projection matches scalar projection
    for small, non-zero camera-space depths.
    """

    vertices = np.array([
        [1.0, 2.0, 0.1],
        [1.0, 2.0, 0.01],
        [1.0, 2.0, 0.005],
        [1.0, 2.0, 0.001],
    ])

    with np.errstate(all="raise"):
        expected = np.array([
            [p.x, p.y, p.z]
            for p in (
                renderer.project_3d(Point3d(*v))
                for v in vertices
            )
        ])

        actual = renderer._project_camera_batch(vertices)

    np.testing.assert_allclose(actual, expected)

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
    # Count triangles through the per-triangle path; with numba they go to the batch kernel instead.
    monkeypatch.setattr("LiquidRed.grid.njit", None)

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


@pytest.mark.parametrize(
    "depths, near, expected_count",
    [
        # All vertices in front.
        ((2.0, 2.0, 2.0), 1.0, 1),

        # One vertex behind.
        ((0.5, 2.0, 2.0), 1.0, 2),

        # Two vertices behind.
        ((0.5, 0.5, 2.0), 1.0, 1),

        # All vertices behind.
        ((0.5, 0.5, 0.5), 1.0, 0),

        # All vertices exactly on the near plane.
        ((1.0, 1.0, 1.0), 1.0, 1),

        # One vertex on the plane, one in front,
        # and one behind.
        ((1.0, 2.0, 0.5), 1.0, 1),

        # Zero and negative depths.
        ((0.0, -1.0, 2.0), 1.0, 1),

        # Non-default near-plane distance.
        ((1.5, 3.0, 3.0), 2.0, 2),
    ]
)


def test_draw_mesh_near_plane_clipping(
    renderer, monkeypatch, depths, near, expected_count
):
    renderer.camera.x = 0
    renderer.camera.y = 0
    renderer.camera.z = 0

    renderer.camera.yaw_angle = 0
    renderer.camera.pitch_angle = 0

    renderer.near = near

    mesh = Mesh(
        [
            [-1, -1, depths[0]],
            [ 1, -1, depths[1]],
            [ 0,  1, depths[2]],
        ],
        [[0, 1, 2]]
    )

    rasterized_triangles = []

    def counted_rasterizer(v1, v2, v3, **kwargs):
        rasterized_triangles.append((v1, v2, v3))

    monkeypatch.setattr(
        renderer,
        "_rasterize_triangle",
        counted_rasterizer
    )

    with np.errstate(all="raise"):
        renderer.draw_mesh(mesh)

    assert len(rasterized_triangles) == expected_count

    # Every rasterized vertex must be on or in front
    # of the near plane and have finite coordinates.
    for triangle in rasterized_triangles:
        for vertex in triangle:

            assert vertex.z >= near

            assert np.all(np.isfinite([
                vertex.x,
                vertex.y,
                vertex.z
            ]))

def test_draw_mesh_does_not_project_hidden_vertices(
    renderer, monkeypatch
):
    renderer.camera.x = 0
    renderer.camera.y = 0
    renderer.camera.z = 0
    renderer.camera.yaw_angle = 0
    renderer.camera.pitch_angle = 0

    renderer.near = 1.0

    mesh = Mesh(
        [
            [-0.3, -0.3, 0.0],
            [ 0.3, -0.3, 2.0],
            [ 0.0,  0.3, 2.0],
        ],
        [[0, 1, 2]]
    )

    original_batch = renderer._project_camera_batch
    original_scalar = renderer.project_3d

    batch_vertices = []
    scalar_vertices = []

    def checked_batch(vertices):

        assert np.all(vertices[:, 2] >= renderer.near)

        batch_vertices.extend(vertices.copy())

        return original_batch(vertices)

    def checked_scalar(point):

        assert point.z >= renderer.near

        scalar_vertices.append(
            (point.x, point.y, point.z)
        )

        return original_scalar(point)

    monkeypatch.setattr(
        renderer,
        "_project_camera_batch",
        checked_batch
    )

    monkeypatch.setattr(
        renderer,
        "project_3d",
        checked_scalar
    )

    with np.errstate(all="raise"):
        renderer.draw_mesh(mesh)

    # Two original visible vertices.
    assert len(batch_vertices) == 2

    # Two newly generated intersection vertices.
    assert len(scalar_vertices) == 2

    # Both generated vertices lie on the near plane.
    assert all(
        vertex[2] == renderer.near
        for vertex in scalar_vertices
    )

def test_draw_mesh_reuses_clipped_intersection_vertices(
    renderer, monkeypatch
):
    renderer.camera.x = 0
    renderer.camera.y = 0
    renderer.camera.z = 0
    renderer.camera.yaw_angle = 0
    renderer.camera.pitch_angle = 0

    renderer.near = 1.0

    mesh = Mesh(
        [
            [-0.3, -0.3, 0.0],  # A: behind
            [ 0.3, -0.3, 2.0],  # B: visible
            [ 0.3,  0.3, 2.0],  # C: visible
            [-0.3,  0.3, 0.0],  # D: behind
        ],
        [
            [0, 1, 2],
            [0, 2, 3],
        ]
    )

    original_batch = renderer._project_camera_batch
    original_scalar = renderer.project_3d

    batch_vertices = []
    intersection_vertices = []
    rasterized_triangles = []

    def counted_batch(vertices):
        batch_vertices.extend(vertices.copy())
        return original_batch(vertices)

    def counted_scalar(point):

        intersection_vertices.append(
            (point.x, point.y, point.z)
        )

        return original_scalar(point)

    def counted_rasterizer(v1, v2, v3, **kwargs):

        rasterized_triangles.append((v1, v2, v3))

    monkeypatch.setattr(
        renderer,
        "_project_camera_batch",
        counted_batch
    )

    monkeypatch.setattr(
        renderer,
        "project_3d",
        counted_scalar
    )

    monkeypatch.setattr(
        renderer,
        "_rasterize_triangle",
        counted_rasterizer
    )

    renderer.draw_mesh(mesh)

    # Two original visible vertices.
    assert len(batch_vertices) == 2

    # Exactly three unique intersection vertices.
    assert len(intersection_vertices) == 3

    # Verify that no intersection was projected twice.
    assert len(set(intersection_vertices)) == 3

    # First face produces two triangles.
    # Second face produces one triangle.
    assert len(rasterized_triangles) == 3



@pytest.mark.parametrize("color", [None, (200, 100, 50)])
def test_draw_mesh_clipped_faces_preserve_shading(
    renderer, monkeypatch, color
):
    # Count triangles through the per-triangle path; with numba they go to the batch kernel instead.
    monkeypatch.setattr("LiquidRed.grid.njit", None)
    renderer.camera.x = 0
    renderer.camera.y = 0
    renderer.camera.z = 0
    renderer.camera.yaw_angle = 0
    renderer.camera.pitch_angle = 0

    renderer.near = 1.0

    mesh = Mesh(
        [
            [-0.3, -0.3, 0.5],
            [ 0.3, -0.3, 2.0],
            [ 0.0,  0.3, 2.0],
        ],
        [[0, 1, 2]]
    )

    rasterized_shades = []

    def capture_shading(
        v1, v2, v3, char=None, color=None, **kwargs
    ):
        rasterized_shades.append((char, color))

    monkeypatch.setattr(
        renderer,
        "_rasterize_triangle",
        capture_shading
    )

    renderer.draw_mesh(mesh, color=color)

    # One original face is split into two triangles.
    assert len(rasterized_shades) == 2

    # Both triangles inherit the same original face shading.
    assert rasterized_shades[0] == rasterized_shades[1]

    char, shaded_color = rasterized_shades[0]

    if color is None:
        assert char is not None
        assert shaded_color is None
    else:
        assert char is None
        assert shaded_color is not None
        assert all(0 <= c <= 255 for c in shaded_color)


@pytest.mark.parametrize(
    "depths",
    [
        (2.0, 2.0, 2.0),  # Fully visible
        (0.5, 2.0, 2.0),  # One vertex behind
        (0.5, 0.5, 2.0),  # Two vertices behind
    ]
)
def test_draw_mesh_matches_draw_triangle(renderer, depths):

    renderer.camera.x = 0
    renderer.camera.y = 0
    renderer.camera.z = 0
    renderer.camera.yaw_angle = 0
    renderer.camera.pitch_angle = 0

    renderer.near = 1.0

    mesh = Mesh(
        [
            [-0.3, -0.3, depths[0]],
            [ 0.0,  0.3, depths[1]],
            [ 0.3, -0.3, depths[2]],
        ],
        [[0, 1, 2]]
    )

    # Render using our optimized mesh pipeline.
    renderer.clear_grid()
    renderer.draw_mesh(mesh)

    mesh_grid = renderer.grid.copy()
    mesh_depth = renderer.z_buffer.copy()

    # Ensure the mesh actually rendered something.
    assert np.any(np.isfinite(mesh_depth))

    # Calculate the equivalent flat Lambert shade.
    normal = mesh.face_normals[0]
    ambient = renderer.light.ambient

    intensity = np.clip(
        ambient + (1 - ambient) * max(
            0.0,
            np.dot(normal, renderer.light.direction)
        ),
        0.0,
        1.0
    )

    char = get_lambert_char(intensity)

    # Render the same geometry using the upstream pipeline.
    renderer.clear_grid()

    renderer.draw_triangle(
        Point3d(*mesh.vertices[0]),
        Point3d(*mesh.vertices[1]),
        Point3d(*mesh.vertices[2]),
        char=char
    )

    # Both rendering paths should produce equivalent results.
    np.testing.assert_array_equal(
        mesh_grid,
        renderer.grid
    )

    np.testing.assert_allclose(
        mesh_depth,
        renderer.z_buffer,
        rtol=1e-9,
        atol=1e-9
    )

@pytest.mark.parametrize("cull", ["none", "back"])
def test_batched_rgb_mesh_matches_per_triangle_path(monkeypatch, cull):
    import LiquidRed.grid as grid

    if grid.njit is None:
        pytest.skip("numba is not installed, so both paths are the per-triangle path")

    rng = np.random.default_rng(4)
    sphere = Mesh.sphere(1.5, 10)
    mesh = Mesh(sphere.vertices, sphere.faces, colors=rng.integers(0, 256, (len(sphere.faces), 3), dtype=np.uint8))

    def render():
        camera = Camera(position=(0.3, -0.2, -0.4), yaw=0.2, pitch=0.1, fov=80)
        renderer = Renderer(camera, np.array([-0.3, -1.0, -0.5]), 96, 64, near=0.3)
        renderer.clear_grid(background=(5, 5, 5))
        # One sphere crosses the near plane, one is fully in front.
        renderer.draw_mesh(mesh, position=(0.0, 0.0, 0.5), cull=cull)
        renderer.draw_mesh(mesh, position=(1.0, 0.5, 5.0), cull=cull)
        return renderer

    batched = render()
    monkeypatch.setattr(grid, "njit", None)
    one_by_one = render()

    assert batched.color_mask.any()
    np.testing.assert_array_equal(batched.color, one_by_one.color)
    np.testing.assert_array_equal(batched.color_mask, one_by_one.color_mask)
    np.testing.assert_array_equal(batched.z_buffer, one_by_one.z_buffer)


@pytest.mark.parametrize("band_height", [1, 3, 8, 64])
@pytest.mark.parametrize("workers", [1, 3, 8])
def test_parallel_kernel_matches_one_core_kernel(band_height, workers):
    import LiquidRed.grid as grid

    if grid.njit is None:
        pytest.skip("numba is not installed")
    rng = np.random.default_rng(band_height * 10 + workers)
    width, height, count = 97, 61, 300
    triangles = np.empty((count, 3, 3))
    triangles[:, :, 0] = rng.uniform(-20, width + 20, (count, 3))
    triangles[:, :, 1] = rng.uniform(-20, height + 20, (count, 3))
    triangles[:, :, 2] = rng.uniform(0.5, 20, (count, 3))
    triangles[: count // 3, :, 2] = 5.0  # equal depths, so drawing order decides who wins
    triangles[: count // 2, :, :2] = np.round(triangles[: count // 2, :, :2])  # edges exactly on band borders
    colors = rng.integers(0, 256, (count, 3), dtype=np.uint8)

    results = []
    for parallel in (False, True):
        z = np.full((height, width), np.inf)
        color = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=bool)
        if parallel:
            grid._rasterize_triangles_parallel(triangles, colors, z, color, mask, False, True, band_height, workers)
        else:
            grid._rasterize_triangles_kernel(triangles, colors, z, color, mask, False, True)
        results.append((z, color, mask))

    for one_core, banded in zip(*results, strict=True):
        np.testing.assert_array_equal(one_core, banded)
