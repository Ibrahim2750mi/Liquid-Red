import io
from dataclasses import FrozenInstanceError, is_dataclass

import numpy as np
import pytest

from LiquidRed import Mesh
from LiquidRed.geometry import Point3d, point_position_wrt_line


@pytest.fixture
def triangle():
    return np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]), np.array([[0, 1, 2]])


def test_mesh_stores_owned_arrays_and_caches_unit_normals(triangle):
    vertices, faces = triangle
    mesh = Mesh(vertices, faces)
    assert is_dataclass(mesh)
    assert mesh.vertices.dtype == np.float64
    assert np.issubdtype(mesh.faces.dtype, np.integer)
    np.testing.assert_array_equal(mesh.face_normals, [[0.0, 0.0, 1.0]])
    assert mesh.face_normals is mesh.face_normals
    vertices[:] = 7
    faces[:] = 0
    np.testing.assert_array_equal(mesh.vertices, [[0, 0, 0], [2, 0, 0], [0, 3, 0]])
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])
    for array in (mesh.vertices, mesh.faces, mesh.face_normals):
        with pytest.raises(ValueError):
            array.flat[0] = 9
    with pytest.raises(FrozenInstanceError):
        mesh.vertices = vertices


def test_mesh_caches_bounding_sphere(triangle):
    vertices, faces = triangle
    mesh = Mesh(vertices, faces)

    np.testing.assert_allclose(mesh._bounds_center, [1.0, 1.5, 0.0])
    assert mesh._bounds_radius == pytest.approx(np.sqrt(3.25))

    with pytest.raises(ValueError):
        mesh._bounds_center[0] = 10.0


def test_empty_mesh_has_zero_radius_bounding_sphere():
    mesh = Mesh(np.empty((0, 3)), np.empty((0, 3), dtype=int))

    np.testing.assert_array_equal(mesh._bounds_center, [0.0, 0.0, 0.0])
    assert mesh._bounds_radius == 0.0


def test_integer_vertices_and_unsigned_indices_are_supported():
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.array([[0, 1, 2]], dtype=np.uint32))
    np.testing.assert_array_equal(mesh.face_normals, [[0, 0, 1]])


def test_degenerate_faces_have_zero_normals_without_warnings():
    with np.errstate(all="raise"):
        mesh = Mesh([[0, 0, 0], [1, 1, 1], [2, 2, 2]], [[0, 1, 2], [0, 0, 1]])
    np.testing.assert_array_equal(mesh.face_normals, np.zeros((2, 3)))


def test_translated_collinear_face_has_zero_normal():
    mesh = Mesh([[1, 2, 3], [3, 6, 9], [5, 10, 15]], [[0, 1, 2]])
    np.testing.assert_array_equal(mesh.face_normals, [[0, 0, 0]])


def test_extreme_finite_coordinates_do_not_overflow():
    with np.errstate(all="raise"):
        mesh = Mesh([[-1e308, 0, 0], [1e308, 0, 0], [0, 1e308, 0]], [[0, 1, 2]])
    np.testing.assert_array_equal(mesh.face_normals, [[0, 0, 1]])


def test_reversing_winding_reverses_normal(triangle):
    vertices, faces = triangle
    np.testing.assert_array_equal(Mesh(vertices, faces[:, ::-1]).face_normals, [[0, 0, -1]])


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_face_normals_are_independent_of_scale(scale):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]], dtype=float) * scale
    with np.errstate(all="raise"):
        mesh = Mesh(vertices, [[0, 1, 2]])
    np.testing.assert_allclose(mesh.face_normals, [[0, -1 / np.sqrt(2), 1 / np.sqrt(2)]])


def test_face_normals_are_independent_of_translation(triangle):
    vertices, faces = triangle
    mesh = Mesh(vertices + [10, -20, 30], faces)
    np.testing.assert_allclose(mesh.face_normals, [[0, 0, 1]])


def test_front_facing_triangle_matches_renderer_edge_sign():
    points = [Point3d(-1, -1, 5), Point3d(-1, 1, 5), Point3d(1, -1, 5)]
    mesh = Mesh(points, [[0, 1, 2]])
    assert np.dot(mesh.face_normals[0], np.mean(points, axis=0)) < 0
    assert point_position_wrt_line(points[0], points[1], points[2].x, points[2].y) > 0


@pytest.mark.parametrize("vertex_count", [0, 3])
def test_empty_faces(vertex_count):
    mesh = Mesh(np.zeros((vertex_count, 3)), np.empty((0, 3), dtype=int))
    assert mesh.face_normals.shape == (0, 3)


@pytest.mark.parametrize(
    "vertices",
    [
        [],
        [[0, 1]],
        [0, 1, 2],
        [[[0, 1, 2]]],
        [[0, 1, 2], [0]],
        [[0, 0, np.nan]],
        [[0, np.inf, 0]],
        [["0", "1", "2"]],
        [[True, False, True]],
        [[0j, 1j, 2j]],
    ],
)
def test_invalid_vertices_raise_clear_value_error(vertices):
    with pytest.raises(ValueError, match="vertices"):
        Mesh(vertices, np.empty((0, 3), dtype=int))


@pytest.mark.parametrize(
    "faces",
    [
        [],
        [0, 1, 2],
        [[0, 1]],
        [[0, 1, 2, 0]],
        [[0, 1.0, 2]],
        [[True, False, True]],
        [["0", "1", "2"]],
        [[0, 1, -1]],
        [[0, 1, 3]],
        [[0, 1, 2**64 - 1]],
        [[0, 1], [0]],
    ],
)
def test_invalid_faces_raise_clear_value_error(triangle, faces):
    with pytest.raises(ValueError, match="faces"):
        Mesh(triangle[0], faces)


def test_faces_cannot_reference_empty_vertices():
    with pytest.raises(ValueError, match="faces"):
        Mesh(np.empty((0, 3)), [[0, 0, 0]])


def test_optional_vertex_normals_and_rgb_colors_are_copied(triangle):
    normals = np.array([[0, 0, 2]] * 3, dtype=float)
    colors = np.array([[255, 64, 0]])
    mesh = Mesh(*triangle, normals=normals, colors=colors)
    normals[:] = 0
    colors[:] = 0
    np.testing.assert_array_equal(mesh.normals, [[0, 0, 2]] * 3)
    np.testing.assert_array_equal(mesh.colors, [[255, 64, 0]])
    np.testing.assert_array_equal(mesh.face_normals, [[0, 0, 1]])
    assert mesh.colors.dtype == np.uint8
    assert not mesh.normals.flags.writeable
    assert not mesh.colors.flags.writeable


def test_mesh_color_and_missing_optional_data(triangle):
    mesh = Mesh(*triangle)
    assert mesh.normals is None
    assert mesh.colors is None
    np.testing.assert_array_equal(Mesh(*triangle, colors=(255, 0, 128)).colors, [255, 0, 128])


@pytest.mark.parametrize("normals", [[[0, 0, 1]], np.zeros((3, 2)), [[0, 0, np.nan]] * 3, [["0"] * 3] * 3])
def test_invalid_normals(triangle, normals):
    with pytest.raises(ValueError, match="normals"):
        Mesh(*triangle, normals=normals)


@pytest.mark.parametrize(
    "colors",
    [
        (1, 2),
        (1, 2, 3, 4),
        (-1, 0, 0),
        (256, 0, 0),
        (0.5, 1, 2),
        (True, False, True),
        ("1", "2", "3"),
        [[0, 0, 0], [0, 0, 0]],
    ],
)
def test_invalid_colors(triangle, colors):
    with pytest.raises(ValueError, match="colors"):
        Mesh(*triangle, colors=colors)


def test_box_dimensions_and_counts():
    mesh = Mesh.box(2, 4, 6)
    assert mesh.vertices.shape == (8, 3)
    assert mesh.faces.shape == (12, 3)
    np.testing.assert_array_equal(mesh.vertices.min(axis=0), [-1, -2, -3])
    np.testing.assert_array_equal(mesh.vertices.max(axis=0), [1, 2, 3])
    assert set(map(tuple, mesh.face_normals)) == {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}


def test_plane_front_is_up_and_area_matches_dimensions():
    mesh = Mesh.plane(4, 6)
    assert mesh.vertices.shape == (4, 3)
    assert mesh.faces.shape == (2, 3)
    np.testing.assert_array_equal(mesh.vertices.min(axis=0), [-2, 0, -3])
    np.testing.assert_array_equal(mesh.vertices.max(axis=0), [2, 0, 3])
    np.testing.assert_array_equal(mesh.face_normals, [[0, -1, 0]] * 2)
    triangles = mesh.vertices[mesh.faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    assert areas.sum() == pytest.approx(24)


@pytest.mark.parametrize("segments", [3, 4, 8, 17])
@pytest.mark.parametrize("shape", ["box", "cylinder", "cone", "sphere"])
def test_closed_primitives_are_outward_and_watertight(shape, segments):
    mesh = (
        Mesh.box(2, 4, 6)
        if shape == "box"
        else (Mesh.sphere(2, segments) if shape == "sphere" else getattr(Mesh, shape)(2, 4, segments))
    )
    triangles = mesh.vertices[mesh.faces]
    centres = triangles.mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", mesh.face_normals, centres) > 0)
    np.testing.assert_allclose(np.linalg.norm(mesh.face_normals, axis=1), 1)
    assert np.unique(mesh.vertices, axis=0).shape == mesh.vertices.shape
    assert np.array_equal(np.unique(mesh.faces), np.arange(len(mesh.vertices)))
    edges = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)
    directed = set(map(tuple, edges))
    assert len(directed) == len(edges)
    assert all((end, start) in directed for start, end in edges)
    assert len(mesh.vertices) - len(counts) + len(mesh.faces) == 2


@pytest.mark.parametrize("segments", [3, 8])
def test_round_primitives_dimensions_and_resolution(segments):
    cylinder = Mesh.cylinder(2, 6, segments)
    assert cylinder.vertices.shape == (2 * segments + 2, 3)
    assert cylinder.faces.shape == (4 * segments, 3)
    np.testing.assert_allclose(np.linalg.norm(cylinder.vertices[: 2 * segments, [0, 2]], axis=1), 2)
    assert set(cylinder.vertices[:, 1]) == {-3, 3}
    cone = Mesh.cone(2, 6, segments)
    assert cone.vertices.shape == (segments + 2, 3)
    assert cone.faces.shape == (2 * segments, 3)
    assert np.any(np.all(cone.vertices == [0, -3, 0], axis=1))
    np.testing.assert_allclose(np.linalg.norm(cone.vertices[:segments, [0, 2]], axis=1), 2)
    sphere = Mesh.sphere(2, segments)
    assert sphere.vertices.shape == (2 + segments * (segments - 1), 3)
    assert sphere.faces.shape == (2 * segments * (segments - 1), 3)
    np.testing.assert_allclose(np.linalg.norm(sphere.vertices, axis=1), 2)
    assert np.count_nonzero(sphere.vertices[:, 1] == -2) == 1
    assert np.count_nonzero(sphere.vertices[:, 1] == 2) == 1


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, True, "2", [2]])
@pytest.mark.parametrize(
    "factory,arguments,position,name",
    [
        (Mesh.box, [2, 3, 4], 0, "w"),
        (Mesh.box, [2, 3, 4], 1, "h"),
        (Mesh.box, [2, 3, 4], 2, "d"),
        (Mesh.plane, [2, 4], 0, "w"),
        (Mesh.plane, [2, 4], 1, "d"),
        (Mesh.cylinder, [2, 4, 8], 0, "r"),
        (Mesh.cylinder, [2, 4, 8], 1, "h"),
        (Mesh.cone, [2, 4, 8], 0, "r"),
        (Mesh.cone, [2, 4, 8], 1, "h"),
        (Mesh.sphere, [2, 8], 0, "r"),
    ],
)
def test_invalid_primitive_dimensions(factory, arguments, position, name, value):
    arguments = arguments.copy()
    arguments[position] = value
    with pytest.raises(ValueError, match=name):
        factory(*arguments)


@pytest.mark.parametrize("segments", [0, 1, 2, -1, 3.0, True, "8", np.nan])
@pytest.mark.parametrize("factory", [Mesh.cylinder, Mesh.cone, Mesh.sphere])
def test_invalid_resolution(factory, segments):
    arguments = (2, segments) if factory == Mesh.sphere else (2, 4, segments)
    with pytest.raises(ValueError, match="seg"):
        factory(*arguments)


def test_numpy_scalar_dimensions_and_resolution():
    assert Mesh.cylinder(np.float64(2), np.int64(4), np.int64(8)).faces.shape == (32, 3)


def test_from_obj_single_triangle_and_path(tmp_path):
    obj = """
    # simple triangle
    v 0 0 0
    v 1 0 0
    v 0 2 0
    f 1 2 3
    """
    mesh = Mesh.from_obj(io.StringIO(obj))
    assert mesh.vertices.shape == (3, 3)
    assert mesh.faces.shape == (1, 3)
    np.testing.assert_allclose(mesh.vertices, [[0, 0, 0], [1, 0, 0], [0, -2, 0]])
    np.testing.assert_array_equal(mesh.faces, [[0, 2, 1]])
    assert mesh.normals is None

    path = tmp_path / "tri.obj"
    path.write_text(obj, encoding="utf-8")
    from_path = Mesh.from_obj(path, scale=2.0, flip_y=False)
    np.testing.assert_allclose(from_path.vertices, [[0, 0, 0], [2, 0, 0], [0, 4, 0]])
    np.testing.assert_array_equal(from_path.faces, [[0, 1, 2]])


def test_from_obj_quad_becomes_two_triangles():
    obj = """
    v 0 0 0
    v 1 0 0
    v 1 1 0
    v 0 1 0
    f 1 2 3 4
    """
    mesh = Mesh.from_obj(io.StringIO(obj), flip_y=False)
    assert mesh.faces.shape == (2, 3)
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [0, 2, 3]])


def test_from_obj_negative_indices_and_all_face_formats():
    obj = """
    mtllib mat.mtl
    o Test
    g Group
    s off
    usemtl Mat
    v 0 0 0 # inline comment
    v 1 0 0
    v 0 1 0
    vt 0.0 0.0
    vn 0 0 1
    vn 0 1 0
    f 1 2 3
    f 1/1 2/1 3/1
    f 1//1 2//1 3//1
    f -3/1/-2 -2/1/-1 -1/1/-2
    """
    mesh = Mesh.from_obj(io.StringIO(obj))
    assert mesh.vertices.shape == (3, 3)
    assert mesh.faces.shape == (4, 3)
    for row in mesh.faces:
        assert set(row.tolist()) == {0, 1, 2}
    assert mesh.normals is not None
    assert mesh.normals.shape == (3, 3)
    np.testing.assert_allclose(mesh.normals[0], [0, 0, 1])
    np.testing.assert_allclose(mesh.normals[1], [0, -1 / np.sqrt(2), 1 / np.sqrt(2)])


def test_from_obj_cube_has_8_vertices_12_faces_and_outward_normals():
    cube_obj = """
    v -1 -1 -1
    v  1 -1 -1
    v  1  1 -1
    v -1  1 -1
    v -1 -1  1
    v  1 -1  1
    v  1  1  1
    v -1  1  1
    f 1 4 3 2
    f 5 6 7 8
    f 1 2 6 5
    f 3 4 8 7
    f 1 5 8 4
    f 2 3 7 6
    """
    mesh = Mesh.from_obj(io.StringIO(cube_obj))
    assert mesh.vertices.shape == (8, 3)
    assert mesh.faces.shape == (12, 3)
    centres = mesh.vertices[mesh.faces].mean(axis=1) - mesh.vertices.mean(axis=0)
    assert np.all(np.einsum("ij,ij->i", mesh.face_normals, centres) > 0)


@pytest.mark.parametrize(
    "bad_obj, expected_line",
    [
        ("v 1 2\n", "Line 1"),
        ("v 1 two 3\n", "Line 1"),
        ("v 0 0 0\nvn 1 2\n", "Line 2"),
        ("v 0 0 0\nv 1 0 0\nf 1 2\n", "Line 3"),
        ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3\n", "Line 4"),
        ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n", "Line 4"),
        ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1// 2 3\n", "Line 4"),
    ],
)
def test_from_obj_malformed_lines_report_line_number(bad_obj, expected_line):
    with pytest.raises(ValueError, match=expected_line):
        Mesh.from_obj(io.StringIO(bad_obj))


def test_from_obj_skips_unknown_lines_and_extra_vertex_components():
    obj = """
    l 1 2
    vp 0.5 0.5
    v 1 2 3 1.0
    v 4 5 6 0.2 0.4 0.6
    v 7 8 9
    l 1 3
    f 1 2 3
    """
    mesh = Mesh.from_obj(io.StringIO(obj), flip_y=False)
    np.testing.assert_allclose(mesh.vertices, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])


TWO_MATERIAL_CUBE = """
mtllib cube.mtl
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
usemtl Red
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
usemtl Blue
f 4 8 7 3
f 1 5 8 4
f 2 3 7 6
"""

CUBE_MTL = """
# two materials
newmtl Red
Kd 0.8 0.1 0.1
newmtl Blue
Ka 0 0 0
Kd 0.1 0.2 1.0
"""


def test_from_obj_cube_with_two_materials_colours_each_face(tmp_path):
    (tmp_path / "cube.obj").write_text(TWO_MATERIAL_CUBE, encoding="utf-8")
    (tmp_path / "cube.mtl").write_text(CUBE_MTL, encoding="utf-8")

    mesh = Mesh.from_obj(tmp_path / "cube.obj")

    assert mesh.colors.shape == (12, 3)
    assert mesh.colors.dtype == np.uint8
    red, blue = (204, 26, 26), (26, 51, 255)
    np.testing.assert_array_equal(mesh.colors[:6], [red] * 6)
    np.testing.assert_array_equal(mesh.colors[6:], [blue] * 6)


def test_from_obj_split_quad_halves_share_material_colour(tmp_path):
    (tmp_path / "quad.obj").write_text(
        "mtllib cube.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl Red\nf 1 2 3\nusemtl Blue\nf 1 2 3 4\n",
        encoding="utf-8",
    )
    (tmp_path / "cube.mtl").write_text(CUBE_MTL, encoding="utf-8")

    mesh = Mesh.from_obj(tmp_path / "quad.obj")

    assert mesh.faces.shape == (3, 3)
    np.testing.assert_array_equal(mesh.colors, [(204, 26, 26), (26, 51, 255), (26, 51, 255)])


def test_from_obj_face_before_usemtl_or_unknown_material_is_grey(tmp_path):
    (tmp_path / "m.obj").write_text(
        "mtllib cube.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "f 1 2 3\nusemtl Red\nf 1 2 3\nusemtl Missing\nf 1 2 3\n",
        encoding="utf-8",
    )
    (tmp_path / "cube.mtl").write_text(CUBE_MTL, encoding="utf-8")

    mesh = Mesh.from_obj(tmp_path / "m.obj")

    np.testing.assert_array_equal(mesh.colors, [(200, 200, 200), (204, 26, 26), (200, 200, 200)])


def test_from_obj_single_material_stores_one_colour(tmp_path):
    (tmp_path / "m.obj").write_text(
        "mtllib cube.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl Blue\nf 1 2 3 4\n",
        encoding="utf-8",
    )
    (tmp_path / "cube.mtl").write_text(CUBE_MTL, encoding="utf-8")

    mesh = Mesh.from_obj(tmp_path / "m.obj")

    assert mesh.colors.shape == (3,)
    np.testing.assert_array_equal(mesh.colors, (26, 51, 255))


def test_from_obj_missing_mtl_warns_and_still_loads(tmp_path):
    (tmp_path / "cube.obj").write_text(TWO_MATERIAL_CUBE, encoding="utf-8")

    with pytest.warns(UserWarning, match="cube.mtl"):
        mesh = Mesh.from_obj(tmp_path / "cube.obj")

    assert mesh.faces.shape == (12, 3)
    assert mesh.colors is None


def test_from_obj_stream_reads_colours_from_mtl_argument():
    mesh = Mesh.from_obj(io.StringIO(TWO_MATERIAL_CUBE), mtl=io.StringIO(CUBE_MTL))
    np.testing.assert_array_equal(mesh.colors[0], (204, 26, 26))

    no_mtl = Mesh.from_obj(io.StringIO(TWO_MATERIAL_CUBE))
    assert no_mtl.colors is None


def test_from_obj_vertex_colours_are_averaged_per_face():
    obj = """
    v 0 0 0 1 0 0
    v 1 0 0 0 1 0
    v 0 1 0 0 0 1
    v 1 1 0 1 1 1
    f 1 2 3
    f 2 4 3
    """
    mesh = Mesh.from_obj(io.StringIO(obj), flip_y=False)

    np.testing.assert_array_equal(mesh.colors, [(85, 85, 85), (85, 170, 170)])


def test_from_obj_materials_win_over_vertex_colours():
    obj = "v 0 0 0 1 0 0\nv 1 0 0 1 0 0\nv 0 1 0 1 0 0\nusemtl Blue\nf 1 2 3\n"
    mesh = Mesh.from_obj(io.StringIO(obj), mtl=io.StringIO(CUBE_MTL))
    np.testing.assert_array_equal(mesh.colors, (26, 51, 255))


def test_from_obj_without_colour_data_has_no_colors():
    obj = "v 0 0 0\nv 1 0 0 0.2 0.4 0.6\nv 0 1 0\nf 1 2 3\n"
    assert Mesh.from_obj(io.StringIO(obj)).colors is None


def _palette_texture():
    """A 4x4 texture: top half red/green, bottom half blue/white, like a small Kenney colormap."""
    texture = np.zeros((4, 4, 3), dtype=np.uint8)
    texture[:2, :2] = (255, 0, 0)
    texture[:2, 2:] = (0, 255, 0)
    texture[2:, :2] = (0, 0, 255)
    texture[2:, 2:] = (255, 255, 255)
    return texture


def _write_textured_model(folder, kd="1 1 1", texture_path="Textures/colormap.png"):
    from LiquidRed.image import save_png

    (folder / "Textures").mkdir(exist_ok=True)
    save_png(folder / "Textures" / "colormap.png", _palette_texture())
    (folder / "model.mtl").write_text(f"newmtl colormap\nKd {kd}\nmap_Kd {texture_path}\n", encoding="utf-8")
    (folder / "model.obj").write_text(
        "mtllib model.mtl\n"
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        # v grows upward in the image, so v = 0.9 is the top half and v = 0.1 the bottom half.
        "vt 0.1 0.9\nvt 0.2 0.9\nvt 0.2 0.8\n"
        "vt 0.9 0.9\nvt 0.8 0.9\nvt 0.8 0.8\n"
        "vt 0.1 0.1\nvt 0.2 0.1\nvt 0.2 0.2\nvt 0.1 0.2\n"
        "usemtl colormap\n"
        "f 1/1 2/2 3/3\n"
        "f 1/4 2/5 3/6\n"
        "f 1/7 2/8 3/9 4/10\n"
        "f 1 2 3\n",
        encoding="utf-8",
    )
    return folder / "model.obj"


def test_from_obj_takes_face_colours_from_the_texture(tmp_path):
    mesh = Mesh.from_obj(_write_textured_model(tmp_path), flip_y=False)

    # red, green, a blue quad split in two, and a face without texture coordinates (Kd white).
    np.testing.assert_array_equal(
        mesh.colors, [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 255), (255, 255, 255)]
    )


def test_from_obj_texture_colour_is_multiplied_by_kd(tmp_path):
    mesh = Mesh.from_obj(_write_textured_model(tmp_path, kd="0.5 1 1"), flip_y=False)
    np.testing.assert_array_equal(mesh.colors[0], (128, 0, 0))
    np.testing.assert_array_equal(mesh.colors[1], (0, 255, 0))


def test_from_obj_missing_texture_warns_and_uses_kd(tmp_path):
    path = _write_textured_model(tmp_path, kd="0.2 0.4 0.6", texture_path="Textures/missing.png")
    with pytest.warns(UserWarning, match="missing.png"):
        mesh = Mesh.from_obj(path, flip_y=False)
    np.testing.assert_array_equal(mesh.colors, (51, 102, 153))


def test_from_obj_texture_repeats_outside_zero_to_one(tmp_path):
    path = _write_textured_model(tmp_path)
    text = path.read_text().replace("vt 0.9 0.9\nvt 0.8 0.9\nvt 0.8 0.8\n", "vt 1.9 -0.1\nvt 1.8 -0.1\nvt 1.8 -0.2\n")
    path.write_text(text)
    mesh = Mesh.from_obj(path, flip_y=False)
    np.testing.assert_array_equal(mesh.colors[1], (0, 255, 0))


def test_from_obj_bad_texture_coordinate_is_skipped(tmp_path):
    path = _write_textured_model(tmp_path)
    path.write_text(path.read_text().replace("vt 0.1 0.9\n", "vt nope 0.9\n"))
    mesh = Mesh.from_obj(path, flip_y=False)
    np.testing.assert_array_equal(mesh.colors[0], (255, 255, 255))
    np.testing.assert_array_equal(mesh.colors[1], (0, 255, 0))
