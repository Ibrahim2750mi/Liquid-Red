import numpy as np
import pytest

from LiquidRed import Camera, Light, Mesh, Renderer, Transform
from LiquidRed.geometry import Point3d
from LiquidRed.transform import (
    compose_rigid,
    invert_rigid,
    normal_matrix,
    rotation_matrix,
    rotation_x,
    rotation_y,
    transform_normals,
    transform_points,
)


def test_default_transform_is_identity():
    t = Transform()
    assert np.allclose(t.matrix(), np.eye(4), atol=1e-12)
    assert np.allclose(t.world_matrix(), np.eye(4), atol=1e-12)


def test_wheel_parented_to_car_follows_position_and_heading():
    car_pos = np.array([10.0, 0.0, -5.0])
    heading = np.radians(37.0)
    wheel_local = np.array([1.2, 0.4, 2.0])

    car = Transform(position=car_pos, rotation=(heading, 0.0, 0.0))
    wheel = Transform(position=wheel_local, parent=car)

    expected_world = np.array([
        car_pos[0] + wheel_local[0] * np.cos(heading) + wheel_local[2] * np.sin(heading),
        car_pos[1] + wheel_local[1],
        car_pos[2] - wheel_local[0] * np.sin(heading) + wheel_local[2] * np.cos(heading),
    ])

    wheel_origin_world = transform_points(wheel.world_matrix(), np.zeros(3))
    assert np.allclose(wheel_origin_world, expected_world, atol=1e-12)

    # Moving and turning the car updates the wheel automatically
    car.position = (3.0, -1.0, 8.0)
    car.rotation = (heading + 0.5, 0.0, 0.0)
    new_h = car.rotation[0]
    expected_moved = np.array([
        3.0 + wheel_local[0] * np.cos(new_h) + wheel_local[2] * np.sin(new_h),
        -1.0 + wheel_local[1],
        8.0 - wheel_local[0] * np.sin(new_h) + wheel_local[2] * np.cos(new_h),
    ])
    assert np.allclose(wheel.to_world(np.zeros(3)), expected_moved, atol=1e-12)


def test_world_local_world_round_trip():
    root = Transform(position=(2.0, -3.0, 5.0), rotation=(0.7, -0.3, 0.2), scale=1.0)
    child = Transform(position=(-1.0, 0.5, 2.5), rotation=(-0.4, 0.6, -0.1), scale=1.0, parent=root)

    world_points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 3.0],
        [-4.5, 7.2, -1.1],
    ])
    round_tripped = child.to_world(child.to_local(world_points))
    assert np.allclose(round_tripped, world_points, atol=1e-9)

    # Also verify non-uniform scale round trip
    scaled = Transform(position=(1.0, -2.0, 4.0), rotation=(0.3, 0.2, -0.5), scale=(2.0, 0.5, 3.0), parent=root)
    assert np.allclose(scaled.to_world(scaled.to_local(world_points)), world_points, atol=1e-9)


def test_camera_view_matrix_matches_world_to_camera_and_is_rigid_inverse():
    cam = Camera(position=(3.5, -1.2, -4.0), yaw=0.45, pitch=-0.25)
    view = cam.view_matrix()

    cam_to_world = compose_rigid(rotation_matrix(cam.yaw_angle, cam.pitch_angle, 0.0), cam.position)
    assert np.allclose(view @ cam_to_world, np.eye(4), atol=1e-9)
    assert np.allclose(cam_to_world @ view, np.eye(4), atol=1e-9)

    renderer = Renderer(cam, Light(direction=(0.0, 0.0, -1.0)), 80, 40)
    world_pts = np.array([
        [0.0, 0.0, 0.0],
        [5.0, -2.0, 10.0],
        [-3.0, 4.0, 2.0],
    ])
    via_view = transform_points(view, world_pts)
    via_batch = renderer._world_to_camera_batch(world_pts)
    assert np.allclose(via_view, via_batch, atol=1e-9)

    for p, expected in zip(world_pts, via_view, strict=True):
        got = renderer.world_to_camera(Point3d(*p))
        assert np.allclose([got.x, got.y, got.z], expected, atol=1e-9)


def test_rotation_transpose_relationship():
    angle = 0.63
    ry = rotation_y(angle)
    rx = rotation_x(angle)
    cam = Camera(position=(0, 0, 0), yaw=angle, pitch=angle)

    p = np.array([1.2, -0.7, 2.3])
    yaw_pt = cam.yaw(Point3d(*p))
    pitch_pt = cam.pitch(Point3d(*p))

    assert np.allclose([yaw_pt.x, yaw_pt.y, yaw_pt.z], ry.T @ p, atol=1e-12)
    assert np.allclose([pitch_pt.x, pitch_pt.y, pitch_pt.z], rx.T @ p, atol=1e-12)


def test_normals_stay_perpendicular_under_rotation_and_non_uniform_scale():
    t = Transform(position=(1.0, 2.0, 3.0), rotation=(0.4, -0.2, 0.5), scale=(2.0, 0.5, 1.0))
    m = t.world_matrix()

    tangent_a = np.array([1.0, 0.0, 0.0])
    tangent_b = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    normal = np.cross(tangent_a, tangent_b)
    normal /= np.linalg.norm(normal)

    ta_world = m[:3, :3] @ tangent_a
    tb_world = m[:3, :3] @ tangent_b
    n_world = transform_normals(m, normal)

    assert np.isclose(np.linalg.norm(n_world), 1.0, atol=1e-12)
    assert np.isclose(np.dot(n_world, ta_world), 0.0, atol=1e-12)
    assert np.isclose(np.dot(n_world, tb_world), 0.0, atol=1e-12)

    # Pure rotation normal matrix equals upper-left 3x3 directly
    rigid = Transform(rotation=(0.5, -0.3, 0.1))
    assert np.allclose(normal_matrix(rigid.world_matrix()), rigid.world_matrix()[:3, :3], atol=1e-12)


def test_parent_cycle_and_validation_errors():
    a = Transform()
    b = Transform(parent=a)
    with pytest.raises(ValueError, match="cycle"):
        a.parent = b

    with pytest.raises(ValueError, match="cycle"):
        a.parent = a

    with pytest.raises(TypeError):
        Transform(parent="not-a-transform")

    with pytest.raises(ValueError):
        Transform(scale=0.0)

    with pytest.raises(ValueError):
        Transform(position=(1.0, 2.0))


def test_invert_rigid_matches_identity():
    t = Transform(position=(4.0, -2.0, 7.0), rotation=(1.1, -0.4, 0.8))
    m = t.matrix()
    assert np.allclose(invert_rigid(m) @ m, np.eye(4), atol=1e-12)


def test_draw_mesh_with_transform_and_parent():
    cam = Camera(position=(0.0, 0.0, -6.0))
    light = Light(direction=(0.0, 0.0, -1.0), ambient=0.2)
    renderer = Renderer(cam, light, 80, 40)
    box = Mesh.box(1.0, 1.0, 1.0)

    parent = Transform(position=(1.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0))
    child = Transform(position=(0.0, 0.0, 2.0), parent=parent)

    captured = {}
    orig = renderer._world_to_camera_batch

    def spy(verts):
        captured["verts"] = verts.copy()
        return orig(verts)

    renderer._world_to_camera_batch = spy
    renderer.draw_mesh(box, transform=child, color=(200, 100, 50))
    expected_center = np.array([1.0, 0.0, 2.0])
    assert np.allclose(captured["verts"].mean(axis=0), expected_center, atol=1e-12)

    # Also allow passing Transform directly as position
    renderer.draw_mesh(box, child, color=(200, 100, 50))
    assert np.allclose(captured["verts"].mean(axis=0), expected_center, atol=1e-12)

    # Reject passing both position and transform
    with pytest.raises(ValueError, match="not both"):
        renderer.draw_mesh(box, position=(1, 2, 3), transform=child)
