import numpy as np

from LiquidRed import Camera, Fog, Renderer


def make_renderer(width=2, height=1):
    return Renderer(
        Camera(position=(0, 0, 0)),
        np.array([0.0, -1.0, 0.0]),
        width,
        height,
    )


def test_linear_fog_is_zero_at_near_and_one_at_far():
    fog = Fog((180, 190, 210), near=10, far=100)

    factors = fog.factor(np.array([10, 55, 100]))

    np.testing.assert_allclose(factors, [0.0, 0.5, 1.0])


def test_linear_fog_clamps_outside_distance_range():
    fog = Fog((180, 190, 210), near=10, far=100)

    factors = fog.factor(np.array([0, 5, 150]))

    np.testing.assert_allclose(factors, [0.0, 0.0, 1.0])


def test_exponential_fog_uses_density():
    fog = Fog((180, 190, 210), density=0.02)

    expected = 1.0 - np.exp(-0.02 * 100)

    assert np.isclose(fog.factor(100), expected)


def test_renderer_blends_rgb_using_depth():
    renderer = make_renderer()
    renderer.fog = Fog((180, 190, 210), near=10, far=100)

    renderer.color[0, 0] = (20, 40, 60)
    renderer.z_buffer[0, 0] = 55

    image = renderer.to_image()

    np.testing.assert_array_equal(image[0, 0], (100, 115, 135))


def test_fog_does_not_change_pixels_without_depth():
    renderer = make_renderer()
    renderer.fog = Fog((180, 190, 210), near=10, far=100)

    renderer.color[0, 0] = (20, 40, 60)
    renderer.color[0, 1] = (30, 50, 70)
    renderer.z_buffer[0, 0] = 55
    # The second pixel has infinite depth, like the background.

    image = renderer.to_image()

    np.testing.assert_array_equal(image[0, 1], (30, 50, 70))


def test_fog_does_not_change_hud_pixels():
    renderer = make_renderer()
    renderer.fog = Fog((180, 190, 210), near=10, far=100)

    renderer.color[0, 0] = (20, 40, 60)
    renderer.color[0, 1] = (20, 40, 60)
    renderer.z_buffer[:] = 55
    renderer.overlay_mask = np.array([[True, False]])

    image = renderer.to_image()

    np.testing.assert_array_equal(image[0, 0], (20, 40, 60))
    np.testing.assert_array_equal(image[0, 1], (100, 115, 135))


def test_disabled_fog_preserves_original_rgb_buffer():
    renderer = make_renderer()
    renderer.color[0, 0] = (20, 40, 60)
    renderer.z_buffer[0, 0] = 55

    image = renderer.to_image()

    np.testing.assert_array_equal(image, renderer.color)