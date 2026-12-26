import tracemalloc

import numpy as np
import pytest

from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.particles import ParticleEmitter


def _emitter(n=8, **kwargs):
    """An emitter whose particles are exactly predictable (no randomness)."""
    defaults = dict(
        gravity=(0.0, 10.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        velocity_spread=0.0,
        life=1.0,
        life_spread=0.0,
        position_spread=0.0,
        color_start=(200.0, 100.0, 0.0),
        color_end=(0.0, 100.0, 200.0),
        size_start=1.0,
        size_end=0.0,
        seed=0,
    )
    defaults.update(kwargs)
    return ParticleEmitter(n, **defaults)


def test_emit_places_particles_at_position_with_given_velocity():
    emitter = _emitter()
    assert emitter.emit(3, (1.0, 2.0, 3.0), velocity=(0.0, -1.0, 0.5)) == 3
    np.testing.assert_allclose(emitter.position[:3], [[1.0, 2.0, 3.0]] * 3)
    np.testing.assert_allclose(emitter.velocity[:3], [[0.0, -1.0, 0.5]] * 3)
    assert emitter.alive_count == 3


def test_third_positional_argument_is_velocity_spread():
    emitter = _emitter(32, velocity=(0.0, -2.0, 0.0))
    emitter.emit(32, (0.0, 0.0, 0.0), 0.5)
    assert np.all(np.abs(emitter.velocity[:, 0]) <= 0.5)
    assert emitter.velocity[:, 0].std() > 0.05
    assert np.all(np.abs(emitter.velocity[:, 1] + 2.0) <= 0.5)


def test_spread_stays_inside_requested_range():
    emitter = _emitter(64, velocity_spread=(1.0, 2.0, 3.0), position_spread=0.5)
    emitter.emit(64, (10.0, 0.0, 0.0))
    assert np.all(np.abs(emitter.velocity) <= [1.0, 2.0, 3.0])
    assert np.all(np.abs(emitter.position - [10.0, 0.0, 0.0]) <= 0.5)
    assert emitter.velocity.std() > 0.1  # it is actually random


def test_ring_buffer_recycles_oldest_slots():
    emitter = _emitter(3)
    emitter.emit(2, (1.0, 0.0, 0.0))
    emitter.emit(2, (2.0, 0.0, 0.0))
    # second batch took slot 2, then wrapped around to slot 0
    np.testing.assert_allclose(emitter.position[:, 0], [2.0, 1.0, 2.0])
    assert emitter.alive_count == 3


def test_emit_more_than_pool_size_uses_whole_pool_once():
    emitter = _emitter(4)
    assert emitter.emit(10, (1.0, 1.0, 1.0)) == 4
    assert emitter.alive_count == 4


def test_emit_zero_or_negative_does_nothing():
    emitter = _emitter()
    assert emitter.emit(0, (0.0, 0.0, 0.0)) == 0
    assert emitter.emit(-3, (0.0, 0.0, 0.0)) == 0
    assert emitter.alive_count == 0


def test_update_applies_gravity_then_velocity():
    emitter = _emitter()
    emitter.emit(1, (0.0, 0.0, 0.0))
    emitter.update(0.1)
    assert emitter.velocity[0, 1] == pytest.approx(1.0)
    assert emitter.position[0, 1] == pytest.approx(0.1)
    emitter.update(0.1)
    assert emitter.velocity[0, 1] == pytest.approx(2.0)
    assert emitter.position[0, 1] == pytest.approx(0.3)


def test_update_uses_fixed_dt_by_default():
    emitter = _emitter(dt=0.05)
    emitter.emit(1, (0.0, 0.0, 0.0))
    emitter.update()
    assert emitter.life[0] == pytest.approx(0.95)


def test_particle_dies_and_is_then_frozen():
    emitter = _emitter(life=0.25)
    emitter.emit(1, (0.0, 0.0, 0.0))
    for _ in range(3):
        emitter.update(0.1)
    assert emitter.alive_count == 0
    frozen = (emitter.position.copy(), emitter.velocity.copy(), emitter.life.copy())
    for _ in range(5):
        emitter.update(0.1)
    np.testing.assert_array_equal(emitter.position, frozen[0])
    np.testing.assert_array_equal(emitter.velocity, frozen[1])
    np.testing.assert_array_equal(emitter.life, frozen[2])


def test_color_and_size_blend_over_lifetime():
    emitter = _emitter(life=1.0)
    emitter.emit(1, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(emitter.color[0], [200.0, 100.0, 0.0])
    assert emitter.size[0] == pytest.approx(1.0)
    emitter.update(0.5)  # halfway through life
    np.testing.assert_allclose(emitter.color[0], [100.0, 100.0, 100.0])
    assert emitter.size[0] == pytest.approx(0.5)
    emitter.update(0.5)  # end of life
    np.testing.assert_allclose(emitter.color[0], [0.0, 100.0, 200.0])
    assert emitter.size[0] == pytest.approx(0.0)


def test_same_seed_gives_identical_particles_and_different_seed_does_not():
    def run(seed):
        emitter = ParticleEmitter.sparks(50, seed=seed)
        for _ in range(10):
            emitter.emit(7, (0.0, 0.0, 5.0))
            emitter.update()
        return emitter

    a, b, c = run(123), run(123), run(124)
    for name in ("position", "velocity", "life", "color", "size"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.position, c.position)


def test_update_allocates_no_memory():
    emitter = ParticleEmitter.sparks(2000, seed=1)
    emitter.emit(2000, (0.0, 0.0, 5.0))
    emitter.update()
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    for _ in range(50):
        emitter.update()
    peak = tracemalloc.get_traced_memory()[1] - baseline
    tracemalloc.stop()
    one_array = emitter.position.nbytes  # 48 KB; any temporary copy would show up
    assert peak < one_array / 4


def test_emit_and_update_do_not_grow_memory_in_steady_state():
    emitter = ParticleEmitter.flame(500, seed=1)
    for _ in range(100):  # fill the pool and wrap around
        emitter.emit(10, (0.0, 0.0, 5.0))
        emitter.update()
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    for _ in range(200):
        emitter.emit(10, (0.0, 0.0, 5.0))
        emitter.update()
    growth = tracemalloc.get_traced_memory()[0] - baseline
    peak = tracemalloc.get_traced_memory()[1] - baseline
    tracemalloc.stop()
    assert growth < 2048
    assert peak < emitter.position.nbytes / 2


def test_presets_behave_as_described():
    flame = ParticleEmitter.flame(20, seed=1)
    flame.emit(20, (0.0, 0.0, 5.0))
    for _ in range(20):
        flame.update()
    assert flame.position[:, 1].max() < 0.0  # rises (up is negative y)

    sparks = ParticleEmitter.sparks(20, seed=1)
    sparks.emit(20, (0.0, 0.0, 5.0))
    first = sparks.velocity[:, 1].mean()
    for _ in range(20):
        sparks.update()
    assert sparks.velocity[:, 1].mean() > first  # gravity pulls them back down

    dust = ParticleEmitter.dust(20, seed=1)
    dust.emit(20, (0.0, 0.0, 5.0))
    before = dust.size.mean()
    for _ in range(30):
        dust.update()
    assert dust.size.mean() > before  # puffs grow


def test_preset_overrides_are_applied():
    emitter = ParticleEmitter.flame(10, seed=0, life=3.0, life_spread=0.0)
    emitter.emit(1, (0.0, 0.0, 0.0))
    assert emitter.life[0] == pytest.approx(3.0)


@pytest.mark.parametrize("bad", [0, -5, 2.5, True])
def test_invalid_pool_size_raises(bad):
    with pytest.raises(ValueError):
        ParticleEmitter(bad)


def test_invalid_arguments_raise_value_error():
    with pytest.raises(ValueError):
        ParticleEmitter(5, dt=0.0)
    with pytest.raises(ValueError):
        ParticleEmitter(5, gravity=(0.0, 1.0))
    with pytest.raises(ValueError):
        ParticleEmitter(5, color_start=(1, 2))
    emitter = _emitter()
    with pytest.raises(ValueError):
        emitter.emit(1, (0.0, 0.0))
    with pytest.raises(ValueError):
        emitter.emit(1, (0.0, float("nan"), 0.0))
    with pytest.raises(ValueError):
        emitter.emit(1, (0.0, 0.0, 0.0), life=0.0)


def _renderer():
    camera = Camera(position=(0.0, 0.0, 0.0), fov=75.0)
    renderer = Renderer(camera, np.array([0.0, 0.0, -1.0]), 64, 48)
    renderer.clear_grid(background=(0, 0, 0))
    return renderer


@pytest.mark.parametrize(("yaw", "pitch"), [(0.0, 0.0), (0.7, -0.4), (-2.5, 0.9)])
def test_draw_matches_spherical_centered_billboards(yaw, pitch):
    camera = Camera(position=(0.0, 0.0, 0.0), yaw=yaw, pitch=pitch)
    forward = (np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch))
    emitter = _emitter(size_start=1.5, size_end=0.2, life=2.0, life_spread=1.0)
    emitter.emit(40, tuple(6.0 * c for c in forward), velocity_spread=2.0, position_spread=3.0)
    for _ in range(20):
        emitter.update()

    batched = Renderer(camera, np.array([0.0, 0.0, -1.0]), 64, 48)
    batched.clear_grid(background=(0, 0, 0))
    drawn = emitter.draw(batched)

    one_by_one = Renderer(camera, np.array([0.0, 0.0, -1.0]), 64, 48)
    one_by_one.clear_grid(background=(0, 0, 0))
    expected = 0
    for i in np.flatnonzero(emitter.life > 0.0):
        r, g, b = emitter.color[i]
        size = float(emitter.size[i])
        color = (int(r), int(g), int(b))
        expected += one_by_one.draw_billboard(
            emitter.position[i], size, size, color, anchor="center", mode="spherical"
        )

    assert drawn == expected > 0
    np.testing.assert_array_equal(batched.color, one_by_one.color)
    np.testing.assert_array_equal(batched.color_mask, one_by_one.color_mask)
    np.testing.assert_allclose(batched.z_buffer, one_by_one.z_buffer, rtol=1e-12)


def test_draw_skips_particles_smaller_than_one_pixel():
    renderer = _renderer()
    emitter = _emitter(size_start=0.001, size_end=0.001)
    emitter.emit(5, (0.0, 0.0, 50.0))
    assert emitter.draw(renderer) == 0
    assert not renderer.color.any()


def test_draw_skips_dead_particles():
    renderer = _renderer()
    emitter = _emitter(life=0.1)
    emitter.emit(5, (0.0, 0.0, 8.0))
    emitter.update(0.2)
    assert emitter.draw(renderer) == 0
    assert not renderer.color.any()


def test_draw_puts_pixels_on_screen_in_particle_color():
    renderer = _renderer()
    emitter = _emitter(size_start=2.0, size_end=2.0)
    emitter.emit(1, (0.0, 0.0, 8.0))
    emitter.draw(renderer)
    lit = np.all(renderer.color == (200, 100, 0), axis=2)
    assert lit.sum() > 10
    cols = np.where(lit.any(axis=0))[0]
    assert abs((cols.min() + cols.max()) / 2 - renderer.canvas_width / 2) <= 1


def test_draw_500_particles_runs():
    renderer = _renderer()
    emitter = ParticleEmitter.flame(500, seed=3)
    emitter.emit(500, (0.0, 1.0, 10.0))
    emitter.update()
    assert 0 < emitter.draw(renderer) <= 500
