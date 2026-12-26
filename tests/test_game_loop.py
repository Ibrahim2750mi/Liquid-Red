from unittest.mock import Mock

import pytest

pytest.importorskip("sdl2")

from LiquidRed.gui import GameLoop  # noqa: E402


@pytest.fixture
def window():
    window = Mock()
    window.poll.return_value = True
    return window

def test_game_loop_uses_fixed_timestep(window):
    window.tick.return_value = 1 / 30

    loop = GameLoop(window, step=1 / 60)

    updates, dt, alpha = next(loop)

    assert updates == 2
    assert dt == pytest.approx(1 / 60)
    assert alpha == pytest.approx(0)

def test_game_loop_clamps_long_frame(window):
    window.tick.return_value = 2.0

    loop = GameLoop(window, step=1 / 60)

    updates, dt, alpha = next(loop)

    assert updates == 6
    assert dt == pytest.approx(1 / 60)
    assert alpha == pytest.approx(0)

def test_game_loop_stops_when_window_closes(window):
    window.poll.return_value = False

    loop = GameLoop(window)

    with pytest.raises(StopIteration):
        next(loop)

    window.tick.assert_not_called()

def test_game_loop_calculates_interpolation_alpha(window):
    window.tick.return_value = 1 / 40

    loop = GameLoop(window, step=1 / 60)

    updates, dt, alpha = next(loop)

    assert updates == 1
    assert dt == pytest.approx(1 / 60)
    assert alpha == pytest.approx(0.5)

def test_game_loop_gives_consistent_results_at_different_fps():
    final_positions = []
    final_velocities = []

    # Same input for all three frame rates:
    # accelerate for 30 updates, then decelerate for 30.
    scripted_inputs = [1.0] * 30 + [-1.0] * 30

    for fps in (30, 60, 144):
        window = Mock()
        window.poll.side_effect = [True] * fps + [False]
        window.tick.side_effect = [1 / fps] * fps

        loop = GameLoop(window)
        position = 0.0
        velocity = 0.0
        simulation_step = 0

        for updates, dt, _alpha in loop:
            for _ in range(updates):
                acceleration = scripted_inputs[simulation_step]

                velocity += acceleration * dt
                position += velocity * dt

                simulation_step += 1

        final_positions.append(position)
        final_velocities.append(velocity)

        assert simulation_step == 60

    assert final_positions == pytest.approx([0.25] * 3)
    assert final_velocities == pytest.approx([0.0] * 3)
