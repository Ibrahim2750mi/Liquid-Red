"""Smoke tests: each example game plays a short scripted run without opening a window."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

GAMES = Path(__file__).resolve().parents[1] / "examples" / "games"


@pytest.fixture(autouse=True)
def games_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(GAMES))
    yield
    for name in ("kit", "star_lane", "kart_dash", "cave_crawler", "target_range"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("name", ["star_lane", "kart_dash", "cave_crawler", "target_range"])
def test_game_plays_a_scripted_run(name):
    game_module = importlib.import_module(name)
    runs = list(game_module.demo_frames(45))
    assert len(runs) == 45
    game, renderer = runs[-1]
    assert game.state != "title"  # the scripted run starts the game
    image = renderer.to_image()
    assert image.shape == (game_module.H, game_module.W, 3)
    assert len(np.unique(image.reshape(-1, 3), axis=0)) > 20  # a real scene, not a blank frame


def test_cave_crawler_autopilot_escapes():
    cave = importlib.import_module("cave_crawler")
    for game, _ in cave.demo_frames(3000, draw=False):
        if game.state == "won":
            break
    assert game.state == "won"
    assert not game.gems
