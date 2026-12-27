"""
Cave Crawler: a step-by-step dungeon crawler. Run: python examples/games/cave_crawler.py

Up/W steps forward, Down/S steps back, Left/Right or A/D turn, Esc quits. Your torch burns
down as you walk, and every gem you pick up feeds it. Collect all the gems, then find the
stone gate. The map in the corner fills in as you explore. Cave pieces from Kenney's
Modular Cave Kit (CC0).
"""

import os

import numpy as np
from kit import FakeInput, banner, merge, model, place

from LiquidRed import Camera, Fog, Light, Mesh, Renderer

W, H = 320, 200
CELL = 4.0
EYE = -1.8  # eye height (up is -y)
STEP_TIME, TURN_TIME = 0.22, 0.18
TORCH_MAX, TORCH_PER_GEM = 45.0, 15.0

# '#' rock, '.' floor, 'S' start (facing north), '*' gem, 'G' gate.
MAP = """
###############
#S..#.....#..*#
#.#.#.###.#.#.#
#.#...#*#...#.#
#.#####.#####.#
#...*.......#.#
###.#.#####.#.#
#*#.#.#...#...#
#.#.#.#.#.#####
#...#...#.....#
#.#####.#####.#
#.....#*#*..#.#
#####.#.#.#.#.#
#G........#..*#
###############
"""

DIRECTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # north, east, south, west as (dcol, drow)


def load_gem():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "gem.obj")
    return Mesh.from_obj(path, scale=0.35)


class Game:
    def __init__(self):
        self.rows = [line for line in MAP.strip().splitlines()]
        self.height, self.width = len(self.rows), len(self.rows[0])
        self.cells = self.build_cells()
        self._visible = {}
        self.gate = model("cave-kit", "gate", scale=0.9)
        self.gem = load_gem()
        self.reset()
        self.state = "title"

    def world(self, col, row):
        """Centre of a map cell in world space. North (row 0) is +z."""
        return np.array([col * CELL, 0.0, (self.height - 1 - row) * CELL])

    def visible_from(self, cell):
        """
        Open cells with a clear line of sight from ``cell``, worked out once per cell.

        A cell counts as visible if a straight line from the middle of ``cell`` to any of
        five points in it crosses only open cells.
        """
        if cell in self._visible:
            return self._visible[cell]
        x0, y0 = cell[0] + 0.5, cell[1] + 0.5
        seen = set()
        for target in self.cells:
            for fx, fy in ((0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
                x1, y1 = target[0] + fx, target[1] + fy
                steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 4) + 1
                if all(
                    self.is_open(int(x0 + (x1 - x0) * k / steps), int(y0 + (y1 - y0) * k / steps))
                    for k in range(steps + 1)
                ):
                    seen.add(target)
                    break
        self._visible[cell] = seen
        return seen

    def is_open(self, col, row):
        return 0 <= row < self.height and 0 <= col < self.width and self.rows[row][col] != "#"

    def build_cells(self):
        """One merged mesh per open cell: its floor and a wall on each side that faces rock."""
        rng = np.random.default_rng(4)
        floor = model("cave-kit", "template-floor")
        floor_detail = model("cave-kit", "template-floor-detail")
        walls = [model("cave-kit", "template-wall"), model("cave-kit", "template-wall-detail-a")]
        cells = {}
        for row in range(self.height):
            for col in range(self.width):
                if not self.is_open(col, row):
                    continue
                centre = self.world(col, row)
                parts = [(floor_detail if rng.random() < 0.4 else floor, place(*centre))]
                for dcol, drow in DIRECTIONS:
                    if not self.is_open(col + dcol, row + drow):
                        d = np.array([dcol, 0.0, -drow])  # direction toward the rock, in world space
                        # The wall piece's face looks along its local +z and its rock goes back
                        # along -z, so turn it to face back into this cell.
                        yaw = np.arctan2(-d[0], -d[2])
                        wall = walls[int(rng.random() < 0.3)]
                        parts.append((wall, place(*(centre + d * CELL / 2), yaw=yaw)))
                cells[col, row] = merge(parts)
        return cells

    def reset(self):
        self.state = "playing"
        self.gems = set()
        for row, line in enumerate(self.rows):
            for col, ch in enumerate(line):
                if ch == "S":
                    self.cell = (col, row)
                elif ch == "*":
                    self.gems.add((col, row))
                elif ch == "G":
                    self.gate_cell = (col, row)
        self.total_gems = len(self.gems)
        self.facing = 0
        self.position = self.world(*self.cell)
        self.angle = 0.0
        self.move = None  # (start position, end position, start angle, end angle, time)
        self.torch = TORCH_MAX
        self.time = 0.0
        self.seen = set()
        self.message, self.message_time = "", 0.0
        self.look_around()

    def look_around(self):
        """Mark cells in sight along the four directions as seen, for the automap."""
        col, row = self.cell
        self.seen.add((col, row))
        for dcol, drow in DIRECTIONS:
            c, r = col, row
            for _ in range(4):
                c, r = c + dcol, r + drow
                self.seen.add((c, r))
                if not self.is_open(c, r):
                    break

    # ----- rules -----

    def update(self, dt, controls):
        self.time += dt
        if self.state != "playing":
            if controls.just_pressed("j"):
                self.reset()
            return

        self.torch -= dt
        self.message_time = max(0.0, self.message_time - dt)
        if self.torch <= 0:
            self.state = "dark"
            return

        if self.move is not None:
            start, end, a0, a1, t = self.move
            t = min(1.0, t + dt / (TURN_TIME if a0 != a1 else STEP_TIME))
            ease = t * t * (3 - 2 * t)
            self.position = start + (end - start) * ease
            self.angle = a0 + (a1 - a0) * ease
            self.move = (start, end, a0, a1, t) if t < 1.0 else None
            if self.move is None:
                self.arrive()
            return

        if controls.held("left") or controls.held("a"):
            self.turn(-1)
        elif controls.held("right") or controls.held("d"):
            self.turn(1)
        elif controls.held("up") or controls.held("w"):
            self.step(1)
        elif controls.held("down") or controls.held("s"):
            self.step(-1)

    def turn(self, way):
        self.facing = (self.facing + way) % 4
        self.move = (self.position, self.position, self.angle, self.angle + way * np.pi / 2, 0.0)

    def step(self, way):
        dcol, drow = DIRECTIONS[self.facing]
        target = (self.cell[0] + dcol * way, self.cell[1] + drow * way)
        if not self.is_open(*target):
            self.say("SOLID ROCK")
            return
        self.cell = target
        self.move = (self.position, self.world(*target), self.angle, self.angle, 0.0)

    def arrive(self):
        self.look_around()
        if self.cell in self.gems:
            self.gems.discard(self.cell)
            self.torch = min(TORCH_MAX, self.torch + TORCH_PER_GEM)
            left = len(self.gems)
            self.say(f"{left} GEMS LEFT" if left else "ALL GEMS! FIND THE GATE")
        if self.cell == self.gate_cell:
            if self.gems:
                self.say("THE GATE NEEDS ALL THE GEMS")
            else:
                self.state = "won"

    def say(self, text):
        self.message, self.message_time = text, 2.0

    # ----- drawing -----

    def draw(self, renderer):
        camera = renderer.camera
        camera.position = tuple(self.position + (0, EYE, 0))
        camera.yaw_angle = self.angle
        camera.pitch_angle = 0.0

        # The torch: light from the player's view, dimming and flickering as it burns down.
        fuel = max(0.0, self.torch / TORCH_MAX)
        flicker = 0.92 + 0.08 * np.sin(self.time * 17.0) * np.sin(self.time * 5.3)
        forward = np.array([np.sin(self.angle), 0.0, np.cos(self.angle)])
        renderer.light.direction = -forward + (0, -0.6, 0)
        renderer.light.ambient = 0.18 + 0.25 * fuel * flicker
        renderer.light.color = (1.0, 0.82 * flicker, 0.6)
        renderer.fog = Fog((10, 6, 4), near=1.5, far=5.0 + 11.0 * fuel * flicker)

        renderer.clear_grid(background=(10, 6, 4))
        reach = int(renderer.fog.far / CELL) + 1
        col, row = self.cell
        eye = np.array(camera.position)
        right = np.array([np.cos(self.angle), 0.0, -np.sin(self.angle)])
        half_width = np.tan(np.radians(camera.fov) / 2)
        # While walking, the cells seen from the cell we left are drawn too.
        visible = self.visible_from(self.cell)
        if self.move is not None:
            start = self.move[0]
            visible = visible | self.visible_from((round(start[0] / CELL), self.height - 1 - round(start[2] / CELL)))
        for c, r in visible:
            if abs(c - col) > reach or abs(r - row) > reach:
                continue
            to_cell = self.world(c, r) - eye
            ahead = np.dot(to_cell, forward)
            if ahead < -CELL or abs(np.dot(to_cell, right)) > max(ahead, 0) * half_width + CELL * 1.5:
                continue  # behind us or outside the view
            renderer.draw_mesh(self.cells[c, r], cull="back")

        for gem in self.gems:
            if abs(gem[0] - col) <= reach and abs(gem[1] - row) <= reach:
                p = self.world(*gem) + (0, -1.0 + 0.15 * np.sin(self.time * 3), 0)
                renderer.draw_mesh(self.gem, transform=place(*p, yaw=self.time * 2.0), color=(80, 230, 255))
        if abs(self.gate_cell[0] - col) <= reach and abs(self.gate_cell[1] - row) <= reach:
            gate_color = None if not self.gems else (90, 80, 75)
            renderer.draw_mesh(self.gate, position=tuple(self.world(*self.gate_cell)), color=gate_color, cull="back")

        self.draw_hud(renderer, fuel)

    def draw_hud(self, renderer, fuel):
        renderer.begin_overlay()
        found = self.total_gems - len(self.gems)
        renderer.draw_text(6, 6, f"GEMS {found}/{self.total_gems}", (120, 230, 255), scale=2, shadow=(0, 0, 0))
        renderer.draw_text(6, 22, "TORCH", (255, 200, 120), shadow=(0, 0, 0))
        renderer.draw_bar(30, 22, 60, 5, fuel, (255, 170, 60), (50, 30, 20))
        self.draw_automap(renderer)
        if self.message_time > 0 and self.state == "playing":
            renderer.draw_text(
                W // 2, H - 22, self.message, (255, 255, 255), scale=1, shadow=(0, 0, 0), anchor="center"
            )
        if self.state == "title":
            banner(
                renderer,
                ["CAVE CRAWLER", "", "ARROWS TO WALK AND TURN", "GEMS FEED YOUR TORCH", "PRESS SPACE"],
                scale=2,
            )
        elif self.state == "dark":
            banner(renderer, ["YOUR TORCH WENT OUT", f"GEMS {found}/{self.total_gems}", "SPACE TO TRY AGAIN"], scale=2)
        elif self.state == "won":
            banner(
                renderer, ["YOU ESCAPED!", f"TIME {self.time:.0f} S", "SPACE TO PLAY AGAIN"], (255, 230, 120), scale=2
            )

    def draw_automap(self, renderer):
        size = 4
        x0, y0 = W - self.width * size - 6, 6
        renderer.draw_panel(
            x0 - 2, y0 - 2, self.width * size + 4, self.height * size + 4, (20, 14, 10), border=(120, 90, 60)
        )
        for c, r in self.seen:
            if self.is_open(c, r):
                color = (90, 200, 255) if (c, r) in self.gems else (130, 110, 90)
                if (c, r) == self.gate_cell:
                    color = (255, 210, 80)
                renderer.draw_rect(x0 + c * size, y0 + r * size, size, size, color)
        col, row = self.cell
        dcol, drow = DIRECTIONS[self.facing]
        renderer.draw_rect(x0 + col * size + 1, y0 + row * size + 1, 2, 2, (255, 60, 40))
        renderer.draw_rect(x0 + col * size + 1 + dcol * 2, y0 + row * size + 1 + drow * 2, 2, 2, (255, 140, 120))


def make_renderer():
    camera = Camera(position=(0, EYE, 0), fov=80)
    return Renderer(camera, Light((0, -1, 0)), W, H, near=0.2)


def main():
    from LiquidRed.gui import Window

    renderer = make_renderer()
    game = Game()
    window = Window(renderer, title="Cave Crawler | arrows walk and turn, Esc quits", scale=3, fps=60)
    try:
        while window.poll():
            dt = min(0.05, window.tick())
            game.update(dt, window)
            game.draw(renderer)
            window.present()
    finally:
        window.close()


def next_step(game):
    """Autopilot: the first cell on the shortest path to the nearest gem, or to the gate."""
    goals = game.gems or {game.gate_cell}
    came_from = {game.cell: None}
    queue = [game.cell]
    for cell in queue:
        if cell in goals:
            while came_from[cell] != game.cell:
                cell = came_from[cell]
            return cell
        for dcol, drow in DIRECTIONS:
            nxt = (cell[0] + dcol, cell[1] + drow)
            if game.is_open(*nxt) and nxt not in came_from:
                came_from[nxt] = cell
                queue.append(nxt)
    return None


def demo_frames(frames=1200, draw=True):
    """Let the autopilot play without a window (for tests and screenshots). ``draw=False`` skips rendering."""
    renderer = make_renderer()
    game = Game()
    controls = FakeInput()
    for frame in range(frames):
        controls.taps = {"j"} if frame == 0 else set()
        controls.pressed = set()
        if frame > 0 and game.state == "playing" and game.move is None:
            target = next_step(game)
            if target is not None:
                wanted = DIRECTIONS.index((target[0] - game.cell[0], target[1] - game.cell[1]))
                turn = (wanted - game.facing) % 4
                controls.pressed = {"up" if turn == 0 else "right" if turn in (1, 2) else "left"}
        game.update(1 / 30, controls)
        if draw:
            game.draw(renderer)
        yield game, renderer


if __name__ == "__main__":
    main()
