"""
Kart Dash: a three-lap kart race. Run: python examples/games/kart_dash.py

Up/W accelerates, Down/S brakes and reverses, Left/Right or A/D steer, Esc quits. Grass slows
you down. Beat the two rival karts to the line. Karts from Kenney's Car Kit, scenery from
Kenney's Racing Kit (both CC0).
"""

import numpy as np
from kit import FakeInput, banner, merge, model, place

from LiquidRed import Camera, Fog, Light, Mesh, Renderer

W, H = 320, 200
ROAD_WIDTH = 9.0
LAPS = 3
SAMPLES = 360
CHUNK = 20  # track samples per scenery piece
KART_SCALE = 1.7
MAX_SPEED, GRASS_SPEED = 26.0, 9.0
SKY = [(0.0, (120, 180, 255)), (0.45, (190, 225, 255)), (0.5, (220, 236, 245)), (1.0, (220, 236, 245))]


def cross2(a, b):
    """z of the cross product of two 2D vectors: positive when b turns left of a."""
    return a[0] * b[1] - a[1] * b[0]


def track_points(samples=SAMPLES):
    """A closed, wavy loop: the centre line of the road, as (x, z) points."""
    t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    radius = 70 + 16 * np.sin(2 * t) + 10 * np.sin(3 * t + 1.0) + 6 * np.cos(5 * t)
    return np.column_stack([radius * np.cos(t) * 1.25, radius * np.sin(t)])


def strip(left, right, colors, y=0.0, closed=True):
    """Faces for a ribbon between two edge lines, one quad (two triangles) per segment."""
    n = len(left)
    vertices = np.concatenate(
        [
            np.column_stack([left[:, 0], np.full(n, y), left[:, 1]]),
            np.column_stack([right[:, 0], np.full(n, y), right[:, 1]]),
        ]
    )
    faces = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        # Winding chosen so the front faces up (-y).
        faces.append((i, n + i, n + j))
        faces.append((i, n + j, j))
    return Mesh(vertices, np.array(faces), colors=np.repeat(colors[: len(faces) // 2], 2, axis=0))


def quad(corners, color, y=0.0):
    """One flat quad from four (x, z) corners in order, facing up."""
    vertices = np.array([(x, y, z) for x, z in corners], dtype=float)
    return Mesh(vertices, np.array([(0, 1, 2), (0, 2, 3)]), colors=np.array(color, dtype=np.uint8))


class Kart:
    def __init__(self, mesh, progress, offset, top_speed):
        self.mesh = mesh
        self.position = np.zeros(3)
        self.heading = 0.0
        self.speed = 0.0
        self.progress = progress  # samples travelled along the centre line, counting laps
        self.offset = offset  # rivals: sideways offset from the centre line
        self.top_speed = top_speed
        self.finished_at = None

    @property
    def lap(self):
        return int(self.progress // SAMPLES) + 1


class Game:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.center = track_points()
        tangent = np.roll(self.center, -1, axis=0) - np.roll(self.center, 1, axis=0)
        self.tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        self.normal = np.column_stack([-self.tangent[:, 1], self.tangent[:, 0]])  # points left of travel
        self.scenery = self.build_scenery()
        self.kart_meshes = [model("car-kit", name) for name in ("kart-oobi", "kart-oopi", "kart-ooli")]
        self.reset()
        self.state = "title"

    # ----- the world -----

    def build_scenery(self):
        c, n = self.center, self.normal
        half = ROAD_WIDTH / 2
        stripes = (np.arange(SAMPLES) // 3) % 2
        road_colors = np.where(stripes[:, None] == 0, (78, 80, 88), (84, 86, 94)).astype(np.uint8)
        kerb_colors = np.where(stripes[:, None] == 0, (220, 40, 40), (245, 245, 245)).astype(np.uint8)
        parts = []
        for start in range(0, SAMPLES, CHUNK):
            # The road in pieces of CHUNK samples, one sample longer so pieces join up.
            idx = np.arange(start, start + CHUNK + 1) % SAMPLES
            for left, right, colors, y in (
                (c + n * half, c - n * half, road_colors, -0.02),
                (c + n * (half + 1.0), c + n * half, kerb_colors, -0.03),
                (c - n * half, c - n * (half + 1.0), kerb_colors, -0.03),
            ):
                parts.append((strip(left[idx], right[idx], colors[idx], y=y, closed=False), place(0, 0, 0)))
        # Chequered start line across the road at sample 0.
        squares, size = 8, ROAD_WIDTH / 8
        t0, n0 = self.tangent[0], n[0]
        for k in range(squares):
            for row in range(2):
                corner = c[0] + n0 * (half - k * size) + t0 * row * size
                corners = [corner, corner - n0 * size, corner - n0 * size + t0 * size, corner + t0 * size]
                color = (20, 20, 20) if (k + row) % 2 else (245, 245, 245)
                parts.append((quad(corners, color, y=-0.05), place(0, 0, 0)))

        # Grandstands and banner towers by the start, trees and barriers around the loop.
        heading0 = np.arctan2(self.tangent[0, 0], self.tangent[0, 1])
        for along in (-12, -4, 4, 12):
            p = c[0] + self.tangent[0] * along - n[0] * (half + 7)
            parts.append((model("racing-kit", "grandStand"), place(p[0], 0, p[1], yaw=heading0 + np.pi / 2, scale=4.0)))
        for side, name in ((1, "bannerTowerRed"), (-1, "bannerTowerGreen")):
            p = c[0] + n[0] * side * (half + 2.0)
            parts.append((model("racing-kit", name), place(p[0], 0, p[1], yaw=heading0, scale=5.0)))

        trees = [model("racing-kit", "treeLarge"), model("racing-kit", "treeSmall")]
        for i in range(0, SAMPLES, 5):
            for side in (1, -1):
                if self.rng.random() < 0.45:
                    dist = half + self.rng.uniform(6, 22)
                    p = c[i] + n[i] * side * dist
                    if np.min(np.linalg.norm(c - p, axis=1)) > half + 4:  # keep trees off the road
                        tree = trees[int(self.rng.integers(2))]
                        parts.append(
                            (tree, place(p[0], 0, p[1], yaw=self.rng.uniform(0, 6.3), scale=self.rng.uniform(4, 6)))
                        )
        for i in range(0, SAMPLES, 3):
            # Barriers on the outside of tight bends.
            bend = cross2(self.tangent[i], self.tangent[(i + 6) % SAMPLES])
            if abs(bend) > 0.06:
                side = -np.sign(bend)
                p = c[i] + n[i] * side * (half + 2.2)
                heading = np.arctan2(self.tangent[i, 0], self.tangent[i, 1])
                name = "barrierRed" if (i // 3) % 2 else "barrierWhite"
                parts.append((model("racing-kit", name), place(p[0], 0, p[1], yaw=heading + np.pi / 2, scale=6.0)))
        return self.chunk(parts)

    def chunk(self, parts):
        """
        Group scenery into pieces along the track, each merged into one mesh.

        ``draw`` skips pieces behind the camera, so only about half the scenery is
        drawn each frame.
        """
        groups = {}
        for mesh, transform in parts:
            centre = transform.to_world(mesh.vertices).mean(axis=0)
            sample = int(np.argmin(np.linalg.norm(self.center - centre[[0, 2]], axis=1)))
            groups.setdefault(sample // CHUNK, []).append((mesh, transform))
        chunks = []
        for group in groups.values():
            mesh = merge(group)
            centre = mesh.vertices.mean(axis=0)
            radius = float(np.linalg.norm(mesh.vertices - centre, axis=1).max())
            chunks.append((mesh, centre, radius))
        return chunks

    def reset(self):
        self.state = "countdown"
        self.clock = -3.0
        self.player = Kart(self.kart_meshes[0], 0.0, 0.0, MAX_SPEED)
        self.rivals = [Kart(self.kart_meshes[1], 0.0, 1.8, 28.0), Kart(self.kart_meshes[2], 0.0, -1.8, 26.5)]
        for kart, side, back in ((self.player, 0.0, -3.0), (self.rivals[0], 2.2, -8.0), (self.rivals[1], -2.2, -8.0)):
            p = self.center[0] + self.tangent[0] * back + self.normal[0] * side
            kart.position = np.array([p[0], 0.0, p[1]])
            kart.heading = np.arctan2(self.tangent[0, 0], self.tangent[0, 1])
            kart.progress = back / 2.0  # a little behind the line

    def nearest_sample(self, position, hint):
        """Closest centre-line sample, searching near the last known one."""
        window = (int(hint) + np.arange(-20, 21)) % SAMPLES
        d = np.linalg.norm(self.center[window] - position[[0, 2]], axis=1)
        return int(window[np.argmin(d)]), float(d.min())

    # ----- rules -----

    def update(self, dt, controls):
        if self.state == "title":
            if controls.just_pressed("j") or controls.just_pressed("up"):
                self.reset()
            return
        if self.state == "finished":
            if controls.just_pressed("j"):
                self.reset()
            return

        self.clock += dt
        if self.state == "countdown" and self.clock >= 0:
            self.state = "racing"
        if self.state == "racing":
            self.drive_player(dt, controls)
            for rival in self.rivals:
                self.drive_rival(rival, dt)
            for kart in [self.player, *self.rivals]:
                if kart.finished_at is None and kart.progress >= LAPS * SAMPLES:
                    kart.finished_at = self.clock
            if self.player.finished_at is not None:
                self.state = "finished"

    def drive_player(self, dt, controls):
        kart = self.player
        sample, distance = self.nearest_sample(kart.position, kart.progress % SAMPLES)
        on_grass = distance > ROAD_WIDTH / 2 + 1.0
        top = GRASS_SPEED if on_grass else kart.top_speed

        if controls.held("up") or controls.held("w"):
            kart.speed += 18.0 * dt
        elif controls.held("down") or controls.held("s"):
            kart.speed -= 30.0 * dt if kart.speed > 0 else 10.0 * dt
        else:
            kart.speed -= np.sign(kart.speed) * min(abs(kart.speed), 6.0 * dt)
        if kart.speed > top:
            kart.speed = max(top, kart.speed - 40.0 * dt)
        kart.speed = max(kart.speed, -6.0)

        steer = (controls.held("right") or controls.held("d")) - (controls.held("left") or controls.held("a"))
        grip = min(1.0, abs(kart.speed) / 8.0)
        kart.heading += steer * 2.1 * grip * np.sign(kart.speed or 1) * dt
        kart.position += np.array([np.sin(kart.heading), 0.0, np.cos(kart.heading)]) * kart.speed * dt
        self.advance(kart, sample)

    def drive_rival(self, kart, dt):
        # Rivals aim a few samples ahead on their line, slowing a little in bends.
        here = int(kart.progress) % SAMPLES
        ahead = (here + 8) % SAMPLES
        target = self.center[ahead] + self.normal[ahead] * kart.offset
        to_target = target - kart.position[[0, 2]]
        wanted = np.arctan2(to_target[0], to_target[1])
        turn = (wanted - kart.heading + np.pi) % (2 * np.pi) - np.pi
        kart.heading += np.clip(turn, -2.5 * dt, 2.5 * dt)
        bend = abs(cross2(self.tangent[here], self.tangent[(here + 12) % SAMPLES]))
        wanted_speed = kart.top_speed * (1.0 - min(0.15, bend))
        kart.speed += np.clip(wanted_speed - kart.speed, -25 * dt, 12 * dt)
        kart.position += np.array([np.sin(kart.heading), 0.0, np.cos(kart.heading)]) * kart.speed * dt
        sample, _ = self.nearest_sample(kart.position, here)
        self.advance(kart, sample)

    @staticmethod
    def advance(kart, sample):
        """Update lap progress from the nearest sample, allowing for wrapping past the line."""
        current = kart.progress % SAMPLES
        step = (sample - current + SAMPLES / 2) % SAMPLES - SAMPLES / 2
        kart.progress += step

    def place_of(self, kart):
        racers = sorted(
            [self.player, *self.rivals], key=lambda k: (k.finished_at is None, k.finished_at or -k.progress)
        )
        return racers.index(kart) + 1

    # ----- drawing -----

    def draw(self, renderer):
        kart = self.player
        forward = np.array([np.sin(kart.heading), 0.0, np.cos(kart.heading)])
        camera = renderer.camera
        camera.position = tuple(kart.position - forward * 10.0 + (0, -5.5, 0))
        camera.look_at(tuple(kart.position + forward * 9.0 + (0, -1.0, 0)))

        renderer.clear_grid()
        renderer.draw_sky(SKY)
        renderer.draw_plane_xz(-160, 160, -140, 140, 0.0, color=(96, 168, 76))
        eye = np.array(camera.position)
        for mesh, centre, radius in self.scenery:
            ahead = np.dot(centre - eye, forward)
            if ahead > -radius and np.linalg.norm(centre - eye) - radius < 160:
                renderer.draw_mesh(mesh, cull="back")
        for k in [self.player, *self.rivals]:
            renderer.draw_shadow(tuple(k.position), 2.2, darkness=0.45, segments=10)
            renderer.draw_mesh(k.mesh, transform=place(*k.position, yaw=k.heading, scale=KART_SCALE), cull="back")
        self.draw_hud(renderer)

    def draw_hud(self, renderer):
        renderer.begin_overlay()
        lap = min(max(self.player.lap, 1), LAPS)
        clock = max(0.0, self.clock)
        renderer.draw_text(6, 6, f"LAP {lap}/{LAPS}", (255, 255, 255), scale=2, shadow=(0, 0, 0))
        renderer.draw_text(6, 22, f"{int(clock // 60)}:{clock % 60:05.2f}", (255, 230, 120), scale=1, shadow=(0, 0, 0))
        place_name = {1: "1ST", 2: "2ND", 3: "3RD"}[self.place_of(self.player)]
        renderer.draw_text(W - 6, 6, place_name, (255, 220, 80), scale=3, shadow=(0, 0, 0), anchor="right")
        renderer.draw_text(
            W - 6,
            H - 12,
            f"{abs(self.player.speed) * 3.6:3.0f} KM/H",
            (255, 255, 255),
            shadow=(0, 0, 0),
            anchor="right",
        )
        markers = [
            (*k.position[[0, 2]], color)
            for k, color in zip(
                [*self.rivals, self.player], [(230, 90, 220), (90, 200, 255), (255, 230, 60)], strict=True
            )
        ]
        loop = np.vstack([self.center[::6], self.center[:1]])
        renderer.draw_panel(4, H - 58, 72, 54, (20, 40, 24), border=(140, 190, 140))
        renderer.draw_minimap(loop, 6, H - 56, 68, 50, markers, color=(200, 200, 210))

        if self.state == "title":
            banner(renderer, ["KART DASH", "", "UP TO DRIVE  LEFT RIGHT STEER", "PRESS SPACE"], scale=2)
        elif self.state == "countdown":
            banner(renderer, [str(int(-self.clock) + 1)], (255, 230, 80), scale=5)
        elif self.state == "racing" and self.clock < 1.0:
            banner(renderer, ["GO!"], (120, 255, 120), scale=5)
        elif self.state == "finished":
            t = self.player.finished_at
            banner(
                renderer,
                [f"FINISHED {place_name}", f"TIME {int(t // 60)}:{t % 60:05.2f}", "SPACE TO RACE AGAIN"],
                scale=2,
            )


def make_renderer():
    camera = Camera(position=(0, -4, -10), fov=70)
    renderer = Renderer(camera, Light((-0.5, -1.0, -0.4), ambient=0.4), W, H, near=0.3)
    renderer.fog = Fog((220, 236, 245), near=60, far=150)
    return renderer


def main():
    from LiquidRed.gui import Window

    renderer = make_renderer()
    game = Game(seed=7)
    window = Window(renderer, title="Kart Dash | Up drives, Left/Right steer, Esc quits", scale=3, fps=60)
    try:
        while window.poll():
            dt = min(0.05, window.tick())
            game.update(dt, window)
            game.draw(renderer)
            window.present()
    finally:
        window.close()


def demo_frames(frames=600, seed=7):
    """Race with a simple autopilot that steers toward the centre line (for tests and screenshots)."""
    renderer = make_renderer()
    game = Game(seed=seed)
    controls = FakeInput()
    for frame in range(frames):
        controls.taps = {"j"} if frame == 0 else set()
        controls.pressed = {"up"}
        kart = game.player
        sample, _ = game.nearest_sample(kart.position, kart.progress % SAMPLES)
        target = game.center[(sample + 10) % SAMPLES] - kart.position[[0, 2]]
        turn = (np.arctan2(target[0], target[1]) - kart.heading + np.pi) % (2 * np.pi) - np.pi
        if turn > 0.05:
            controls.pressed.add("right")
        elif turn < -0.05:
            controls.pressed.add("left")
        game.update(1 / 30, controls)
        game.draw(renderer)
        yield game, renderer


if __name__ == "__main__":
    main()
