"""
Star Lane: an arcade space shooter. Run: python examples/games/star_lane.py

Fly down a lane of meteors and raider ships. Arrow keys or WASD move the ship, Space fires,
Esc quits. Shooting meteors scores 10, raiders 50; crystals score 100 and recharge one
shield. The lane speeds up the longer you survive. Models from Kenney's Space Kit (CC0).
"""

import numpy as np
from kit import FakeInput, banner, model, place

from LiquidRed import Camera, Fog, Light, ParticleEmitter, Renderer

W, H = 320, 200
LANE_X, LANE_TOP, LANE_BOTTOM = 7.0, -5.0, 0.5  # up is -y
SPAWN_Z, GONE_Z = 80.0, -5.0
SHIP_SPEED = 9.0
SHOT_SPEED, SHOT_COOLDOWN = 70.0, 0.16
MAX_SHIELD = 3

SKY = [(0.0, (4, 3, 14)), (0.55, (18, 10, 40)), (1.0, (40, 16, 52))]


class Thing:
    """Anything flying down the lane: a meteor, raider, crystal or shot."""

    def __init__(self, kind, position, velocity, radius, spin=0.0, scale=1.0):
        self.kind = kind
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.radius = radius
        self.spin = spin
        self.scale = scale
        self.angle = 0.0
        self.age = 0.0
        self.cooldown = 1.5


class Game:
    """Game state and rules. ``update`` reads input, ``draw`` renders a frame."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.ship_mesh = model("space-kit", "craft_speederA")
        self.raider_mesh = model("space-kit", "craft_racer")
        self.meteor_meshes = [model("space-kit", "meteor_detailed"), model("space-kit", "meteor_half")]
        self.crystal_mesh = model("space-kit", "rock_crystalsLargeA")
        self.sparks = ParticleEmitter.sparks(600, seed=seed)
        self.stars = np.column_stack(
            [
                self.rng.uniform(-40, 40, 220),
                self.rng.uniform(-28, 18, 220),
                self.rng.uniform(5, SPAWN_Z + 20, 220),
            ]
        )
        self.reset()
        self.state = "title"

    def reset(self):
        self.state = "playing"
        self.ship = np.array([0.0, -1.5, 0.0])
        self.ship_velocity = np.zeros(3)
        self.shield = MAX_SHIELD
        self.score = 0
        self.time = 0.0
        self.things = []
        self.shot_timer = 0.0
        self.spawn_timer = 0.0
        self.hurt_timer = 0.0

    @property
    def lane_speed(self):
        return 22.0 + 1.2 * self.time

    # ----- rules -----

    def update(self, dt, controls):
        self.sparks.update(dt)
        self.stars[:, 2] -= (self.lane_speed if self.state == "playing" else 12.0) * dt
        self.stars[self.stars[:, 2] < 5, 2] += SPAWN_Z + 15

        if self.state != "playing":
            if controls.just_pressed("j"):
                self.reset()
            return

        self.time += dt
        self.hurt_timer = max(0.0, self.hurt_timer - dt)
        self.move_ship(dt, controls)

        self.shot_timer -= dt
        if controls.held("j") and self.shot_timer <= 0:
            self.shot_timer = SHOT_COOLDOWN
            for side in (-0.75, 0.75):
                self.things.append(Thing("shot", self.ship + (side, 0.1, 1.2), (0, 0, SHOT_SPEED), 0.35))

        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self.spawn()
            self.spawn_timer = max(0.12, 0.38 - self.time * 0.004) * self.rng.uniform(0.6, 1.4)

        for thing in self.things:
            thing.age += dt
            thing.angle += thing.spin * dt
            thing.position += thing.velocity * dt
            if thing.kind == "raider":
                thing.position[0] += np.cos(thing.age * 2.0) * 4.0 * dt
                thing.cooldown -= dt
                if thing.cooldown <= 0 and 8 < thing.position[2] < 55:
                    thing.cooldown = self.rng.uniform(1.2, 2.2)
                    aim = self.ship - thing.position
                    self.things.append(Thing("bolt", thing.position, aim / np.linalg.norm(aim) * 30.0, 0.4))

        self.collide()
        self.things = [t for t in self.things if GONE_Z < t.position[2] < SPAWN_Z + 30 and t.radius > 0]

    def move_ship(self, dt, controls):
        wanted = np.zeros(3)
        if controls.held("left") or controls.held("a"):
            wanted[0] -= 1
        if controls.held("right") or controls.held("d"):
            wanted[0] += 1
        if controls.held("up") or controls.held("w"):
            wanted[1] -= 1
        if controls.held("down") or controls.held("s"):
            wanted[1] += 1
        # Ease toward the wanted velocity, so the ship drifts and banks instead of snapping.
        self.ship_velocity += (wanted * SHIP_SPEED - self.ship_velocity) * min(1.0, 8.0 * dt)
        self.ship += self.ship_velocity * dt
        self.ship[0] = np.clip(self.ship[0], -LANE_X, LANE_X)
        self.ship[1] = np.clip(self.ship[1], LANE_TOP, LANE_BOTTOM)

    def spawn(self):
        x = self.rng.uniform(-LANE_X - 2, LANE_X + 2)
        y = self.rng.uniform(LANE_TOP - 1, LANE_BOTTOM + 1)
        roll = self.rng.random()
        speed = self.lane_speed
        if roll < 0.12 and self.time > 6:
            self.things.append(Thing("raider", (x, y, SPAWN_Z), (0, 0, -speed * 0.55), 1.1))
        elif roll < 0.2:
            self.things.append(Thing("crystal", (x, y, SPAWN_Z), (0, 0, -speed), 0.9, spin=2.0))
        else:
            scale = self.rng.uniform(2.4, 5.0)
            meteor = Thing(
                "meteor",
                (x, y, SPAWN_Z),
                (0, 0, -speed * self.rng.uniform(0.9, 1.15)),
                0.36 * scale,
                spin=self.rng.uniform(-2, 2),
                scale=scale,
            )
            meteor.shape = int(self.rng.integers(2))
            self.things.append(meteor)

    def collide(self):
        shots = [t for t in self.things if t.kind == "shot"]
        targets = [t for t in self.things if t.kind in ("meteor", "raider")]
        for shot in shots:
            for target in targets:
                if target.radius > 0 and np.linalg.norm(shot.position - target.position) < target.radius + shot.radius:
                    shot.radius = 0
                    target.radius = 0
                    self.score += 50 if target.kind == "raider" else 10
                    self.sparks.emit(40 if target.kind == "raider" else 25, target.position, velocity_spread=9)
                    break

        for thing in self.things:
            if thing.kind == "shot" or thing.radius <= 0:
                continue
            if np.linalg.norm(thing.position - self.ship) < thing.radius + 0.9:
                thing.radius = 0
                if thing.kind == "crystal":
                    self.score += 100
                    self.shield = min(MAX_SHIELD, self.shield + 1)
                elif self.hurt_timer == 0:
                    self.shield -= 1
                    self.hurt_timer = 1.0
                    self.sparks.emit(50, self.ship, velocity_spread=7)
                    if self.shield <= 0:
                        self.state = "over"

    # ----- drawing -----

    def draw(self, renderer):
        camera = renderer.camera
        camera.position = (self.ship[0] * 0.8, self.ship[1] * 0.7 - 2.4, -8.0)
        camera.look_at((self.ship[0] * 0.75, self.ship[1] * 0.6 - 0.8, 12.0))

        renderer.clear_grid()
        renderer.draw_sky(SKY, horizon=False)
        self.draw_stars(renderer)

        for thing in self.things:
            if thing.kind == "meteor":
                mesh = self.meteor_meshes[thing.shape]
                transform = place(*thing.position, yaw=thing.angle, scale=thing.scale)
                transform.rotation = (thing.angle, thing.angle * 0.7, 0.0)
                renderer.draw_mesh(mesh, transform=transform, cull="back")
            elif thing.kind == "raider":
                renderer.draw_mesh(
                    self.raider_mesh, transform=place(*thing.position, yaw=np.pi, scale=1.4), cull="back"
                )
            elif thing.kind == "crystal":
                renderer.draw_mesh(self.crystal_mesh, transform=place(*thing.position, yaw=thing.angle, scale=1.6))
            else:
                self.draw_bolt(renderer, thing)

        if self.state != "over" and int(self.hurt_timer * 10) % 2 == 0:
            bank = -self.ship_velocity[0] * 0.035
            transform = place(*self.ship)
            transform.rotation = (0.0, self.ship_velocity[1] * 0.02, bank)
            renderer.draw_mesh(self.ship_mesh, transform=transform, cull="back")

        self.sparks.draw(renderer)
        self.draw_hud(renderer)

    def draw_stars(self, renderer):
        size = 0.09
        stars = self.stars
        corners = np.stack([stars, stars + (size, 0, 0), stars + (0, size, 0)], axis=1)
        colors = np.full((len(stars), 3), 210, dtype=np.uint8)
        renderer.draw_triangles(corners, colors)

    def draw_bolt(self, renderer, thing):
        p = thing.position
        color = (120, 255, 200) if thing.kind == "shot" else (255, 80, 60)
        length = 1.6 if thing.kind == "shot" else 0.6
        w = 0.08 if thing.kind == "shot" else 0.25
        a, b = p - (0, 0, length / 2), p + (0, 0, length / 2)
        quads = np.array(
            [
                [a + (-w, 0, 0), b + (-w, 0, 0), b + (w, 0, 0)],
                [a + (-w, 0, 0), b + (w, 0, 0), a + (w, 0, 0)],
                [a + (0, -w, 0), b + (0, -w, 0), b + (0, w, 0)],
                [a + (0, -w, 0), b + (0, w, 0), a + (0, w, 0)],
            ]
        )
        renderer.draw_triangles(quads, np.array([color] * 4, dtype=np.uint8))

    def draw_hud(self, renderer):
        renderer.begin_overlay()
        renderer.draw_text(6, 6, f"SCORE {self.score:05d}", (255, 230, 120), scale=2, shadow=(0, 0, 0))
        renderer.draw_text(W - 6, 6, "SHIELD", (150, 220, 255), scale=1, shadow=(0, 0, 0), anchor="right")
        renderer.draw_bar(W - 60, 14, 54, 5, self.shield / MAX_SHIELD, (90, 200, 255), (30, 40, 70))
        if self.state == "title":
            banner(renderer, ["STAR LANE", "", "ARROWS MOVE  SPACE FIRES", "PRESS SPACE"], scale=2)
        elif self.state == "over":
            banner(renderer, ["GAME OVER", f"SCORE {self.score}", "SPACE TO FLY AGAIN"], scale=2)


def make_renderer():
    camera = Camera(position=(0, -2.6, -8.5), fov=70)
    renderer = Renderer(camera, Light((-0.4, -0.8, -0.6), ambient=0.35), W, H, near=0.3)
    renderer.fog = Fog((26, 12, 46), near=45, far=SPAWN_Z)
    return renderer


def main():
    from LiquidRed.gui import Window

    renderer = make_renderer()
    game = Game()
    window = Window(renderer, title="Star Lane | arrows move, Space fires, Esc quits", scale=3, fps=60)
    try:
        while window.poll():
            dt = min(0.05, window.tick())  # tick() waits for the frame cap and returns the frame time
            game.update(dt, window)
            game.draw(renderer)
            window.present()
    finally:
        window.close()


def demo_frames(frames=240, seed=1):
    """Play a scripted run without a window and yield each rendered renderer (for tests and screenshots)."""
    renderer = make_renderer()
    game = Game(seed=seed)
    controls = FakeInput()
    for frame in range(frames):
        controls.taps = {"j"} if frame == 0 else set()
        controls.pressed = {"j", "left" if (frame // 50) % 2 else "right", "up" if (frame // 35) % 2 else "down"}
        game.update(1 / 30, controls)
        game.draw(renderer)
        yield game, renderer


if __name__ == "__main__":
    main()
