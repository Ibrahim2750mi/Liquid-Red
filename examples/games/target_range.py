"""
Target Range: a first-person shooting gallery. Run: python examples/games/target_range.py

Move the mouse (or use the arrow keys) to aim, click or press Space to fire, Esc quits.
Targets pop up from behind the crates; small ones score more, and hitting several in a row
builds a combo. You have 60 seconds. Models from Kenney's Blaster Kit (CC0).
"""

import numpy as np
from kit import FakeInput, banner, merge, model, place

from LiquidRed import Camera, Light, ParticleEmitter, Renderer
from LiquidRed.raycast import Sphere, raycast

W, H = 320, 200
ROUND_TIME = 60.0
EYE = (0.0, -1.7, 0.0)
MOUSE_SPEED, KEY_SPEED = 0.004, 1.6
TARGET_SCALE = 5.0
FIRE_COOLDOWN = 0.22
SKY = [(0.0, (90, 140, 210)), (0.5, (170, 200, 230)), (1.0, (170, 200, 230))]


class Target:
    def __init__(self, cover, small, rng):
        self.cover = cover  # (x, z) of the crate it hides behind
        self.small = small
        self.radius = (0.1 if small else 0.17) * TARGET_SCALE
        self.rise = 0.0  # 0 hidden behind the crate, 1 fully up
        self.state = "rising"
        self.timer = rng.uniform(1.4, 2.6)  # seconds it stays up
        self.slide = rng.uniform(-1.0, 1.0) * (1.5 if small else 0.8)  # sideways speed
        self.x = cover[0]

    @property
    def centre(self):
        height = 1.1 + 1.3 * self.rise
        return np.array([self.x, -height, self.cover[1]])


class Game:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.blaster = model("blaster-kit", "blaster-a")
        self.target_meshes = {False: model("blaster-kit", "target-large"), True: model("blaster-kit", "target-small")}
        self.sparks = ParticleEmitter.sparks(400, seed=seed)
        self.covers, self.scenery = self.build_range()
        self.reset()
        self.state = "title"

    def build_range(self):
        """Crates at several distances to hide targets behind, merged into one mesh."""
        crates = [model("blaster-kit", "crate-medium"), model("blaster-kit", "crate-wide")]
        covers, parts = [], []
        for row, z in enumerate((9.0, 15.0, 22.0, 30.0)):
            count = 3 + row
            for k in range(count):
                x = (k - (count - 1) / 2) * (5.0 + row * 0.6) + self.rng.uniform(-0.6, 0.6)
                covers.append((x, z))
                crate = crates[(k + row) % 2]
                parts.append((crate, place(x, 0.0, z, yaw=np.pi / 2 + self.rng.uniform(-0.15, 0.15), scale=3.2)))
        return covers, merge(parts)

    def reset(self):
        self.state = "playing"
        self.yaw, self.pitch = 0.0, 0.05
        self.time_left = ROUND_TIME
        self.targets = []
        self.spawn_timer = 0.5
        self.fire_timer = 0.0
        self.recoil = 0.0
        self.score, self.combo, self.shots, self.hits = 0, 0, 0, 0
        self.popups = []  # (text, x, y, time) floating score labels

    # ----- rules -----

    def update(self, dt, controls):
        self.sparks.update(dt)
        self.popups = [(t, x, y - 12 * dt, life - dt) for t, x, y, life in self.popups if life > dt]
        if self.state != "playing":
            if controls.just_pressed("j") and self.state == "title":
                self.reset()
            elif controls.just_pressed("j") and self.state == "over" and self.time_left < -1.0:
                self.reset()
            self.time_left -= dt
            return

        self.aim(dt, controls)
        self.time_left -= dt
        if self.time_left <= 0:
            self.state = "over"
            self.time_left = 0.0
            return

        self.spawn_timer -= dt
        busy = {t.cover for t in self.targets}
        if self.spawn_timer <= 0 and len(busy) < len(self.covers):
            cover = self.covers[int(self.rng.integers(len(self.covers)))]
            if cover not in busy:
                self.targets.append(Target(cover, small=self.rng.random() < 0.3, rng=self.rng))
            self.spawn_timer = self.rng.uniform(0.35, 0.9) * (0.6 + 0.4 * self.time_left / ROUND_TIME)

        for target in self.targets:
            if target.state == "rising":
                target.rise = min(1.0, target.rise + dt * 4.0)
                if target.rise == 1.0:
                    target.state = "up"
            elif target.state == "up":
                target.timer -= dt
                target.x += target.slide * dt
                if target.timer <= 0:
                    target.state = "falling"
            else:
                target.rise -= dt * 4.0
        missed = [t for t in self.targets if t.state == "falling" and t.rise <= 0]
        if missed:
            self.combo = 0
        self.targets = [t for t in self.targets if t.rise > 0 or t.state == "rising"]

        self.fire_timer -= dt
        self.recoil = max(0.0, self.recoil - dt * 6.0)
        if (controls.just_pressed("j") or controls.mouse.just_pressed("left")) and self.fire_timer <= 0:
            self.fire()

    def aim(self, dt, controls):
        dx, dy = controls.mouse.delta
        self.yaw += dx * MOUSE_SPEED
        self.pitch += dy * MOUSE_SPEED
        self.yaw += (
            ((controls.held("right") or controls.held("d")) - (controls.held("left") or controls.held("a")))
            * KEY_SPEED
            * dt
        )
        self.pitch += (
            ((controls.held("down") or controls.held("s")) - (controls.held("up") or controls.held("w")))
            * KEY_SPEED
            * dt
        )
        self.yaw = float(np.clip(self.yaw, -1.0, 1.0))
        self.pitch = float(np.clip(self.pitch, -0.5, 0.35))

    def fire(self):
        self.fire_timer = FIRE_COOLDOWN
        self.recoil = 1.0
        self.shots += 1
        ray = self.camera_ray
        live = [t for t in self.targets if t.state != "falling" and t.rise > 0.5]
        hit = raycast(ray.origin, ray.direction, [Sphere(tuple(t.centre), t.radius) for t in live])
        if hit is None:
            self.combo = 0
            return
        target = min(live, key=lambda t: np.linalg.norm(t.centre - np.array(hit.point)))
        self.hits += 1
        self.combo += 1
        points = (250 if target.small else 100) * min(self.combo, 5)
        self.score += points
        target.state = "falling"
        self.sparks.emit(30, hit.point, velocity_spread=5)
        self.popups.append((str(points), W // 2, H // 2 - 16, 0.8))

    @property
    def camera_ray(self):
        camera = Camera(position=EYE, yaw=self.yaw, pitch=self.pitch, fov=70)
        return camera.screen_ray(W / 2, H / 2, W, H)

    # ----- drawing -----

    def draw(self, renderer):
        camera = renderer.camera
        camera.position = EYE
        camera.yaw_angle, camera.pitch_angle = self.yaw, self.pitch

        renderer.clear_grid()
        renderer.draw_sky(SKY)
        renderer.draw_plane_xz(-40, 40, 2, 50, 0.0, color=(150, 140, 120))
        renderer.draw_mesh(self.scenery, cull="back")
        for target in self.targets:
            # The painted side of Kenney's target looks along -x; a quarter turn points it at the shooter.
            renderer.draw_mesh(
                self.target_meshes[target.small], transform=place(*target.centre, yaw=-np.pi / 2, scale=TARGET_SCALE)
            )
        self.sparks.draw(renderer)
        self.draw_blaster(renderer)
        self.draw_hud(renderer)

    def draw_blaster(self, renderer):
        """The blaster sits in front of the camera, to the lower right, and kicks back when fired."""
        yaw, pitch = self.yaw, self.pitch
        forward = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
        down = np.cross(forward, right)
        kick = 0.12 * self.recoil
        position = np.array(EYE) + forward * (0.5 - kick) + right * 0.2 + down * 0.2
        transform = place(*position, scale=0.55)
        transform.rotation = (yaw, pitch - 0.25 * self.recoil, 0.0)
        renderer.draw_mesh(self.blaster, transform=transform)

    def draw_hud(self, renderer):
        renderer.begin_overlay()
        cx, cy = W // 2, H // 2
        for x, y, w, h in ((cx - 6, cy, 4, 1), (cx + 3, cy, 4, 1), (cx, cy - 6, 1, 4), (cx, cy + 3, 1, 4)):
            renderer.draw_rect(x, y, w, h, (255, 255, 255))
        renderer.draw_text(6, 6, f"SCORE {self.score:05d}", (255, 230, 120), scale=2, shadow=(0, 0, 0))
        if self.combo > 1:
            renderer.draw_text(6, 22, f"COMBO X{min(self.combo, 5)}", (255, 140, 80), shadow=(0, 0, 0))
        renderer.draw_text(
            W - 6, 6, f"{max(0.0, self.time_left):04.1f}", (255, 255, 255), scale=2, shadow=(0, 0, 0), anchor="right"
        )
        for text, x, y, _ in self.popups:
            renderer.draw_text(x, int(y), text, (255, 240, 120), shadow=(0, 0, 0), anchor="center")
        if self.state == "title":
            banner(
                renderer, ["TARGET RANGE", "", "AIM WITH THE MOUSE", "CLICK OR SPACE TO FIRE", "PRESS SPACE"], scale=2
            )
        elif self.state == "over":
            lines = ["TIME!", f"SCORE {self.score}", f"HITS {self.hits}/{self.shots}"]
            if self.time_left < -1.0:
                lines.append("SPACE TO GO AGAIN")
            banner(renderer, lines, scale=2)


def make_renderer():
    camera = Camera(position=EYE, fov=70)
    return Renderer(camera, Light((0.3, -1.0, -0.6), ambient=0.4), W, H, near=0.05)


def main():
    from LiquidRed.gui import Window

    renderer = make_renderer()
    game = Game()
    window = Window(renderer, title="Target Range | mouse aims, click fires, Esc quits", scale=3, fps=60)
    window.set_relative_mouse(True)
    try:
        while window.poll():
            dt = min(0.05, window.tick())
            game.update(dt, window)
            game.draw(renderer)
            window.present()
    finally:
        window.close()


def demo_frames(frames=600, seed=2):
    """An aimbot plays a round without a window (for tests and screenshots)."""
    renderer = make_renderer()
    game = Game(seed=seed)
    controls = FakeInput()
    for frame in range(frames):
        controls.taps = {"j"} if frame == 0 else set()
        controls.mouse.delta = (0, 0)
        live = [t for t in game.targets if t.state == "up"]
        if live:
            # Turn toward the nearest target and fire once lined up.
            t = min(live, key=lambda t: t.cover[1])
            to = t.centre - np.array(EYE)
            yaw = np.arctan2(to[0], to[2])
            pitch = np.arctan2(to[1], np.hypot(to[0], to[2]))
            controls.mouse.delta = (
                np.clip((yaw - game.yaw) / MOUSE_SPEED, -40, 40),
                np.clip((pitch - game.pitch) / MOUSE_SPEED, -40, 40),
            )
            if abs(yaw - game.yaw) < 0.02 and abs(pitch - game.pitch) < 0.02:
                controls.taps = {"j"}
        game.update(1 / 30, controls)
        game.draw(renderer)
        yield game, renderer


if __name__ == "__main__":
    main()
