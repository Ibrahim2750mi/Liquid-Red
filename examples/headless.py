"""Render a shaded cube to frame.png without starting SDL."""

from PIL import Image

from LiquidRed import Camera, Cube, Renderer


def main():
    """Save an RGB frame in the current directory."""
    camera = Camera(position=(4, -3, -6), fov=55).look_at((0, 0, 0))
    renderer = Renderer(camera, (-0.3, -1, -0.5), 480, 320)
    renderer.clear_grid(background=(15, 24, 48))

    for face in Cube(2.5).faces:
        renderer.draw_plane(*face, color=(71, 211, 198))

    renderer.begin_overlay()
    renderer.draw_bar(16, 16, 100, 6, 0.75, (255, 184, 82), (54, 68, 96))
    Image.fromarray(renderer.to_image()).save("frame.png")


if __name__ == "__main__":
    main()
