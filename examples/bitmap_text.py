"""Render bitmap text at different scales without starting SDL."""

from LiquidRed import Camera, Renderer


def main():
    """Save a frame demonstrating 3x5 bitmap text."""
    renderer = Renderer(Camera(), (0, 0, -1), 480, 240)
    renderer.clear_grid(background=(15, 24, 48))
    renderer.begin_overlay()

    for y, scale in ((24, 1), (64, 2), (128, 4)):
        renderer.draw_text(
            240,
            y,
            "HELLO 123",
            color=(255, 255, 255),
            scale=scale,
            shadow=(0, 0, 0),
            anchor="center",
        )

    renderer.save_image("bitmap_text.png")


if __name__ == "__main__":
    main()
