# Contributing to LiquidRed

## Start here

### What P0, P1 and P2 mean

Every roadmap issue has exactly one priority label. To see one priority at a time, use these filtered lists: [P0 issues](https://github.com/Ibrahim2750mi/Liquid-Red/issues?q=is%3Aissue%20is%3Aopen%20label%3AP0) · [P1 issues](https://github.com/Ibrahim2750mi/Liquid-Red/issues?q=is%3Aissue%20is%3Aopen%20label%3AP1) · [P2 issues](https://github.com/Ibrahim2750mi/Liquid-Red/issues?q=is%3Aissue%20is%3Aopen%20label%3AP2) · [good first issues](https://github.com/Ibrahim2750mi/Liquid-Red/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22).

Some large issues are **split into smaller sub-issues**. The large one stays open as an overview (it starts with a "Split into smaller issues" note and shows its sub-issues at the bottom); pick one of its sub-issues instead.

| Label | Meaning | Examples |
|---|---|---|
| **P0** | **Must have.** Core renderer foundations that many other issues build on. Pick these first. | Color buffer, near-plane clipping, faster rasterizer, `Mesh`, `Transform` |
| **P1** | **Important.** Correctness fixes and features most games need. | Culling, perspective-correct depth, camera FOV, strafe fix, lighting, fog, input, game loop |
| **P2** | **Nice to have.** Game-toolkit extras built on top of the renderer. | Billboards, particles, text, HUD, collision, raycasting |

Other labels: `good first issue` marks a small, self-contained task for newcomers; `bug` means current behavior is wrong; `renderer`, `gui`, `api`, `performance`, `physics` and `headless` say which part of the code the issue touches. Milestones **M1 Core renderer**, **M2 Scene graph** and **M3 Game toolkit** group issues into larger stages.

### How to contribute

1. **Pick an issue.** Start with P0 (or a `good first issue` if you are new). If it is an overview issue that has been split, pick one of its sub-issues. Check the **Depends on** line at the top: those issues must be finished first.
2. **Claim it.** Comment on the issue that you are working on it, so two people don't build the same thing. If someone has already claimed it, pick another or offer to help them.
3. **Fork and branch from `development`.** Never work on `release`. Name the branch after the issue, for example `issue-18-near-plane-clipping`.
4. **Read the matching section of this guide** (table in [section 12](#12-known-limitations-and-where-the-roadmap-issues-touch-the-code)), then make the change with tests. Follow the checklist in [section 1](#1-quick-start-for-contributors) and the recipe in [section 13](#13-adding-a-feature-recipe-and-checklist).
5. **Open a pull request into `development`** (not `release`). Put `Closes #N` in the description so the issue closes when it is merged, and say what you tested.
6. **Respond to review.** Push fixes to the same branch; the pull request updates by itself.

The `release` branch is what the published package and the documentation website are built from. Maintainers merge `development` into `release` when a version is ready, so contributors never target it directly.

---

## About this guide

This guide has two jobs:

1. Explain **how the engine works**, step by step, so you can change it with confidence: how 3D is produced from flat numbers, how the camera turns, how light and shading work, how pixels reach the window, and how key presses reach the camera.
2. Describe the **workflow** for contributing (summarized in [Start here](#start-here) above, with details in sections 1 and 13).

Everything described in sections 2 to 12 was checked against LiquidRed **1.3.0** by reading the source and running the examples. Worked numbers in this guide are real output, so you can reproduce them.

**How to read it:** if you are new to graphics, read in order and use the glossary (section 3) whenever a word is unfamiliar. Every formula is introduced with the question it answers, each symbol is defined, and the steps are shown one at a time. If you already know graphics, jump to section 12 to see which roadmap issue touches which file.


## Contents

- [Start here: priorities and how to contribute](#start-here)

1. [Quick start for contributors](#1-quick-start-for-contributors)
2. [Map of the code](#2-map-of-the-code)
3. [Glossary](#3-glossary)
4. [Coordinate system and conventions](#4-coordinate-system-and-conventions)
5. [How we get 3D: projection](#5-how-we-get-3d-projection)
6. [How the camera turns and moves: rotation](#6-how-the-camera-turns-and-moves-rotation)
7. [How a triangle becomes pixels: rasterization](#7-how-a-triangle-becomes-pixels-rasterization)
8. [How we get light: shading](#8-how-we-get-light-shading)
9. [The window: from grid to screen](#9-the-window-from-grid-to-screen)
10. [Key input](#10-key-input)
11. [Objects](#11-objects)
12. [Known limitations and where the roadmap issues touch the code](#12-known-limitations-and-where-the-roadmap-issues-touch-the-code)
13. [Adding a feature: recipe and checklist](#13-adding-a-feature-recipe-and-checklist)

---

## 1. Quick start for contributors

**Install** the library with the window backend (the `gui` extra adds PySDL2 and bundled SDL2 binaries):

```
pip install "LiquidRed[gui]==1.3.0"
```

If you are working from a clone of the repository, use an editable install of that clone with the same extra, so your edits take effect immediately.

**Run without a screen.** SDL has a "dummy" video driver, so you can run and test everything on a server or in CI:

```
SDL_VIDEODRIVER=dummy python your_script.py
```

`Window.to_rgb()` returns the current frame as a NumPy array of shape `(height, width, 3)`, which you can save with `LiquidRed.image.save_png` or compare in a test.

**Picking an issue:** see [Start here](#start-here) for what `P0`, `P1` and `P2` mean and how to claim an issue. Each issue lists `Depends on: Issue #N` at the top; do those first, because later issues build on them.

**Before you open a pull request** (checklist):

- [ ] The change is small and focused on one issue.
- [ ] Existing behavior still works, or the old API is kept and marked *deprecated* with a warning (see glossary).
- [ ] You added tests, including the awkward cases (empty input, things behind the camera, things off screen).
- [ ] If you touched a hot path (drawing code that runs thousands of times per frame), you measured before and after (section 13).
- [ ] Docstrings follow the NumPy style used throughout the code (`Parameters`, `Returns`, `Notes`).
- [ ] If you changed a convention (which way an axis points, which way a rotation turns), you updated section 4 of this file.

---

## 2. Map of the code

The package is about 1,000 lines in seven files:

| File | Lines | What it does |
|---|---|---|
| `__init__.py` | 15 | Exports `Camera`, `Renderer`, `Cube`, `Edge`, `Object` and the `geometry` module. Loads `events` lazily (see section 10). |
| `camera.py` | 163 | `Camera`: position, yaw and pitch angles, rotation helpers, keyboard-driven movement, jumping. |
| `geometry.py` | 138 | `Point3d`, the edge function (`point_position_wrt_line`), surface normals, the brightness-to-character table. |
| `grid.py` | 305 | `Renderer`: the character grid and depth buffer, projection, and the drawing functions (line, triangle, plane). |
| `objects.py` | 140 | `Object` base class, `Edge`, and `Cube` (vertices, faces, edges, a simple collision test). |
| `events.py` | 45 | Terminal-mode keyboard input using a global `pynput` listener. |
| `gui.py` | 208 | `Window`: an SDL2 window, palettes, the character-to-color lookup table, window keyboard input, frame limiter. |

**What happens in one frame**, from a 3D point to a lit pixel:

```
world point p
   |  subtract the camera position            (section 5/6)
   |  rotate by yaw, then by pitch            (section 6)
   |  divide by depth: perspective            (section 5)
   v
screen position (x_s, y_s) + depth
   |  triangle: find the covered pixels       (section 7)
   |  depth test: is this surface the nearest so far?
   v
grid[row][col] = a character (chosen by brightness)    (section 8)
   |  Window.to_rgb: character -> color via lookup table (section 9)
   |  SDL texture -> your screen
   v
pixels
```

---

## 3. Glossary

| Term | Plain meaning |
|---|---|
| **Pixel / cell** | One dot of the picture. In LiquidRed the picture is a grid of cells, e.g. 64 wide by 32 tall, each holding one character. |
| **Rasterizing** | Working out which pixels a shape covers so they can be filled in. |
| **Triangle** | The basic shape 3D graphics are built from. Three points always lie in one flat plane, which keeps the math simple. Any surface can be made of triangles. |
| **Vertex** (plural: vertices) | A corner point of a shape. |
| **Mesh** | A 3D object made of many triangles that share vertices. |
| **Camera / eye** | The viewpoint the scene is drawn from. |
| **World space / camera space** | Two ways of writing the same position. *World space* measures from a fixed origin of the whole scene ("3 m east of the town square"). *Camera space* measures from the camera, with +z straight ahead of it ("3 m in front of me, 1 m to my right"). Before drawing, every point is converted from world space to camera space (section 6.2). |
| **Projection** | Turning 3D positions into 2D screen positions so far things look smaller. |
| **Perspective divide** | The step of projection that divides by depth (`x * F / d`), which is what makes far things small (section 5). |
| **FOV** | Field of view: how wide an angle the camera sees, in degrees. A wide FOV (about 90°) is like a wide-angle lens; a narrow one (about 30°) is like zooming in. |
| **Focal length** | In a real camera, the distance from the lens to the film. In this library, `focal_length` (`f`) plays two roles at once: together with `zoom` it sets how big things look on screen, **and** it places the eye `f` units behind `camera.z` (section 5.5). It is not a field-of-view angle (Issue [#12](https://github.com/Ibrahim2750mi/Liquid-Red/issues/12) adds one). |
| **Near plane / clipping** | An imaginary wall just in front of the camera. Clipping cuts off the parts of shapes that cross it. |
| **Culling** | Skipping things that can't be seen (back sides of solid objects, objects off screen). |
| **Depth buffer (z-buffer)** | A table remembering the distance of the nearest surface drawn so far at each pixel, so nearer things cover farther ones. |
| **Normal** | An arrow pointing straight out of a surface, used for lighting. |
| **Vector** | An arrow written as numbers: `(x, y, z)` says how far the arrow goes along each axis. It has a direction (where it points) and a length (how long it is). `(0, 0, 1)` points straight ahead (+z) and has length 1. The same three numbers can also mean a position (the arrow from the origin to that point). |
| **Unit vector** | A vector of length exactly 1, used when only the direction matters. You get one by dividing a vector by its length ("normalizing" it). |
| **Dot product** | `a . b = ax*bx + ay*by + az*bz`: one number that says how much two arrows point the same way. For unit vectors it equals the cosine of the angle between them: 1 means same direction, 0 means at right angles, -1 means opposite. |
| **Cross product** | `a x b`: takes two 3D arrows and gives a third arrow at right angles to both (section 8). For the two edges of a triangle, that third arrow is the triangle's normal. |
| **Transpose** | Flipping a matrix over its diagonal (rows become columns). For a rotation matrix, the transpose is the rotation that undoes it. |
| **Shading / Lambert** | Making surfaces brighter when they face the light and darker as they turn away. |
| **Ambient light** | A small amount of light that reaches everything, so shaded sides are not pure black. |
| **Gamma** | Screens do not show brightness in a straight line: a pixel value of 128 (half of 255) looks much darker than "half as bright". Lighting math works in true (linear) brightness, so the result has to be converted before display, roughly `screen = linear ^ (1/2.2)`. Skipping this makes shaded scenes look too dark. |
| **Fog** | Blending distant things toward a haze color. |
| **Billboard** | A flat picture that always faces the camera. |
| **Barycentric coordinates** | Three weights `(w1, w2, w3)`, one per corner, that add up to 1 and describe where a point is inside a triangle. The closer the point is to a corner, the bigger that corner's weight: at corner 1 the weights are `(1, 0, 0)`, at the centre they are `(1/3, 1/3, 1/3)`. If any weight is negative, the point is outside (section 7). |
| **Edge function** | A small formula that tells which side of a line a point is on: positive on one side, negative on the other, zero on the line (section 7.2). |
| **Winding order** | The order a triangle's corners are listed in, clockwise or counter-clockwise as seen from the camera. It decides which way the normal points, so it tells "front" from "back" (Issue [#14](https://github.com/Ibrahim2750mi/Liquid-Red/issues/14)). |
| **AABB** | Axis-aligned bounding box: a box whose sides are parallel to the x, y and z axes (it never rotates). Testing whether a point is inside it needs only comparisons (section 11). |
| **Lookup table (LUT)** | A table you index to get an answer instead of calculating it. Here: character code to color. |
| **Yaw / pitch / roll** | Turning left-right / tilting up-down / tilting sideways like a plane's wing. |
| **Radian** | An angle unit: 2 pi radians is a full turn, so 1.5708 (pi/2) is a quarter turn. |
| **Matrix** | A small table of numbers that applies a rotation or move in one step. |
| **FPS / dt** | Frames per second / the time one frame took (delta time). |
| **Hot path** | Code that runs very often, such as the triangle fill, so small slowdowns add up. |
| **Benchmark / profiler** | A repeatable speed test / a tool showing where the time goes. |
| **API** | The functions and options a library offers to its users. |
| **Deprecated** | Still works, but planned for removal; new code should use the replacement. |
| **Headless** | Running with no window or display. |
| **Texture** | An image stored on the graphics card. The window uploads each new frame into one and then shows it (section 9.2). |
| **Vsync** | Waiting for the screen's refresh before showing a new frame, so you never see half of one frame and half of the next (tearing). |

---

## 4. Coordinate system and conventions

Everything below depends on these conventions. Please read them before changing math.

| Quantity | Convention | How we know |
|---|---|---|
| **x** | grows to the **right** | screen x increases to the right; `Camera.yaw` and the strafe keys use it |
| **y** | grows **downward** (so **up is negative y**) | `Camera.update` jumps by making `y` negative, and treats `y > 0` as "back on the ground"; the `Window` docstring puts a floor at `y = 2`, below a camera at `y = 0` |
| **z** | grows **forward**, into the scene | pressing **W** adds `cos(yaw)` to `z` |
| **Angles** | radians | `yaw_angle`, `pitch_angle` |
| **Positive yaw** | turns the camera **right** | the Right arrow key adds to `yaw_angle` |
| **Positive pitch** | tilts the camera **down** | the Down arrow key adds to `pitch_angle` (section 6 shows why) |
| **Forward direction** | `(sin(yaw), cos(yaw))` in the (x, z) plane | what **W** moves along |
| **Screen origin** | top-left cell is `(0, 0)`; x grows right, y grows **down** | array indexing: `grid[row, column]` |

The camera starts at `z = -1` by default (`Camera(x=0, y=0, z=-1)`), so a point at `z = 0` is one unit in front of it.

**Mesh winding:** indexed triangles use `(v2 - v1) x (v3 - v1)` for their front normal. Closed `Mesh` primitives point outward. `Mesh.plane` lies in the x/z plane at y = 0 and faces -Y (up). Its centre-to-face dot product is zero, so test its front direction directly rather than applying the closed-shape outward-normal test. For an unclipped triangle in front of the eye, a front-facing triangle has a positive projected `point_position_wrt_line(v1, v2, v3.x, v3.y)` value. This accounts for screen y growing downward and is the winding convention for mesh back-face culling.

![LiquidRed axes seen from behind the camera: +x right, +y down, +z forward into the screen; +yaw turns right, +pitch looks down; screen origin (0, 0) at the top-left](docs/img/axes.png)

---

## 5. How we get 3D: projection

### 5.1 The problem

A screen is flat, but we want to draw points that have depth. The question projection answers is:

> Given a point at `(x, y, z)` in front of the camera, which pixel `(x_s, y_s)` should light up?

### 5.2 The idea: a pinhole camera and similar triangles

Imagine the eye at a point E and a flat screen standing in front of it at a distance `F`. A scene point P sits `d` units straight ahead of the eye and `X` units to the side. Draw a straight line (a "ray") from the eye to P. Where that ray passes through the screen is where P appears; call that sideways offset `x_s`.

Seen from above (the eye at the bottom-left, looking right):

```
 sideways
    ^
    |                                     P
    |                                  .  |
    |                              .      |
    |                          .          |  X
    |                      .              |
    |            |     .                  |
    |        x_s |  .                     |
    |            |.                       |
    E  .  .  .  .|. . . . . . . . . . . . +----> straight ahead
    |<--- F ---->|                        |
    |<------------------ d -------------->|
               screen
```

![Pinhole projection seen from above: the ray from the eye E to P crosses the screen at x_s; the similar triangles give x_s / F = X / d](docs/img/projection_pinhole.png)

Two right triangles share the angle at the eye:

- the **big** one has sides `d` (ahead) and `X` (sideways),
- the **small** one has sides `F` (ahead) and `x_s` (sideways).

Triangles with equal angles have equal side ratios, so:

```
x_s / F = X / d      =>      x_s = X * F / d
```

The same argument works for the vertical offset: `y_s = Y * F / d`.

Read the result in plain words: **the farther the point (bigger `d`), the closer to the screen's centre it lands**. That is perspective.

### 5.3 What the library actually computes

`Renderer.project_3d` does this (`grid.py`):

```python
base = max(point.z + camera.focal_length, 0.01)
screen_x = point.x * camera.focal_length * camera.zoom / base + canvas_width  / 2
screen_y = point.y * camera.focal_length * camera.zoom / base + canvas_height / 2
return Point3d(screen_x, screen_y, point.z * camera.zoom)
```

Match it to the formula, one symbol at a time:

| Symbol | Meaning | In the code |
|---|---|---|
| `x, y, z` | the point's coordinates **relative to the camera, after rotation** (section 6) | `point.x`, `point.y`, `point.z` |
| `f` | `focal_length` | `camera.focal_length` (default 5) |
| `zoom` | scales the result in pixels (default 1) | `camera.zoom` |
| `F` | focal length **in pixels**: `F = f * zoom` | `focal_length * zoom` |
| `d` | depth used for the divide: `d = z + f`, called `base` | `base` |
| `W, H` | canvas width and height in cells | `canvas_width`, `canvas_height` |

So the library's formula is exactly `x_s = x * F / d`, plus `W/2` and `H/2`. Those two additions move the origin: the formula measures from the camera's centre line, but cell `(0, 0)` is the top-left corner, so we shift by half the canvas to put the centre line in the middle of the picture.

The third value returned, `z * zoom`, is the depth that gets stored in the depth buffer (section 7).

### 5.4 Worked example (real output)

Camera at the origin (`Camera(x=0, y=0, z=0, focal_length=5, zoom=10)`; the default is `z = -1`, which would shift every depth by one) on a 64 by 32 canvas. So `F = 5 * 10 = 50`, and the point is 2 units to the right and 1 unit up (`y = -1`, because up is negative):

| Point `(x, y, z)` | `d = z + 5` | `x_s = 2*50/d + 32` | `y_s = -1*50/d + 16` |
|---|---|---|---|
| `(2, -1, 15)` | 20 | **37.0** | **13.5** |
| `(2, -1, 35)` | 40 | **34.5** | **14.75** |
| `(2, -1, 95)` | 100 | **33.0** | **15.5** |

Notice how the point drifts toward the centre `(32, 16)` as it gets farther. Its distance from the centre is 5, then 2.5, then 1, so doubling `d` halves the offset.

### 5.5 Where is the eye? (a surprising detail)

The divide uses `d = z + f`. It becomes zero when `z = -f`. So the **eye is `f` units behind `camera.z`**, not at `camera.z`. (With yaw and pitch at zero, the eye is at `(camera.x, camera.y, camera.z - f)`. `Cube.check_collision` uses exactly this: it compares `camera.z - camera.focal_length`.)

Also, `max(..., 0.01)` guards against dividing by zero or a negative number, but it hides a problem: a point behind the eye is treated as if it were just in front of it. For the point `(2, -1, -5)` above, `d` would be 0, the clamp makes it 0.01, and the result is `x_s = 10032`, `y_s = -4984`, nowhere near the screen. A triangle with one such vertex becomes a giant wrong shape. Fixing this by *clipping* is **Issue [#18](https://github.com/Ibrahim2750mi/Liquid-Red/issues/18)**.

![Left: today a corner behind the eye is clamped and the triangle becomes a giant wrong shape. Right: with clipping, the part behind the near plane is cut away, leaving 1 or 2 clean triangles](docs/img/near_plane_clipping.png)

### 5.6 Why triangles?

Three points always lie in a single flat plane, so a triangle is always flat, and filling a flat shape is simple (section 7). Any surface can be approximated by triangles, and a four-corner flat quad is just two triangles (`draw_plane` does this).

---

## 6. How the camera turns and moves: rotation

### 6.1 What "rotating a point" means

Take a point in the (x, z) plane and describe it by its distance `r` from the origin and an angle `phi` measured from the x axis toward the z axis:

```
x = r * cos(phi)         z = r * sin(phi)
```

Rotating it by an angle `theta` means turning it around the origin: the distance stays `r`, the angle becomes `phi + theta`. So the new coordinates are:

```
x' = r * cos(phi + theta)
z' = r * sin(phi + theta)
```

Now expand with the angle-addition identities `cos(a+b) = cos a cos b - sin a sin b` and `sin(a+b) = sin a cos b + cos a sin b`:

```
x' = r*cos(phi)*cos(theta) - r*sin(phi)*sin(theta)  =  x*cos(theta) - z*sin(theta)
z' = r*sin(phi)*cos(theta) + r*cos(phi)*sin(theta)  =  z*cos(theta) + x*sin(theta)
```

That is the rotation formula, and it is exactly what `Camera.yaw` does:

```python
x' = x * cos(yaw) - z * sin(yaw)
z' = x * sin(yaw) + z * cos(yaw)
```

Sanity check with a quarter turn (`theta = pi/2`, so `cos = 0`, `sin = 1`): the point `(1, 0)` becomes `(0, 1)`. The x axis swings onto the z axis, as expected.

![Rotating the point (x, z) by angle theta keeps its distance r and gives (x', z')](docs/img/rotating_2d.png)

### 6.2 The library rotates the world, not the camera

A key point that confuses newcomers: the camera never actually moves in the rendering math. Instead, **every point is moved so the camera appears to be at the origin looking down +z**. For each point the renderer does (`Renderer.plot_point`):

1. **Translate:** subtract the camera position: `p - camera`.
2. **Yaw:** rotate by `yaw_angle` in the (x, z) plane.
3. **Pitch:** rotate by `pitch_angle` in the (y, z) plane.
4. **Project:** the perspective divide from section 5.

What does the yaw step achieve? It turns the whole world so that whatever the camera is facing ends up on the +z axis (camera-space "straight ahead"). Check with the forward direction. When the camera has yaw `a`, "straight ahead" in the world is `(sin a, cos a)`. A point `10` units straight ahead is `(10 sin a, 10 cos a)`. After the yaw step:

```
x' = 10 sin a * cos a - 10 cos a * sin a = 0
z' = 10 sin a * sin a + 10 cos a * cos a = 10
```

It lands on the `z` axis, straight ahead, at distance 10. The yaw step has turned the world so that the camera's heading lines up with +z. (Verified: with `yaw = 0.3` the output is exactly `(0, 0, 10)`.)

Concrete example with a quarter turn (`yaw = pi/2`): the world point `(0, 0, 10)`, which used to be straight ahead, becomes `(-10, 0, 0)`. Negative x means **screen left**. That is correct: after you turn right by 90 degrees, what was ahead is now on your left.

> **Rule of thumb:** to turn the camera one way, rotate the world the other way. Think of sitting in a train: when the train turns right, the scenery outside appears to swing left. This is why the math for *placing an object* in the world is the mirror image (the transpose, see glossary) of the camera's math. See Issue [#15](https://github.com/Ibrahim2750mi/Liquid-Red/issues/15).

![The yaw step rotates the world counter-clockwise around the camera so that what the camera faces ends up straight ahead on +z](docs/img/rotate_world_not_camera.png)

### 6.3 Pitch, and why order matters

Pitch uses the same formula in the (y, z) plane:

```python
y' = y * cos(pitch) - z * sin(pitch)
z' = y * sin(pitch) + z * cos(pitch)
```

Take a point straight ahead, `(0, 0, 10)`, and `pitch = 0.15`. The result is `y' = -1.49` (and `z' = 9.89`). Negative `y` is **up** on screen, so the point moves up, which means the camera is looking **down**. That is why positive pitch means "look down" in section 4.

Yaw is applied **first**, pitch **second**. Doing yaw first turns the scene around the vertical axis, then pitch tilts it around the camera's own sideways axis. The result is the familiar first-person camera: the horizon stays level when you turn. Pitch first would tilt a world axis and the camera would appear to roll as you turn. The library also stops pitch at plus or minus 1.4 radians (about 80 degrees) so you can't flip upside down.

### 6.4 Moving the camera

`Camera.update(pressed, now)` reads the set of held keys and moves a fixed `speed = 0.1` per call:

- **Forward (W):** add `speed * (sin yaw, cos yaw)` to `(x, z)`. That is the forward direction from section 4.
- **Right:** we want the world direction that ends up pointing at screen-right, camera-space `(1, 0)`, after the yaw step. To find it, run the yaw step backwards: rotate `(1, 0)` by `-yaw` (the transpose). Plugging into the formula from 6.1 gives `x = cos(-yaw) = cos yaw` and `z = sin(-yaw) = -sin yaw`, so right is `(cos yaw, -sin yaw)`. Check at `yaw = 0`: right is `(1, 0)`, plain +x.

> **Known bug** (Issue [#11](https://github.com/Ibrahim2750mi/Liquid-Red/issues/11), verified): the strafe keys `A` and `D` use `(cos yaw, +sin yaw)` instead, so after turning they move the wrong way. At `yaw = 90` degrees, pressing `D` moved the camera left.

Because the movement is "0.1 per call", the speed per second is `0.1 * FPS`. A computer drawing twice as many frames per second moves twice as fast (Issue [#11](https://github.com/Ibrahim2750mi/Liquid-Red/issues/11), Issue [#7](https://github.com/Ibrahim2750mi/Liquid-Red/issues/7)).

### 6.5 Jumping: the physics

Pressing **J** or **Space** records the time `t0`. Each frame, with `t = now - t0` (seconds):

```python
y = -(5 * t - gravity / 2 * t**2)
```

Where does that come from? Start with an upward speed `v0 = 5`. Gravity slows it at a rate `g` (default 5), so the speed after `t` seconds is `v0 - g*t`. Adding up the movement over time (the area under that speed line) gives the height `v0*t - g*t^2/2`. The minus sign in front flips it because **up is negative y**.

With the defaults the height at `t = 0.5, 1.0, 1.5, 2.0` seconds is `1.875, 2.5, 1.875, 0`. The peak is `v0/g = 1` second after take-off, at height `2.5`, and you land after `2*v0/g = 2` seconds. Note that jumping uses real time (`now`), so unlike walking it does not depend on frame rate.

`FlyController` jumps the same way. It is only given `dt`, so it keeps its own clock (`controller.t`, the sum of every `dt`) and uses that in place of `now`. It also lands the camera back at the height it jumped from, rather than at `y = 0`.

### 6.6 Rotating objects

Objects (`Cube`) are axis-aligned and have no rotation of their own yet. Placing a rotated object in the world needs the *opposite* sign convention from the camera, as explained in 6.2. This is the subject of **Issue [#15](https://github.com/Ibrahim2750mi/Liquid-Red/issues/15)**.

---

## 7. How a triangle becomes pixels: rasterization

After projection, a triangle is three screen points `v1, v2, v3`, each with a depth. **Rasterizing** answers: which cells does it cover, and what is the depth at each?

### 7.1 Step 1: a bounding box

`draw_triangle` first finds the smallest rectangle of cells containing the triangle (clamped to the canvas): `min_x` to `max_x` and `min_y` to `max_y`. Only these cells need testing. It then builds two arrays with every x and y in the box (`np.meshgrid`), so all cells can be tested at once with NumPy instead of one at a time.

### 7.2 Step 2: the edge function

For a directed line from `a` to `b`, which side of the line is a point `P` on? The library's helper is:

```python
point_position_wrt_line(a, b, Px, Py) = (Px - ax) * (by - ay) - (Py - ay) * (bx - ax)
```

This is a 2D cross product. In plain words: stand at `a` facing `b`; the result is positive if `P` is on one side of you, negative if it is on the other side, and zero if `P` is exactly on the line. Its size is also useful: the absolute value is **twice the area of the triangle (a, b, P)**. Call it `E_ab(P)`.

### 7.3 Step 3: barycentric weights

Let `area = E_v1v2(v3)`, which is twice the area of the whole triangle. Then for any cell `P`:

```
w1 = E_v2v3(P) / area      (area of triangle P-v2-v3, as a fraction of the whole)
w2 = E_v3v1(P) / area      (area of triangle P-v3-v1, as a fraction of the whole)
w3 = E_v1v2(P) / area      (area of triangle P-v1-v2, as a fraction of the whole)
```

Connecting `P` to the three corners cuts the big triangle into three small ones. Each weight is the size of the small triangle that does **not** touch its own corner: `w1` uses the piece made of `P`, `v2` and `v3`. So when `P` moves toward `v1`, that piece grows and `w1` grows; at `v1` itself, `w1 = 1` and the other two are 0.

![Point P splits the triangle into three pieces; each weight is the area of the piece opposite its corner divided by the total area, and w1 + w2 + w3 = 1](docs/img/barycentric.png)

Three facts make these useful:

- **They add up to 1.** The three small triangles `(P,v2,v3)`, `(P,v3,v1)`, `(P,v1,v2)` fill the whole triangle exactly when `P` is inside, so their areas sum to `area`.
- **They rebuild the point:** `P = w1*v1 + w2*v2 + w3*v3`.
- **P is inside the triangle exactly when all three are >= 0.** If `P` is outside, one of the small triangles has the wrong orientation and its weight is negative.

Because every weight is divided by the same `area`, the test works whichever way the triangle is wound, so triangles are filled whichever side faces the camera. The library does no back-face culling today (Issue [#14](https://github.com/Ibrahim2750mi/Liquid-Red/issues/14)).

### 7.4 Worked example (real output)

Triangle `A = (0, 0)`, `B = (4, 0)`, `C = (0, 4)` with depths `10, 20, 30`. Then `area = -16`.

| Cell `P` | `(w1, w2, w3)` | Sum | Inside? | Depth `w1*10 + w2*20 + w3*30` |
|---|---|---|---|---|
| `(1, 1)` | `(0.5, 0.25, 0.25)` | 1.0 | yes | **17.5** |
| `(5, 5)` | `(-1.5, 1.25, 1.25)` | 1.0 | **no** (`w1 < 0`) | not used |

Check that the weights rebuild the point: `0.5*(0,0) + 0.25*(4,0) + 0.25*(0,4) = (1, 1)`.

### 7.5 Step 4: depth and the z-buffer

Use the same weights to get the depth at each inside cell: `z = w1*z1 + w2*z2 + w3*z3`. Then `Renderer.is_visible` compares it with the depth buffer:

- The buffer starts at infinity everywhere (`clear_grid` resets it).
- A cell is drawn only if `z < z_buffer[row, col]`; then the buffer is updated.

Example for one cell: first a surface at depth 17.5 arrives, so it is drawn and the buffer becomes 17.5. Next a surface at depth 12 arrives and replaces it (buffer 12). Then a surface at depth 30 arrives and is rejected, because it is behind. For depth-tested drawing, the order the triangles are drawn in does not matter (the exceptions are the `"#"` character below and surfaces at exactly equal depth).

Special case: drawing with the character `"#"` **bypasses the depth test** (`|(char == "#")`). That is why `#` is a reserved character in the code today.

Known limitation: that linear average of depth across the triangle is not exactly right under perspective (Issue [#13](https://github.com/Ibrahim2750mi/Liquid-Red/issues/13)).

### 7.6 Lines and planes

- `draw_line` uses a DDA ("digital differential analyzer"): the number of steps is the larger of `|dx|` and `|dy|`, and at step `i` it takes the point `v1 + (i/steps) * (v2 - v1)`.
- `draw_plane` draws a four-corner flat surface as two triangles, `(v0, v1, v2)` and `(v0, v2, v3)`, both with the same shade (section 8).
- `draw_plane_xy`, `draw_plane_xz`, `draw_plane_yz` are shortcuts for planes parallel to a pair of axes.

---

## 8. How we get light: shading

### 8.1 The surface normal

To know how bright a flat surface should be, we need to know which way it faces. A **normal** is an arrow pointing straight out of the surface. For a triangle `v1, v2, v3`, take two edges `a = v2 - v1` and `b = v3 - v1`. Their **cross product** is perpendicular to both, so it is perpendicular to the triangle:

```
a x b = ( ay*bz - az*by,   az*bx - ax*bz,   ax*by - ay*bx )
```

`compute_surface_normal` then divides by the length so the normal has length 1.

Example: `v1 = (0,0,0)`, `v2 = (1,0,0)`, `v3 = (1,1,0)` gives `a = (1,0,0)`, `b = (1,1,0)`, and `a x b = (0*0 - 0*1, 0*1 - 1*0, 1*1 - 0*1) = (0, 0, 1)`. The flat shape lies in the x-y plane, so its normal points along z. (Verified.)

### 8.2 Brightness from the angle (Lambert's law)

Let `L` be a unit vector pointing **toward** the light, and `n` the unit normal. The brightness is:

```
I = n . L = cos(angle between n and L)
```

Why cosine? Picture a beam of light with a fixed cross-section area `A`. If it hits the surface head-on, it covers area `A`. If the surface is tilted by an angle `theta`, the same beam is spread over a bigger area `A / cos(theta)`, so each bit of surface gets a share `cos(theta)` as much light. Head-on gives 1, a tilt of 60 degrees gives 0.5, and a surface edge-on gives 0. (This is also why the ground is warmer at noon than in the evening: the same sunlight is spread over less ground when the sun is high.)

![Lambert's law: the same beam spreads over a longer patch as the surface tilts, so brightness = cos(theta) = n . L](docs/img/lambert.png)

### 8.3 What the library does

In `Renderer.draw_plane`:

```python
intensity = max(0, np.dot(normal, L), np.dot(-normal, L))
```

The three candidates are `0`, `n.L` and `-n.L`, so `intensity = |n . L|`. Both sides of a flat surface are lit as if they faced the light. The light vector `L` is a single fixed direction in **world** space (you pass it to `Renderer(camera, light_direction_vector, ...)`), and one normal is used per plane, so each plane has one flat shade.

### 8.4 From brightness to a character to a color

1. The brightness picks a character from `".:-=+*#%@"` (darkest to brightest): `index = int(intensity * 8)`.
2. When the window draws the frame, each character is converted to a color by a lookup table (section 9).

Which brightness range gives which character:

| Character | `.` | `:` | `-` | `=` | `+` | `*` | `#` | `%` | `@` |
|---|---|---|---|---|---|---|---|---|---|
| `int(I*8)` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| `I` range | 0 to <0.125 | 0.125 to <0.25 | 0.25 to <0.375 | 0.375 to <0.5 | 0.5 to <0.625 | 0.625 to <0.75 | 0.75 to <0.875 | 0.875 to <1 | exactly 1 |

Example: `I = 0.62` gives `int(4.96) = 4`, so `+`. Because `int()` rounds down, `@` appears only when `I` is exactly 1.0. An empty cell is a space and is black.

### 8.5 Limitations

Two-sided shading, no ambient light, no gamma handling, and a crash (`IndexError`) if the light vector is not unit length (a vector of length 1.73 gave an index of 13, but the table has 9 entries). All are covered in **Issue [#10](https://github.com/Ibrahim2750mi/Liquid-Red/issues/10)**.

---

## 9. The window: from grid to screen

### 9.1 Two ways to show a frame

- **Terminal:** `Renderer.show_grid()` prints the grid as text. It moves the cursor to the top-left (`\033[H`) and joins cells with a space (presumably to offset the tall shape of terminal characters; the code does not say why).
- **Window:** `gui.Window.present()` shows the same grid as colored pixels using SDL2.

### 9.2 Creating the window

`Window(renderer, title, scale, palette, fps)`:

- The window is `canvas * scale` pixels. If `scale = 0`, it uses `768 // canvas_width`. For a 64 by 32 canvas that is `scale = 12`, so a **768 by 384** window.
- `SDL_RenderSetLogicalSize` makes SDL scale the picture to fit the window while **keeping the aspect ratio**, and a render hint turns on nearest-neighbour scaling, so cells stay crisp and square instead of blurry.
- It creates a **streaming texture** of exactly `W` by `H` pixels in `RGB24` (3 bytes per pixel). Each frame the new picture is uploaded into this texture.
- It asks for a hardware renderer with vsync, and falls back to a software renderer.

### 9.3 Turning characters into colors: `to_rgb`

The grid is a NumPy array of one-character strings (`dtype "<U1"`). NumPy stores each such character as one 32-bit integer, its code point. `grid.view(np.uint32)` reads those integers **without copying anything**. Then:

```python
rgb = lut[np.minimum(codes, 127)]      # lut has shape (128, 3)
```

- `lut` has 128 rows, one per possible character code, each row an `(r, g, b)` triple.
- `np.minimum(codes, 127)` stops non-ASCII characters from indexing outside the table.
- Indexing the table with a whole array of codes gives a `(height, width, 3)` picture in one step.

### 9.4 Palettes and the lookup table

`make_lut(palette)` fills the table. Only the 9 lit characters get colors; everything else, including the space, stays black. Each lit character `i` (0 for `.`, up to 8 for `@`) gets a brightness:

```
t = 0.18 + 0.82 * i / 8
```

So the darkest lit character is `t = 0.18` (dim, not black) and the brightest is `t = 1.0`. The two built-in palettes turn `t` into a color:

- **gray:** `(255 t, 255 t, 255 t)`
- **red:** `(255 t, 70 t^2, 50 t^2)`

Real values for the red palette:

| Char | `.` | `:` | `-` | `=` | `+` | `*` | `#` | `%` | `@` |
|---|---|---|---|---|---|---|---|---|---|
| RGB | 45,2,1 | 72,5,3 | 98,10,7 | 124,16,11 | 150,24,17 | 176,33,23 | 202,44,31 | 228,56,40 | 255,70,50 |

`palette` can also be **your own function** `t -> (r, g, b)`, and `window.lut` is a plain NumPy array you can overwrite. A game can assign each material its own characters in the table to get full color; the roadmap's color buffer (Issue [#20](https://github.com/Ibrahim2750mi/Liquid-Red/issues/20)) will make that workaround unnecessary.

### 9.5 Showing and pacing

`present()` converts the grid with `to_rgb`, uploads it to the texture, clears, copies the texture to the screen and presents it. `tick()` sleeps for whatever is left of the frame budget `1/fps` and returns nothing (Issue [#7](https://github.com/Ibrahim2750mi/Liquid-Red/issues/7)).

### 9.6 A minimal program (tested)

```python
import time
import numpy as np
from LiquidRed import Camera, Renderer, Cube
from LiquidRed.gui import Window

cam = Camera(focal_length=5, zoom=20)
renderer = Renderer(cam, np.array([0, 0, -1.0]), 64, 32)   # light direction, canvas 64 x 32
win = Window(renderer)
cube = Cube(2, 0, 0, 12)                                   # size 2, centred at (0, 0, 12)

while win.poll():                                          # False after Esc or closing the window
    cam.update(win.pressed, time.time())                   # keys -> camera
    renderer.clear_grid()
    renderer.draw_plane_xz(-6, 6, 0, 40, 2)                # a floor at y = 2 (below the camera)
    for face in cube.faces:
        renderer.draw_plane(*face)
    win.present()
    win.tick()
win.close()
```

Run with `SDL_VIDEODRIVER=dummy` to test without a display.

---

## 10. Key input

There are two independent input paths, and both end up as a Python **set of currently held key names** (not a list of events).

### 10.1 Terminal mode: `events.py`

Importing `LiquidRed.events` starts a global keyboard listener thread (`pynput`). Every key press adds a name to the global set `events.pressed`, and releasing removes it. It is *global*: it sees keys even when the terminal is not focused.

Because starting a global listener is a side effect, `__init__.py` loads `events` **lazily**: it is only imported when something asks for `LiquidRed.events`, so GUI users never start it.

### 10.2 Window mode: `Window.poll()`

`poll()` reads SDL's queue of events each frame:

- **Key down:** remember the physical key (its SDL key code) as held.
- **Key up:** forget it.
- **Window closed, or Esc pressed:** `poll()` returns `False` so your loop ends.
- **Window lost focus:** forget all keys, which prevents a key from sticking after alt-tab.

After reading the queue, `window.pressed` is rebuilt from the held keys: a name is in it while *any* key bound to it is down, using the current `window.keymap`. So `J` and `Space` (both `"j"`) don't cancel each other, and a key unbound while held doesn't stay stuck. The key-down and key-up events seen during the frame also feed `just_pressed` and `just_released`, so a tap that goes down and up between two polls still counts.

### 10.3 The key table

| Key(s) | Name sent | Effect in `Camera.update` |
|---|---|---|
| W / S | `"w"` / `"s"` | forward / backward by 0.1 per call |
| A / D | `"a"` / `"d"` | strafe left / right by 0.1 per call (see the bug in section 6.4) |
| `,` / `.` | `","` / `"."` | fine yaw by 0.002 per call |
| Left / Right | `"left"` / `"right"` | yaw by 0.03 per call |
| Up / Down | `"up"` / `"down"` | pitch by 0.03 per call, limited to plus or minus 1.4 |
| J or Space | `"j"` | jump (only if not already jumping) |
| Esc | (not a key name) | handled directly in `poll()` and ends the loop |

### 10.4 Held keys versus key events

The set tells you **which keys are down right now**. It does not tell you which keys *just went down this frame*. For movement that is fine, but for a pause button it flickers: if you toggle pause every frame the key is held, it switches on and off many times. Detecting "just pressed" means remembering the previous frame's set and taking the difference. That, a public way to add keys, and mouse support are **Issue [#8](https://github.com/Ibrahim2750mi/Liquid-Red/issues/8)**.

---

## 11. Objects

- `Object(vertices, edges)` is a base class. Its `check_collision(camera)` does nothing (`pass`).
- `Edge(start, end)` is a pair of vertex indices.
- `Cube(size, cx, cy, cz)` builds 8 vertices, 6 faces (each four vertices) and 12 edges, and stores the bounding limits `min_x`, `max_x`, and so on. The library has no `Cube.draw`: to draw a solid cube, loop over `cube.faces` and call `renderer.draw_plane(*face)`; for a wireframe, call `renderer.draw_line(vertices[e.start], vertices[e.end])` for each edge.
- `Cube.check_collision(camera)` checks whether the camera is inside the cube's box grown by 0.5 on each side. It is an **AABB** test (axis-aligned bounding box): for each axis, `min - 0.5 < coordinate < max + 0.5`. It compares `camera.z - camera.focal_length`, the eye's position when yaw is zero (section 5.5). From the projection code, the eye shifts sideways when the camera yaws, so this check appears to assume yaw 0 (derived from reading the code, not tested). It returns only yes or no, with no direction or depth (Issue [#2](https://github.com/Ibrahim2750mi/Liquid-Red/issues/2)).

---

## 12. Known limitations and where the roadmap issues touch the code

| Issue | Priority | Topic | Main files | Section above |
|---|---|---|---|---|
| [#20](https://github.com/Ibrahim2750mi/Liquid-Red/issues/20), [#19](https://github.com/Ibrahim2750mi/Liquid-Red/issues/19) | P0 | Color buffer, window/export output | `grid.py`, `gui.py` | 7, 9 |
| [#18](https://github.com/Ibrahim2750mi/Liquid-Red/issues/18) | P0 | Clip triangles at the near plane | `grid.py` | 5.5 |
| [#17](https://github.com/Ibrahim2750mi/Liquid-Red/issues/17) | P0 | Faster rasterizer | `grid.py`, `geometry.py` | 7 |
| [#16](https://github.com/Ibrahim2750mi/Liquid-Red/issues/16), [#15](https://github.com/Ibrahim2750mi/Liquid-Red/issues/15) | P0 | `Mesh`, `Transform` | `objects.py` (and new files) | 6.2, 6.6, 11 |
| [#14](https://github.com/Ibrahim2750mi/Liquid-Red/issues/14) | P1 | Back-face and frustum culling | `grid.py`, `camera.py` | 7.3 |
| [#13](https://github.com/Ibrahim2750mi/Liquid-Red/issues/13) | P1 | Perspective-correct depth, batching | `grid.py` | 7.5 |
| [#12](https://github.com/Ibrahim2750mi/Liquid-Red/issues/12), [#11](https://github.com/Ibrahim2750mi/Liquid-Red/issues/11) | P1 | Camera FOV; controllers and strafe fix | `camera.py` | 5, 6.4 |
| [#10](https://github.com/Ibrahim2750mi/Liquid-Red/issues/10), [#9](https://github.com/Ibrahim2750mi/Liquid-Red/issues/9) | P1 | Lighting; fog, sky, shadows | `geometry.py`, `grid.py` | 8 |
| [#8](https://github.com/Ibrahim2750mi/Liquid-Red/issues/8), [#7](https://github.com/Ibrahim2750mi/Liquid-Red/issues/7) | P1 | Input, game loop | `gui.py`, `events.py` | 10, 9.5 |
| [#6](https://github.com/Ibrahim2750mi/Liquid-Red/issues/6), [#5](https://github.com/Ibrahim2750mi/Liquid-Red/issues/5) | P2 | Billboards, particles | new files | 5 |
| [#4](https://github.com/Ibrahim2750mi/Liquid-Red/issues/4), [#3](https://github.com/Ibrahim2750mi/Liquid-Red/issues/3) | P2 | Font, HUD overlay | new files | 9 |
| [#2](https://github.com/Ibrahim2750mi/Liquid-Red/issues/2), [#1](https://github.com/Ibrahim2750mi/Liquid-Red/issues/1) | P2 | Collision, raycasting | `objects.py` (and new files) | 11 |

Short list of the verified problems behind these issues:

- Points behind the eye are clamped to `d = 0.01` instead of clipped (section 5.5).
- Depth is interpolated linearly across the screen, which is only approximately right (section 7.5).
- Shading is two-sided, has no ambient term, and crashes on a non-unit light vector (section 8).
- Strafing uses the wrong sign for the sideways direction after turning (section 6.4).
- Movement per call, not per second, so speed depends on frame rate (sections 6.4, 9.5).

---

## 13. Adding a feature: recipe and checklist

1. **Find the issue and its dependencies.** Read the "In plain words" section first, then the technical details.
2. **Read the matching section of this guide** (table in section 12) so you know the conventions you must preserve: which axis points where, which way a rotation turns, which direction "up" is.
3. **Write a failing test first** where possible. Good tests use numbers you can work out by hand, like the examples above: a point at `z = 15` lands at `x = 37.0`; the cell `(1, 1)` in the example triangle has weights `(0.5, 0.25, 0.25)`.
4. **Implement the smallest change** that makes the test pass, then run all examples.
5. **Keep old code working.** If you replace an API, keep the old name as a thin wrapper that emits a `DeprecationWarning` for a release or two.
6. **Measure if you touched a hot path.** A simple profile shows where time goes:

   ```python
   import cProfile, pstats
   pr = cProfile.Profile(); pr.enable()
   for _ in range(30):
       render_one_frame()
   pr.disable()
   pstats.Stats(pr).sort_stats("tottime").print_stats(12)
   ```

   Report the scene (number of triangles, canvas size) and the before and after times in the pull request. When a change includes more than one improvement, say which one produced which gain.
7. **Document it.** Update docstrings (NumPy style) and, if you changed a convention, section 4.
8. **Open the pull request into `development`** with `Closes #N` for the issue, and describe what you tested and how to reproduce your numbers.
