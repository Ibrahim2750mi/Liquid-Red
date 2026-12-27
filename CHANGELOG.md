# Changelog

## 2.0.3 (2026-12-27)

### Added

- **Four example games** in `examples/games`, using low-poly models from Kenney's 3D kits (CC0): Star Lane (an
  arcade space shooter), Kart Dash (a three-lap kart race), Cave Crawler (a step-by-step dungeon crawler) and Target
  Range (a first-person shooting gallery). Each runs at 48 to 120 fps at 320x200 on a 4-core laptop, and the tests
  play a scripted run of each one.

### Changed

- **`draw_mesh` is faster for coloured meshes.** It no longer builds a `Point3d` for every vertex before drawing a
  coloured mesh, which only the character-shaded path uses. An 18,000-triangle scene draws about 3 ms faster.

## 2.0.2 (2026-12-27)

### Changed

- **The window and numba are installed by default.** `pip install LiquidRed` now brings PySDL2 (with SDL2 bundled) and
  numba, so the fast, multi-core drawing and the SDL2 window work without asking for them. The `gui` and `fast`
  extras are kept but empty, so `pip install "LiquidRed[gui,fast]"` still works.
- **Batched drawing uses every CPU core.** With numba installed, coloured meshes, particles and `draw_triangles` now
  split the screen into thin bands of rows and fill them on all cores at once. Every band draws the triangles in the
  same order and no two bands share a pixel, so the picture is exactly the same as before. On a 4-core laptop, filling
  the pixels of a 15,912-triangle Kenney cave room went from 33 ms to 10 ms at 640x480. Set `NUMBA_NUM_THREADS` to use
  fewer cores; tiny canvases (under 64x32) stay on one core.

## 2.0.1 (2026-12-27)

### Added

- **Texture colours in `Mesh.from_obj`.** When a material has a PNG texture (`map_Kd`), each face takes the texture's
  colour at its texture coordinates (`vt`), times `Kd`. Kits that keep their colours in one palette image, such as
  Kenney's 3D kits, now load in colour instead of plain white.
- **`LiquidRed.image.load_png()`** reads PNG files (greyscale, RGB and palette, with or without alpha, 1 to 16 bits)
  using only the standard library.

### Changed

- **RGB meshes are drawn as one batch.** `draw_mesh` used to shade, clip and rasterize each face in a Python loop, so
  it cost about 70 microseconds per triangle whatever the canvas size. Colored meshes now go through the batched
  rasterizer in one call, with the same pixels as before. A 15,912-triangle Kenney cave room went from 1,140 ms to
  13 ms with numba (`pip install "LiquidRed[fast]"`), or 634 ms without it. Character-shaded meshes are unchanged.

## 2.0.0 (2026-12-27)

LiquidRed 2.0.0 is the first release built with the Tinkering Lab IITR Winter Projects 2026 contributors. It adds RGB
color, meshes, lighting, a real camera, input, HUD drawing, effects, collision and raycasting, and makes the rasterizer
much faster.

### Upgrading from 1.3.0

- **`Camera` takes a position tuple.** `Camera(0, 0, -5)` with positional numbers no longer works; write
  `Camera(position=(0, 0, -5))`. `Camera(x=..., y=..., z=...)` still works but is deprecated.
- **The default camera uses a field of view.** `Camera()` now uses `fov=75` degrees, and the eye sits exactly at
  `position`. In 1.3.0 the eye was `focal_length` units behind it, so scenes look different. `focal_length=` and
  `zoom=` still work but are deprecated. See the [camera migration guide](docs/camera_migration.rst) to convert them.
- **`Camera.update()` is deprecated.** Use `FlyController(camera).update(window.pressed, dt)`, which moves by time
  instead of by frame. It still works, and its A/D strafe keys now move the right way after turning (#41).
- **Character draws still work.** Calls without `color=` draw characters as before, and `"#"` still skips the depth
  test.

### Added

- **Color and output:** an RGB color buffer next to the character grid (#43), RGB window, image and terminal output
  (#54), `Renderer.to_image()` and `Renderer.save_image()` / `LiquidRed.image.save_png()` to save frames as PNG
  without SDL or extra packages, a sky gradient with `draw_sky` (#57), and fog (#69).
- **Meshes:** a validated `Mesh` with box, plane, cylinder, cone and sphere primitives (#45), `Mesh.from_obj` with
  `.mtl` material and vertex colors (#49), `Renderer.draw_mesh` with vectorized projection (#60), and `Transform` with
  parenting and `Camera.view_matrix()` (#67).
- **Lighting:** a directional `Light` with color and an ambient term (#44), and gamma-corrected shading for colored
  surfaces.
- **Camera:** `fov`, `position` and `look_at()` (#50), `FlyController` with jump and time-based movement (#47),
  `FollowCamera` (#58), view-frustum culling with `Camera.can_see()` (#70), and `Camera.screen_ray()` (#75).
- **Input:** `just_pressed`, `just_released`, `bind()` and `unbind()` (#46), mouse buttons, movement, wheel and
  relative mode (#59), and a fixed-timestep `GameLoop` (#52).
- **HUD:** rectangles, bars and panels drawn on top of the scene (#48), a minimap (#63), and 3x5 bitmap text (#68).
- **Effects:** billboards (#62), blob shadows (#66), and a pooled `ParticleEmitter` with presets (#65).
- **Rendering:** near-plane clipping (#51), back-face culling (#73), and batched `Renderer.draw_triangles`, which uses
  numba when it is installed (#71).
- **Collision and picking:** 2D `Circle`, `AABB` and `OBB` shapes with `collide`, `resolve` and swept circles (#72,
  #74), and raycasting against boxes and spheres, including a 3D `Box` (#75).
- **Packaging:** `FlyController`, `FollowCamera`, `Mesh`, `Light`, `Fog`, `Transform` and `ParticleEmitter` can be
  imported from `LiquidRed`, and a `fast` extra installs numba (`pip install "LiquidRed[fast]"`).
- **Docs:** a contributor guide with an engine walkthrough, conventions, examples and API pages for every module.

### Changed

- Triangle rasterization is vectorized and much faster (#53).
- Particles are drawn in one batched call: 500 particles went from 75 ms to 1.5 ms with numba.

### Fixed

- The depth buffer interpolates depth perspective-correctly, so intersecting surfaces sort properly (#55).
- A/D strafing moved the wrong way after turning (#41).
- A quick key tap between two frames is no longer missed, two keys bound to one name no longer cancel each other, and
  unbinding a held key no longer leaves it stuck.
- A circle whose center is inside a box is pushed out through the nearest side instead of deeper in.

### Contributors

Thanks to @Chakshan-Arora, @Felicia-07, @Shadcosmo, @rudragoyal07, @Xh1014zzz, @aadityabishnoi890-creator,
@Srinivas3-sys, @rohitmco, @ghostrich-egg and @shivani123-png.
