#!/usr/bin/env python3
"""
Benchmark for batched triangle rasterization (Issue #26).

Measures per-triangle overhead for draw_triangles vs draw_triangle.
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from LiquidRed import Camera, Renderer
from LiquidRed.geometry import Point3d


def create_test_scene(n_triangles=800, canvas_width=192, canvas_height=108):
    """Create a benchmark scene with N triangles of varying sizes."""
    np.random.seed(42)
    
    camera = Camera(position=(0, 0, 0), fov=75.0)
    renderer = Renderer(camera, np.array([0.0, 0.0, -1.0]), canvas_width, canvas_height)
    
    # Generate triangles with random positions and sizes
    verts = []
    for _ in range(n_triangles):
        # Random position in view frustum
        cx = np.random.uniform(-50, 50)
        cy = np.random.uniform(-30, 30)
        cz = np.random.uniform(5, 100)
        
        # Random size (2-20 pixels on screen)
        size = np.random.uniform(1, 10)
        
        # Create triangle vertices in screen space
        v1 = [cx - size, cy - size, cz]
        v2 = [cx + size, cy - size, cz]
        v3 = [cx, cy + size, cz]
        verts.append([v1, v2, v3])
    
    verts = np.array(verts, dtype=np.float64)
    colors = np.random.randint(0, 256, size=(n_triangles, 3), dtype=np.uint8)
    
    return renderer, verts, colors


def benchmark_draw_triangle(renderer, verts, colors, n_frames=30):
    """Benchmark individual draw_triangle calls."""
    renderer.clear_grid()
    start = time.perf_counter()
    for _ in range(n_frames):
        renderer.clear_grid()
        for i in range(len(verts)):
            v1 = Point3d(*verts[i, 0])
            v2 = Point3d(*verts[i, 1])
            v3 = Point3d(*verts[i, 2])
            renderer.draw_triangle(v1, v2, v3, color=tuple(np.random.randint(0, 256, 3)))
    end = time.perf_counter()
    total_time = end - start
    total_triangles = n_frames * len(verts)
    return total_time / total_triangles * 1e6  # µs per triangle


def benchmark_draw_triangles(renderer, verts, colors, n_frames=30):
    """Benchmark batched draw_triangles call."""
    renderer.clear_grid()
    start = time.perf_counter()
    for _ in range(n_frames):
        renderer.clear_grid()
        renderer.draw_triangles(verts, colors)
    end = time.perf_counter()
    total_time = end - start
    total_triangles = n_frames * len(verts)
    return total_time / total_triangles * 1e6  # µs per triangle


def main():
    print("=" * 60)
    print("Triangle Rasterization Benchmark (Issue #26)")
    print("=" * 60)
    
    for n_triangles in [100, 400, 800]:
        print(f"\n--- Testing with {n_triangles} triangles ---")
        
        renderer, verts, colors = create_test_scene(n_triangles)
        
        # Warmup
        renderer.draw_triangles(verts, colors)
        
        # Benchmark individual draw_triangle
        us_per_tri_single = benchmark_draw_triangle(renderer, verts, colors, n_frames=10)
        print(f"draw_triangle (individual): {us_per_tri_single:.2f} µs/triangle")
        
        # Benchmark draw_triangles
        us_per_tri_batch = benchmark_draw_triangles(renderer, verts, colors, n_frames=10)
        print(f"draw_triangles (batched):  {us_per_tri_batch:.2f} µs/triangle")
        
        speedup = us_per_tri_single / us_per_tri_batch
        print(f"Speedup: {speedup:.2f}x")
        
        # Check target
        if us_per_tri_batch < 5.0:
            print("OK: Meets < 5 us/triangle target!")
        else:
            print(f"Above 5 us/triangle target ({us_per_tri_batch:.2f} us)")
    
    print("\n" + "=" * 60)
    print("Benchmark complete")
    print("=" * 60)


if __name__ == "__main__":
    main()