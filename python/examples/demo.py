"""A tour of matrix operations with timings.

The Python version of examples/demo.cu: stacking, slicing and picking
columns, a long arithmetic expression, an iteration for a matrix inverse and
density-ratio estimation by gradient ascent. The C++ demo runs every part on
the CPU and again with CUDA matrices; here --device chooses.

Matrices in Python hold one sample per row, so the data matrices below are
n x d as in the C++ demo and nothing needs transposing.

    python demo.py [--device cpu|gpu] [--steps 200]
"""

import argparse
import os
import tempfile
import time

import numpy as np

import juzhen as jz

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=200, help="gradient steps of the density-ratio part")
args = parser.parse_args()
device = args.device
jz.manual_seed(0)
rng = np.random.default_rng(0)


def norm(m):
    return jz.sqrt(jz.sum(m * m)).item()                   # reading the number waits for the GPU


def ms(start):
    return f"{1000 * (time.perf_counter() - start):.1f} ms"


def matrix_access():
    print("basic hstack")
    A = jz.array([[1, 2, 3], [4, 5, 6]], device=device)
    B = jz.array([[7, 8], [9, 8], [7, 6]], device=device)
    print(jz.hstack([A.T, B, A.T, B, A.T, B]).numpy(), "\n")

    print("big vstack")
    A = jz.zeros(5000, 5000, device=device)
    B = jz.zeros(5000, 5000, device=device)
    start = time.perf_counter()
    print(jz.vstack([A.T, B, A.T, B, A.T, B]).shape)
    print("time:", ms(start), "\n")

    print("index generation")
    print(np.arange(0, 10))
    print(rng.permutation(10), "\n")

    print("slicing")
    start = time.perf_counter()
    print(A[:, 123:123 + 234].shape)
    print("time:", ms(start), "\n")

    print("random accessing")
    start = time.perf_counter()
    print(A[:, 123 + rng.permutation(234)].shape)
    print("time:", ms(start), "\n")


def arithmetics():
    A = jz.randn(800, 800, device=device)
    B = jz.randn(800, 800, device=device)
    start = time.perf_counter()
    C = (((A + B).T * 100.0 @ (A + B) / 5.0 + 1.0) * 2.0 + 2.0) / 4.0
    size = norm(C)
    print(f"norm of the result {size:.1f}, time taken: {ms(start)}")
    path = os.path.join(tempfile.gettempdir(), "juzhen_demo_C.matrix")
    jz.matrixio.write_matrix(path, C.numpy())
    back = jz.matrixio.read_matrix(path)
    os.remove(path)
    print(f"written to a .matrix file and read back: {back.shape}, same values: {np.array_equal(back, C.numpy())}")


def slow_inverse():
    """Astar -= 0.1 (Astar A A - A) moves Astar towards the inverse of A."""
    A = jz.randn(500, 1000, device=device)
    A = A @ A.T / 1000.0
    Astar = jz.zeros(500, 500, device=device)
    for _ in range(10):
        start = time.perf_counter()
        Astar -= (Astar @ (A @ A) - A) * 0.1
        size = norm(Astar)
        print(f"time taken: {ms(start)}, norm {size:.4f}")
    return size


def density_ratio():
    """Fit r(x) = exp(x . theta) / N, the ratio of two densities, by gradient ascent on the likelihood."""
    d, n = 500, 5000
    Xp = jz.randn(n, d, device=device)
    Xq = jz.randn(n, d, device=device)
    theta = jz.zeros(d, 1, device=device)
    start = time.perf_counter()
    for i in range(args.steps):
        g1 = jz.sum(Xp, axis=0) / n                        # 1 x d
        e = jz.exp(Xq @ theta)                             # n x 1
        g2 = e.T @ Xq / jz.sum(e)                          # 1 x d: e.T Xq / n, divided by N = sum(e) / n
        theta -= (g2 - g1).T * 0.1
        if i % 50 == 0:
            print(f"step {i:3d}  |theta| {norm(theta):.5f}")
    size = norm(theta)
    print(f"|theta| {size:.5f}, time taken: {ms(start)}")
    return size


total = time.time()
print("matrix access")
matrix_access()
print("arithmetics")
arithmetics()
print("\nslow inverse")
inverse_norm = slow_inverse()
print("\ndensity-ratio estimation")
theta_norm = density_ratio()
print(f"\n[done] |Astar| {inverse_norm:.4f} after 10 steps, |theta| {theta_norm:.5f} after {args.steps} steps, "
      f"{jz.backend()} backend, {device}: {time.time() - total:.2f} s")
