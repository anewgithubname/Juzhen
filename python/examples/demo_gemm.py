"""Benchmark of the matrix product (GEMM).

The Python version of examples/demo_gemm.cu: ten times A3 += A1 @ A2 / DIM
with square matrices, after three untimed rounds, on the GPU (if this build
has one) and on the CPU. TFLOPS is 2 DIM^3 floating point operations per
product, divided by the time.

The default size is 2000 so that the CPU part takes seconds on a laptop; the
C++ demo uses 5000.

    python demo_gemm.py [--device cpu|gpu|both] [--dim 5000] [--steps 10]
"""

import argparse
import time

import juzhen as jz

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="both", choices=["cpu", "gpu", "both"])
parser.add_argument("--dim", type=int, default=2000)
parser.add_argument("--steps", type=int, default=10, help="timed products")
args = parser.parse_args()
dim = args.dim
jz.manual_seed(0)

print(f"{args.steps} products of two {dim} x {dim} matrices, after 3 untimed ones.")
print("TFLOPS = 2 * DIM^3 * products / seconds / 1e12")

devices = ["gpu", "cpu"] if args.device == "both" else [args.device]
results = []
for device in devices:
    if device == "gpu" and not jz.has_gpu():
        print("gpu: this build has no GPU backend (or no GPU was found), skipped")
        continue
    A1 = jz.randn(dim, dim, device=device)
    A2 = jz.randn(dim, dim, device=device)
    A3 = jz.zeros(dim, dim, device=device)
    for _ in range(3):                                     # load the kernels, fill the memory pool
        A3 += A1 @ A2 / dim
    A3[0:5, 0:5].numpy()                                   # reading a value waits for the GPU

    start = time.perf_counter()
    for _ in range(args.steps):
        A3 += A1 @ A2 / dim
    A3[0:5, 0:5].numpy()
    seconds = time.perf_counter() - start

    name = jz.backend() if device == "gpu" else "cpu"
    tflops = 2.0 * dim ** 3 * args.steps / seconds / 1e12
    results.append(f"{name} {tflops:.3f}")
    print(f"{name}: {1000 * seconds:.0f} ms, {tflops:.3f} TFLOPS")

print(f"[done] GEMM {dim} x {dim}, TFLOPS: " + ", ".join(results))
