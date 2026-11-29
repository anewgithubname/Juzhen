"""PageRank by power iteration on a three-page web.

The Python version of examples/pagerank.cu. Page A links to B and C, page B
to A and C, page C to A. A row vector of popularity is multiplied by the
link matrix and normalised, ten times.

    python pagerank.py [--device cpu|gpu] [--steps 10]
"""

import argparse
import time

import juzhen as jz

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=10)
args = parser.parse_args()
device = args.device

# links[i, j] = 1 when page i links to page j
links = jz.array([[0, 1, 1],
                  [1, 0, 1],
                  [1, 0, 0]], device=device)
p = jz.ones(1, 3, device=device) / 3                # everyone starts equally popular

start = time.time()
for step in range(args.steps):
    p = p @ links                                   # popularity flows along the links
    p = p / jz.sum(p)                               # and sums to one again
    print(f"step {step + 1:2d}  " + "  ".join(f"{v:.4f}" for v in p.numpy().ravel()))

a, b, c = p.numpy().ravel()
print(f"[done] popularity A {a:.4f}  B {b:.4f}  C {c:.4f} after {args.steps} steps, "
      f"{jz.backend()} backend, {device}: {time.time() - start:.2f} s")
