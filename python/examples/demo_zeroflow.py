"""The zero-flow phenomenon of rectified flows, on 2-D toy data.

The computation of examples/demo_zeroflow_web.cu without the web page
(Wang, Wang, Liu & Suzuki, "Zero-Flow Encoders", arXiv:2602.00797). A
rectified flow trained with INDEPENDENT pairs of a source and a target
distribution has the velocity field v_t(z) = 0 at t = 0.5 everywhere if and
only if the two distributions are the same, and v_t = -v_{1-t} in that case.

A small network (x, y, t) -> (vx, vy) is trained, then 300 particles of the
source are moved from t = 0 to t = 1 in 50 Euler steps. The mean speed of
the particles is printed along the way: with --source equal to --target it
dips towards zero at t = 0.5, otherwise it does not.

    python demo_zeroflow.py [--source mixture] [--target mixture] [--device cpu|gpu] [--steps 4000]
"""

import argparse
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

DATASETS = ["gaussian", "mixture", "moons", "ring", "spiral"]

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--source", default="mixture", choices=DATASETS)
parser.add_argument("--target", default="mixture", choices=DATASETS)
parser.add_argument("--steps", type=int, default=4000, help="training steps")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--save", help="write the particle paths to this .npz file")
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)


def sample(name, n):
    """n points of a toy data set, all roughly inside [-3.5, 3.5]^2."""
    g = lambda: rng.standard_normal(n)
    u = lambda: rng.random(n)
    if name == "mixture":
        c = np.where(u() < 0.5, -1.8, 1.8)
        x, y = c + 0.5 * g(), c + 0.5 * g()
    elif name == "moons":
        th = np.pi * u()
        upper = u() < 0.5
        x = np.where(upper, 2 * np.cos(th) - 1, -2 * np.cos(th) + 1) + 0.15 * g()
        y = np.where(upper, 2 * np.sin(th) - 0.6, -2 * np.sin(th) + 0.6) + 0.15 * g()
    elif name == "ring":
        th, r = 2 * np.pi * u(), 2.2 + 0.15 * g()
        x, y = r * np.cos(th), r * np.sin(th)
    elif name == "spiral":
        s = u()
        th, r = 4 * np.pi * s, 0.4 + 2.6 * s
        x, y = r * np.cos(th) + 0.1 * g(), r * np.sin(th) + 0.1 * g()
    else:
        x, y = 0.8 * g(), 0.8 * g()
    return jz.array(np.stack([x, y], axis=1), device=device)        # n x 2


batch = 256
net = nn.Sequential(nn.Dense(3, 128, activation="relu"), nn.Dense(128, activation="relu"),
                    nn.Dense(128, activation="relu"), nn.Linear(2), device=device)
opt = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)

start = time.time()
for i in range(args.steps):
    X0, X1 = sample(args.source, batch), sample(args.target, batch)  # drawn independently of each other
    t = jz.rand(batch, 1, device=device)
    Xt = X0 * (1 - t) + X1 * t                                       # t broadcasts over the two coordinates
    opt.zero_grad()
    loss = nn.mse(net(jz.hstack([Xt, t])), X1 - X0)                  # regress the velocity X1 - X0
    net.backward(loss.grad)
    opt.step()
    if i % 500 == 0 or i == args.steps - 1:
        print(f"iter {i:5d}  loss {loss.item():.4f}")
train_seconds = time.time() - start

# Move particles of the source along the learned field and watch their speed.
M, K = 300, 50
Z = sample(args.source, M)
paths, speeds = [Z.numpy()], []
for k in range(K + 1):
    V = net.predict(jz.hstack([Z, jz.ones(M, 1, device=device) * (k / K)]))
    speeds.append(float(jz.mean(jz.sqrt(jz.sum(V * V, axis=1))).item()))
    if k % 5 == 0:
        print(f"t = {k / K:.2f}  mean speed {speeds[-1]:.4f}")
    if k < K:
        Z = Z + V / K                                                # Euler step
        paths.append(Z.numpy())

if args.save:
    np.savez(args.save, paths=np.stack(paths), speeds=np.array(speeds))
    print(f"saved the particle paths to {args.save}")

middle, ends = speeds[K // 2], 0.5 * (speeds[0] + speeds[K])
print(f"[done] {args.source} -> {args.target}: mean speed {middle:.4f} at t = 0.5, {ends:.4f} at the ends "
      f"(ratio {middle / ends:.3f}), loss {loss.item():.4f} after {args.steps} steps, "
      f"{jz.backend()} backend, {device}: {train_seconds:.2f} s of training")
