"""Noise that turns into writing: a rectified flow from a Gaussian to the shape of a word.

The data are points spread evenly over the letters of a word. A velocity
network v(x, t) is trained so that moving Gaussian samples along it from
t = 0 to 1 lands them on the letters: it regresses v(x_t, t) on x1 - x0 at
x_t = (1 - t) x0 + t x1. Sampling integrates dx/dt = v(x, t) with Euler steps.
The network sees sines and cosines of the position and of the time next to
the two themselves, which lets it draw edges as sharp as the letters need.

Writes a picture of the cloud at five times, and with --gif the whole flow.
Needs matplotlib (the shapes of the letters come from it).

    python text_flow.py [--text Juzhen] [--font "Microsoft YaHei"] [--gif] [--device gpu]
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

import juzhen as jz
from juzhen import nn, optim

from _data import results

parser = argparse.ArgumentParser()
parser.add_argument("--text", default="Juzhen")
parser.add_argument("--font", default=None, help="a font family that has the characters of --text")
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--iters", type=int, default=10000)
parser.add_argument("--euler-steps", type=int, default=100)
parser.add_argument("--gif", action="store_true", help="also write the flow as an animation")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
device = args.device

jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
batch, shown = 1024, 6000


def points_on(text, n):
    """n points spread evenly over the letters of text, 8 wide and centred at the origin."""
    outline = TextPath((0, 0), text, size=1, prop=FontProperties(family=args.font))
    contours = [Path(c) for c in outline.to_polygons()]
    low, high = outline.vertices.min(0), outline.vertices.max(0)
    points = np.empty((0, 2))
    while len(points) < n:                          # throw points at the box, keep those inside a letter
        tries = rng.uniform(low, high, (4 * n, 2))
        inside = sum(c.contains_points(tries) for c in contours) % 2 == 1      # in a contour, not in its hole
        points = np.vstack([points, tries[inside]])
    return ((points[:n] - (low + high) / 2) * 8 / (high - low)[0]).astype(np.float32)


def features(x, t):
    """What the network sees of a point x at time t: x, t, and sines and cosines of both at four scales."""
    waves = jz.hstack([x @ x_scales, t @ t_scales])
    return jz.hstack([x, t, jz.sin(waves), jz.cos(waves)])


def flow(n, steps):
    """Move n Gaussian points along dx/dt = v(x, t); the cloud after every Euler step."""
    x = jz.randn(n, 2, device=device)
    clouds = [x.numpy()]
    for s in range(steps):
        t = jz.ones(n, 1, device=device) * (s / steps)
        x = x + model.predict(features(x, t)) * (1 / steps)
        clouds.append(x.numpy())
    return clouds


letters = points_on(args.text, 50000)
# a point (x, y) times x_scales is x and y, each times 1, 2, 4 and 8;
# a time t times t_scales is t times pi, 2 pi, 4 pi and 8 pi
x_scales = jz.array(np.kron(np.eye(2), 2.0 ** np.arange(4)), device=device)
t_scales = jz.array(np.pi * 2.0 ** np.arange(4).reshape(1, 4), device=device)

model = nn.Sequential(                              # 27 inputs: x (2), t, 12 sines, 12 cosines
    nn.Dense(27, 256, activation="relu"),
    nn.Dense(256, activation="relu"),
    nn.Dense(256, activation="relu"),
    nn.Linear(2),
    device=device)
opt = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0)

start = time.perf_counter()
for i in range(args.iters):
    x0 = jz.randn(batch, 2, device=device)
    x1 = jz.array(letters[rng.integers(0, len(letters), batch)], device=device)
    u = jz.rand(batch, 1, device=device)
    t = 1 - u * u                                   # more of the times near 1, where the edges of the letters form
    xt = x0 * (1 - t) + x1 * t                      # t broadcasts over both columns

    opt.lr = 3e-3 * (1 - i / args.iters)            # the learning rate falls to zero in a straight line
    opt.zero_grad()
    loss = nn.mse(model(features(xt, t)), x1 - x0)
    model.backward(loss.grad)
    opt.step()
    if i % 1000 == 0 or i == args.iters - 1:
        print(f"iter {i:5d}  loss {loss.item():.4f}  ({time.perf_counter() - start:.1f} s)")

clouds = flow(shown, args.euler_steps)
folder = results("text_flow")
os.makedirs(folder, exist_ok=True)
frame = dict(xlim=(-4.6, 4.6), ylim=(-2.3, 2.3), aspect="equal", xticks=[], yticks=[])

figure, axes = plt.subplots(1, 5, figsize=(20, 2.4), subplot_kw=frame)
for axis, step in zip(axes, np.linspace(0, args.euler_steps, 5).astype(int)):
    axis.scatter(*clouds[step].T, s=0.6, color="black", linewidths=0)
    axis.set_title(f"t = {step / args.euler_steps:.2f}")
figure.savefig(os.path.join(folder, "text_flow.png"), dpi=150, bbox_inches="tight")
print("wrote", os.path.join(folder, "text_flow.png"))

if args.gif:
    figure, axis = plt.subplots(figsize=(6, 3), subplot_kw=frame)
    dots = axis.scatter(*clouds[0].T, s=0.8, color="black", linewidths=0)
    order = list(range(0, args.euler_steps + 1, 2)) + [args.euler_steps] * 20     # hold the last frame
    movie = FuncAnimation(figure, lambda k: dots.set_offsets(clouds[order[k]]), frames=len(order))
    movie.save(os.path.join(folder, "text_flow.gif"), writer=PillowWriter(fps=25))
    print("wrote", os.path.join(folder, "text_flow.gif"))
