"""The shortest training loop: one linear layer learns y = 2 x0 - x1 + 0.3.

The Python version of examples/demo_training.cu. Thirty-two samples, one
Linear layer that starts at zero, AdamW without weight decay. The script
fails when the loss has not come down, as the C++ demo does.

    python demo_training.py [--device cpu|gpu] [--steps 300]
"""

import argparse
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=300)
args = parser.parse_args()
device = args.device

j = np.arange(32, dtype=np.float32)
x = np.stack([np.sin(j), np.cos(0.7 * j)], axis=1)        # 32 samples, 2 features
y = 2 * x[:, :1] - x[:, 1:] + 0.3
X, Y = jz.array(x, device=device), jz.array(y, device=device)

net = nn.Sequential(nn.Linear(2, 1), device=device)
for p in net.parameters():                                 # start from zero, like the C++ demo
    p.assign(jz.zeros(*p.shape, device=device))
opt = optim.AdamW(net.parameters(), lr=0.03, weight_decay=0)

start = time.time()
first = last = None
for step in range(args.steps):
    opt.zero_grad()
    loss = nn.mse(net(X), Y)
    net.backward(loss.grad)
    opt.step()
    last = loss.item()
    if first is None:
        first = last

for p in net.parameters():
    print(p.name, np.round(p.value.numpy().ravel(), 4))
print(f"[done] MSE {first:.6f} -> {last:.3g} after {args.steps} steps, "
      f"{jz.backend()} backend, {device}: {time.time() - start:.2f} s")
if args.steps >= 300 and not (last < first and last < 1e-5):
    raise SystemExit("linear training did not converge")
