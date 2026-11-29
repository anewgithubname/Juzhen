"""A small network for regression on synthetic data.

The Python version of examples/helloworld_nn.cu: 5000 samples in ten
dimensions, y = x . beta + noise of standard deviation 0.5, a network of two
tanh layers (16 and 4 units) and a linear output, AdamW without weight decay,
batches of 50. The test error is printed every 1000 steps; the best a model
can reach is the variance of the noise, 0.25.

    python helloworld_nn.py [--device cpu|gpu] [--steps 10001]
"""

import argparse
import time

import juzhen as jz
from juzhen import nn, optim

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=10001)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)

n, d, batch = 5000, 10, 50
beta = jz.randn(d, 1, device=device)


def dataset():
    X = jz.randn(n, d, device=device)
    return X, X @ beta + jz.randn(n, 1, device=device) * 0.5


X, Y = dataset()
X_test, Y_test = dataset()

net = nn.Sequential(nn.Dense(d, 16), nn.Dense(4), nn.Linear(1), device=device)
opt = optim.AdamW(net.parameters(), weight_decay=0)       # the default learning rate, 1e-4

start = time.time()
test = None
for step in range(args.steps):
    k = step % (n // batch)
    X_i, Y_i = X[k * batch:(k + 1) * batch], Y[k * batch:(k + 1) * batch]

    opt.zero_grad()
    net.backward(nn.mse(net(X_i), Y_i).grad)
    opt.step()

    if step % 1000 == 0 or step == args.steps - 1:
        test = nn.mse(net.predict(X_test), Y_test).item()
        print(f"step {step:5d}  test mse {test:.4f}")

print(f"[done] test mse {test:.4f} after {args.steps} steps (noise level 0.25), "
      f"{jz.backend()} backend, {device}: {time.time() - start:.2f} s")
