"""Two Gaussian blobs and a wide network: binary classification.

The Python version of examples/demo_classification.cu. 50000 points in the
plane, half around (-2, -2) and half around (2, 2), a network of 4096 and
128 tanh units with two outputs, softmax cross-entropy, AdamW without weight
decay, batches of 500. The misclassification rate on a second sample is
printed every 1000 steps.

The default is 301 steps (about a minute on a CPU); the C++ demo runs 2001.

    python demo_classification.py [--device cpu|gpu] [--steps 2001]
"""

import argparse
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=301)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

n, d, k, batch = 50000, 2, 2, 500


def dataset():
    x = np.concatenate([rng.standard_normal((n // 2, d)) - 2, rng.standard_normal((n // 2, d)) + 2])
    labels = np.repeat([0, 1], n // 2)
    order = rng.permutation(n)
    return x[order].astype(np.float32), labels[order]


x, labels = dataset()
x_test, labels_test = dataset()
X_test = jz.array(x_test, device=device)
print(f"X: {x.shape}, labels: {labels.shape}")

net = nn.Sequential(nn.Dense(d, 4096), nn.Dense(128), nn.Linear(k), device=device)
opt = optim.AdamW(net.parameters(), weight_decay=0)


def test_error():
    wrong = 0
    for i in range(0, n, 5000):                            # in pieces: 4096 units for 50000 points at once is 800 MB
        wrong += int((jz.argmax(net.predict(X_test[i:i + 5000])) != labels_test[i:i + 5000]).sum())
    return wrong / n


start = time.time()
error = None
for step in range(args.steps):
    b = step % (n // batch)
    X_i = jz.array(x[b * batch:(b + 1) * batch], device=device)
    y_i = labels[b * batch:(b + 1) * batch]                # class numbers; no one-hot matrix needed

    opt.zero_grad()
    net.backward(nn.softmax_cross_entropy(net(X_i), y_i).grad)
    opt.step()

    if step % 1000 == 0 or step == args.steps - 1:
        error = test_error()
        print(f"step {step:5d}  misclassification rate {error:.4f}")

print(f"[done] misclassification rate {error:.4f} after {args.steps} steps, "
      f"{jz.backend()} backend, {device}: {time.time() - start:.2f} s")
