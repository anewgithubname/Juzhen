"""Small machine learning and deep learning programs, Juzhen against PyTorch and against numpy.

    python learning_vs_torch.py all                       # both libraries, every device both have
    python learning_vs_torch.py all --devices cpu
    python learning_vs_torch.py run --lib juzhen --device gpu --out juzhen_gpu.json
    python learning_vs_torch.py compare juzhen_gpu.json torch_gpu.json     # torch file optional
    python learning_vs_torch.py run --lib mlx --device gpu --out mlx_gpu.json      # Apple's MLX, on a Mac
    python learning_vs_torch.py compare juzhen_gpu.json mlx_gpu.json

The companion of linalg_vs_torch.py, one level up: whole programs instead of single operations. Each is
written three times, for Juzhen, for PyTorch and (the four without a network) for numpy in float64, on the
same data, with the same starting point and the same number of steps, so the numbers they end with can be
compared directly:

    least squares         gradient descent on |Xw - y|^2
    logistic regression   gradient descent on the cross-entropy
    k-means               Lloyd's iterations, the nearest centre found on the device
    power iteration       the largest eigenvalue of a covariance matrix
    MLP classifier        64-256-256-10 with ReLU, AdamW, softmax cross-entropy, one pass in batches of 256
    MLP regression        1-64-64-1 with tanh, AdamW, squared error
    CNN classifier        two 3 x 3 convolutions (the second with stride 2) and a linear layer on 12 x 12 images

The networks start from the same weights in both libraries and see the same batches in the same order, so
their loss curves can be laid side by side: the first loss has to agree to rounding, later ones drift apart
slowly as rounding differences grow. A build of Juzhen has its convolutions on one device (the GPU if it
has one); on the other device the CNN is left out.

Each library runs in a process of its own. A program runs twice and the second run is timed, from its first
step to the moment the device has finished its last; the time is per step, in milliseconds.

MLX builds a graph and computes it when asked. Its programs ask at the end of every step (mx.eval), as its
own examples do; --mlx-compile also hands each training step to mx.compile.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from linalg_vs_torch import environment, torch_gpu  # noqa: E402

PROGRAMS = ["least squares", "logistic regression", "k-means", "power iteration", "MLP classifier", "MLP regression",
            "CNN classifier"]
BATCH = 256
CNN_BATCH = 64


def data():
    """Everything the programs need, as numpy arrays (float32 unless they are labels)."""
    import numpy as np
    rng = np.random.default_rng(0)
    f = np.float32
    d = {}
    # least squares and logistic regression: 20000 samples, 200 features
    X = rng.standard_normal((20000, 200), dtype=f)
    w = rng.standard_normal((200, 1), dtype=f)
    d["ls"] = (X, X @ w + 0.1 * rng.standard_normal((20000, 1), dtype=f))
    d["logit"] = (X, (rng.random((20000, 1)) < 1 / (1 + np.exp(-(X @ w) / 4))).astype(f))
    # k-means: 16 groups in 32 dimensions; the first 16 points are the starting centres
    centres = 3 * rng.standard_normal((16, 32), dtype=f)
    points = centres[rng.integers(0, 16, 20000)] + rng.standard_normal((20000, 32), dtype=f)
    d["kmeans"] = (points, points[:16].copy())
    # power iteration: the covariance of 4096 samples in 1024 dimensions with a few strong directions
    Z = rng.standard_normal((4096, 1024), dtype=f)
    Z[:, :8] *= np.linspace(6, 2, 8, dtype=f)
    d["power"] = (Z.T @ Z / 4096).astype(f)
    # classifier: 10 groups in 64 dimensions, close enough to overlap; 200 batches to train on, 5000 to test
    means = 0.55 * rng.standard_normal((10, 64), dtype=f)
    labels = rng.integers(0, 10, 200 * BATCH + 5000)
    features = means[labels] + rng.standard_normal((len(labels), 64), dtype=f)
    d["classify"] = (features[: 200 * BATCH], labels[: 200 * BATCH], features[200 * BATCH:], labels[200 * BATCH:])
    d["classify_weights"] = [(np.sqrt(2 / i) * rng.standard_normal((o, i))).astype(f)
                             for i, o in ((64, 256), (256, 256))] + [(rng.standard_normal((10, 256)) / 16).astype(f)]
    # regression: sin(3x) on [-pi, pi]
    x = rng.uniform(-np.pi, np.pi, (300 * BATCH, 1)).astype(f)
    d["regress"] = (x, np.sin(3 * x))
    d["regress_weights"] = [(rng.standard_normal((o, i)) / np.sqrt(i)).astype(f) for i, o in ((1, 64), (64, 64), (64, 1))]
    # images: 4 kinds of 12 x 12 pictures (a smooth pattern each) under noise; 120 batches of 64 to train on, 10 to test
    patterns = rng.standard_normal((4, 12, 12)).astype(f)
    patterns = (patterns + np.roll(patterns, 1, 1) + np.roll(patterns, 1, 2) + np.roll(patterns, (1, 1), (1, 2))) / 2
    kinds = rng.integers(0, 4, 130 * CNN_BATCH)
    images = (0.5 * patterns[kinds] + rng.standard_normal((len(kinds), 12, 12), dtype=f)).reshape(len(kinds), 144)
    cut = 120 * CNN_BATCH
    d["images"] = (images[:cut], kinds[:cut], images[cut:], kinds[cut:])
    # kernels as PyTorch shapes them: out x in x height x width
    d["image_weights"] = [(np.sqrt(2 / 9) * rng.standard_normal((8, 1, 3, 3))).astype(f),
                          (np.sqrt(2 / 72) * rng.standard_normal((8, 8, 3, 3))).astype(f),
                          (rng.standard_normal((4, 288)) / np.sqrt(288)).astype(f)]
    return d


# ------------------------------------------------------------------ numpy, float64: the reference

def numpy_programs(d):
    import numpy as np
    f = np.float64

    def least_squares():
        X, y = (a.astype(f) for a in d["ls"])
        w = np.zeros((X.shape[1], 1))
        for _ in range(100):
            w -= 0.2 * (X.T @ (X @ w - y)) * (2 / len(X))
        exact = np.linalg.lstsq(X, y, rcond=None)[0]
        return {"loss": float(np.mean((X @ w - y) ** 2)), "distance to the exact solution": float(np.abs(w - exact).max())}

    def logistic():
        X, y = (a.astype(f) for a in d["logit"])
        w = np.zeros((X.shape[1], 1))
        for _ in range(100):
            w -= (X.T @ (1 / (1 + np.exp(-(X @ w))) - y)) / len(X)
        p = 1 / (1 + np.exp(-(X @ w)))
        return {"loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                "accuracy": float(np.mean((p > 0.5) == (y > 0.5)))}

    def kmeans():
        X, C = (a.astype(f) for a in d["kmeans"])
        x2 = (X * X).sum(1, keepdims=True)
        for _ in range(10):
            D = x2 - 2 * X @ C.T + (C * C).sum(1)[None]
            H = (D == D.min(1, keepdims=True)).astype(f)
            C = (H.T @ X) / H.sum(0)[:, None]
        D = x2 - 2 * X @ C.T + (C * C).sum(1)[None]
        return {"mean squared distance": float(D.min(1).mean())}

    def power():
        A = d["power"].astype(f)
        v = np.ones((len(A), 1)) / np.sqrt(len(A))
        for _ in range(50):
            v = A @ v
            v /= np.sqrt((v * v).sum())
        return {"eigenvalue": float((v.T @ A @ v).item()), "largest eigenvalue (eigh)": float(np.linalg.eigvalsh(A)[-1])}

    return {"least squares": least_squares, "logistic regression": logistic, "k-means": kmeans, "power iteration": power}


# ------------------------------------------------------------------ Juzhen

def juzhen_programs(d, device):
    import numpy as np
    import juzhen as jz
    from juzhen import nn, optim

    def on(a):
        return jz.array(a, device=device)

    def least_squares():
        X, y = map(on, d["ls"])
        w = jz.zeros(X.shape[1], 1, device=device)
        yield
        for _ in range(100):
            w -= (X.T @ (X @ w - y)) * (0.2 * 2 / X.shape[0])
        yield 100
        yield {"loss": jz.mean(jz.square(X @ w - y)).item()}

    def logistic():
        X, y = map(on, d["logit"])
        w = jz.zeros(X.shape[1], 1, device=device)
        yield
        for _ in range(100):
            w -= (X.T @ (jz.sigmoid(X @ w) - y)) / X.shape[0]
        yield 100
        p = jz.sigmoid(X @ w)
        yield {"loss": -jz.mean(y * jz.log(p) + (1 - y) * jz.log(1 - p)).item(),
               "accuracy": jz.mean((p > 0.5) == (y > 0.5)).item()}

    def kmeans():
        X, C = map(on, d["kmeans"])
        x2 = jz.sum(X * X, 1)
        yield
        for _ in range(10):
            D = x2 - 2 * (X @ C.T) + jz.sum(C * C, 1).T
            H = D == jz.min(D, 1)
            C = (H.T @ X) / jz.sum(H, 0).T
        yield 10
        D = x2 - 2 * (X @ C.T) + jz.sum(C * C, 1).T
        yield {"mean squared distance": jz.mean(jz.min(D, 1)).item()}

    def power():
        A = on(d["power"])
        v = jz.ones(A.shape[0], 1, device=device) / np.sqrt(A.shape[0])
        yield
        for _ in range(50):
            v = A @ v
            v = v / jz.sqrt(jz.sum(v * v))
        yield 50
        yield {"eigenvalue": (v.T @ A @ v).item()}

    def train(layers, weights, X, Y, loss_fn, lr, labels, batch=BATCH):
        net = nn.Sequential(*layers, device=device)
        net.build(X.shape[1])
        state = net.state_dict()
        for k, w in enumerate(weights):
            # a convolution keeps its kernels as one column, in the order of PyTorch's out x in x height x width
            state[f"layer{k}.weight"] = w.reshape(state[f"layer{k}.weight"].shape)
            state[f"layer{k}.bias"] = np.zeros_like(state[f"layer{k}.bias"])
        net.load_state_dict(state)
        opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        steps = len(X) // batch
        xs = [on(X[i * batch:(i + 1) * batch]) for i in range(steps)]
        ys = [Y[i * batch:(i + 1) * batch] if labels else on(Y[i * batch:(i + 1) * batch]) for i in range(steps)]
        losses = []
        yield
        for x, y in zip(xs, ys):
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            net.backward(loss.grad)
            opt.step()
            losses.append(loss.value)
        yield steps
        yield net, [l.item() for l in losses]

    def classifier():
        X, y, Xt, yt = d["classify"]
        run = train([nn.Dense(64, 256, "relu"), nn.Dense(256, "relu"), nn.Linear(10)], d["classify_weights"],
                    X, y, nn.softmax_cross_entropy, 1e-3, True)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        yield {"losses": losses, "test accuracy": float(np.mean(jz.argmax(net.predict(on(Xt))) == yt))}

    def regression():
        X, Y = d["regress"]
        run = train([nn.Dense(1, 64, "tanh"), nn.Dense(64, "tanh"), nn.Linear(1)], d["regress_weights"],
                    X, Y, nn.mse, 3e-3, False)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        yield {"losses": losses}

    def cnn():
        X, y, Xt, yt = d["images"]
        B = CNN_BATCH
        run = train([nn.Conv2d(1, 8, 3, image_size=12, batch_size=B, padding=1),
                     nn.Conv2d(8, 8, 3, image_size=12, batch_size=B, padding=1, stride=2), nn.Linear(4)],
                    d["image_weights"], X, y, nn.softmax_cross_entropy, 1e-3, True, batch=B)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        right = sum(int(np.sum(jz.argmax(net.predict(on(Xt[i:i + B]))) == yt[i:i + B])) for i in range(0, len(Xt), B))
        yield {"losses": losses, "test accuracy": right / len(Xt)}

    return {"least squares": least_squares, "logistic regression": logistic, "k-means": kmeans,
            "power iteration": power, "MLP classifier": classifier, "MLP regression": regression,
            "CNN classifier": cnn}, jz.synchronize


# ------------------------------------------------------------------ PyTorch

def torch_programs(d, device):
    import numpy as np
    import torch
    where = "cpu" if device == "cpu" else torch_gpu()
    sync = (lambda: None) if device == "cpu" else torch.cuda.synchronize if where == "cuda" else torch.mps.synchronize

    def on(a):
        return torch.from_numpy(a).to(where)

    def least_squares():
        X, y = map(on, d["ls"])
        w = torch.zeros(X.shape[1], 1, device=where)
        yield
        for _ in range(100):
            w -= (X.T @ (X @ w - y)) * (0.2 * 2 / X.shape[0])
        yield 100
        yield {"loss": torch.mean((X @ w - y) ** 2).item()}

    def logistic():
        X, y = map(on, d["logit"])
        w = torch.zeros(X.shape[1], 1, device=where)
        yield
        for _ in range(100):
            w -= (X.T @ (torch.sigmoid(X @ w) - y)) / X.shape[0]
        yield 100
        p = torch.sigmoid(X @ w)
        yield {"loss": -torch.mean(y * torch.log(p) + (1 - y) * torch.log(1 - p)).item(),
               "accuracy": torch.mean(((p > 0.5) == (y > 0.5)).float()).item()}

    def kmeans():
        X, C = map(on, d["kmeans"])
        x2 = (X * X).sum(1, keepdim=True)
        yield
        for _ in range(10):
            D = x2 - 2 * (X @ C.T) + (C * C).sum(1)[None]
            H = (D == D.min(1, keepdim=True).values).float()
            C = (H.T @ X) / H.sum(0)[:, None]
        yield 10
        D = x2 - 2 * (X @ C.T) + (C * C).sum(1)[None]
        yield {"mean squared distance": D.min(1).values.mean().item()}

    def power():
        A = on(d["power"])
        v = torch.ones(A.shape[0], 1, device=where) / np.sqrt(A.shape[0])
        yield
        for _ in range(50):
            v = A @ v
            v = v / torch.sqrt((v * v).sum())
        yield 50
        yield {"eigenvalue": (v.T @ A @ v).item()}

    def train(sizes, activation, weights, X, Y, loss_fn, lr, labels, batch=BATCH, layers=None):
        if layers is None:
            layers = []
            for k, (i, o) in enumerate(zip(sizes, sizes[1:])):
                layers.append(torch.nn.Linear(i, o))
                if k < len(sizes) - 2:
                    layers.append(activation())
        net = torch.nn.Sequential(*layers).to(where)
        linear = [m for m in net if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]
        with torch.no_grad():
            for m, w in zip(linear, weights):
                m.weight.copy_(on(w))
                m.bias.zero_()
        # as Juzhen's AdamW: the weights decay, the biases do not
        opt = torch.optim.AdamW([{"params": [m.weight for m in linear], "weight_decay": 0.01},
                                 {"params": [m.bias for m in linear], "weight_decay": 0.0}], lr=lr)
        steps = len(X) // batch
        xs = [on(X[i * batch:(i + 1) * batch]) for i in range(steps)]
        ys = [on(Y[i * batch:(i + 1) * batch]) for i in range(steps)]
        losses = []
        yield
        for x, y in zip(xs, ys):
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        yield steps
        yield net, [l.item() for l in losses]

    def classifier():
        X, y, Xt, yt = d["classify"]
        run = train([64, 256, 256, 10], torch.nn.ReLU, d["classify_weights"], X, y,
                    torch.nn.functional.cross_entropy, 1e-3, True)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        with torch.no_grad():
            accuracy = float(np.mean(net(on(Xt)).argmax(1).cpu().numpy() == yt))
        yield {"losses": losses, "test accuracy": accuracy}

    def regression():
        X, Y = d["regress"]
        run = train([1, 64, 64, 1], torch.nn.Tanh, d["regress_weights"], X, Y,
                    lambda p, t: ((p - t) ** 2).sum(1).mean(), 3e-3, False)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        yield {"losses": losses}

    def cnn():
        X, y, Xt, yt = d["images"]
        layers = [torch.nn.Unflatten(1, (1, 12, 12)), torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.ReLU(),
                  torch.nn.Conv2d(8, 8, 3, padding=1, stride=2), torch.nn.ReLU(), torch.nn.Flatten(),
                  torch.nn.Linear(288, 4)]
        run = train(None, None, d["image_weights"], X, y, torch.nn.functional.cross_entropy, 1e-3, True,
                    batch=CNN_BATCH, layers=layers)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        with torch.no_grad():
            accuracy = float(np.mean(net(on(Xt)).argmax(1).cpu().numpy() == yt))
        yield {"losses": losses, "test accuracy": accuracy}

    return {"least squares": least_squares, "logistic regression": logistic, "k-means": kmeans,
            "power iteration": power, "MLP classifier": classifier, "MLP regression": regression,
            "CNN classifier": cnn}, sync


# ------------------------------------------------------------------ MLX

def mlx_programs(d, device, compiled=False):
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
    sync = getattr(mx, "synchronize", lambda: None)

    def on(a):
        a = mx.array(a if a.dtype == np.float32 else a.astype(np.int32))
        mx.eval(a)
        return a

    def least_squares():
        X, y = map(on, d["ls"])
        w = mx.zeros((X.shape[1], 1))
        yield
        for _ in range(100):
            w = w - (X.T @ (X @ w - y)) * (0.2 * 2 / X.shape[0])
            mx.eval(w)
        yield 100
        yield {"loss": mx.mean((X @ w - y) ** 2).item()}

    def logistic():
        X, y = map(on, d["logit"])
        w = mx.zeros((X.shape[1], 1))
        yield
        for _ in range(100):
            w = w - (X.T @ (mx.sigmoid(X @ w) - y)) / X.shape[0]
            mx.eval(w)
        yield 100
        p = mx.sigmoid(X @ w)
        yield {"loss": -mx.mean(y * mx.log(p) + (1 - y) * mx.log(1 - p)).item(),
               "accuracy": mx.mean(((p > 0.5) == (y > 0.5)).astype(mx.float32)).item()}

    def kmeans():
        X, C = map(on, d["kmeans"])
        x2 = (X * X).sum(1, keepdims=True)
        mx.eval(x2)
        yield
        for _ in range(10):
            D = x2 - 2 * (X @ C.T) + (C * C).sum(1)[None]
            H = (D == D.min(1, keepdims=True)).astype(mx.float32)
            C = (H.T @ X) / H.sum(0)[:, None]
            mx.eval(C)
        yield 10
        D = x2 - 2 * (X @ C.T) + (C * C).sum(1)[None]
        yield {"mean squared distance": D.min(1).mean().item()}

    def power():
        A = on(d["power"])
        v = mx.ones((A.shape[0], 1)) / np.sqrt(A.shape[0])
        yield
        for _ in range(50):
            v = A @ v
            v = v / mx.sqrt((v * v).sum())
            mx.eval(v)
        yield 50
        yield {"eigenvalue": (v.T @ A @ v).item()}

    def only(tree, name):
        return tree_unflatten([(k, v) for k, v in tree_flatten(tree) if k.endswith(name)])

    def train(net, weights, X, Y, loss_fn, lr, batch=BATCH):
        with_weights = [m for m in net.layers if isinstance(m, (nn.Linear, nn.Conv2d))]
        for m, w in zip(with_weights, weights):
            m.weight = mx.array(w)
            m.bias = mx.zeros_like(m.bias)
        # as Juzhen's AdamW: the weights decay, the biases do not; and with the bias correction MLX leaves out
        opt_w = optim.AdamW(learning_rate=lr, weight_decay=0.01, bias_correction=True)
        opt_b = optim.AdamW(learning_rate=lr, weight_decay=0.0, bias_correction=True)
        mx.eval(net.parameters())
        loss_and_grad = nn.value_and_grad(net, lambda x, y: loss_fn(net(x), y))

        def step(x, y):
            loss, grads = loss_and_grad(x, y)
            opt_w.update(net, only(grads, "weight"))
            opt_b.update(net, only(grads, "bias"))
            return loss

        state = [net.state, opt_w.state, opt_b.state]
        if compiled:
            step = mx.compile(step, inputs=state, outputs=state)
        steps = len(X) // batch
        xs = [on(X[i * batch:(i + 1) * batch]) for i in range(steps)]
        ys = [on(Y[i * batch:(i + 1) * batch]) for i in range(steps)]
        losses = []
        yield
        for x, y in zip(xs, ys):
            loss = step(x, y)
            mx.eval(state, loss)
            losses.append(loss)
        yield steps
        yield net, [l.item() for l in losses]

    def classifier():
        X, y, Xt, yt = d["classify"]
        net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
        run = train(net, d["classify_weights"], X, y, lambda p, t: nn.losses.cross_entropy(p, t, reduction="mean"), 1e-3)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        yield {"losses": losses, "test accuracy": float(np.mean(np.array(mx.argmax(net(on(Xt)), axis=1)) == yt))}

    def regression():
        X, Y = d["regress"]
        net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        run = train(net, d["regress_weights"], X, Y, lambda p, t: ((p - t) ** 2).sum(1).mean(), 3e-3)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        yield {"losses": losses}

    def cnn():
        X, y, Xt, yt = d["images"]
        # MLX keeps images as height x width x channels: the kernels and the columns of the last layer,
        # which the data has in PyTorch's order, are reordered once here
        k1, k2, last = d["image_weights"]
        weights = [k1.transpose(0, 2, 3, 1), k2.transpose(0, 2, 3, 1),
                   last.reshape(4, 8, 6, 6).transpose(0, 2, 3, 1).reshape(4, 288)]
        net = nn.Sequential(lambda x: x.reshape(-1, 12, 12, 1), nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                            nn.Conv2d(8, 8, 3, padding=1, stride=2), nn.ReLU(), lambda x: x.reshape(x.shape[0], -1),
                            nn.Linear(288, 4))
        run = train(net, weights, X, y, lambda p, t: nn.losses.cross_entropy(p, t, reduction="mean"), 1e-3,
                    batch=CNN_BATCH)
        yield next(run)
        yield next(run)
        net, losses = next(run)
        yield {"losses": losses, "test accuracy": float(np.mean(np.array(mx.argmax(net(on(Xt)), axis=1)) == yt))}

    return {"least squares": least_squares, "logistic regression": logistic, "k-means": kmeans,
            "power iteration": power, "MLP classifier": classifier, "MLP regression": regression,
            "CNN classifier": cnn}, sync


# ------------------------------------------------------------------ running and comparing

def timed(program, sync):
    """Run a program (a generator: set up, yield, work, yield the steps, yield the result); ms per step."""
    run = program()
    next(run)
    sync()
    start = time.perf_counter()
    steps = next(run)
    sync()
    seconds = time.perf_counter() - start
    return next(run), seconds / steps * 1e3


def run(lib, device, out, mlx_compile=False):
    d = data()
    if lib == "numpy":
        report = {"environment": {"lib": "numpy float64"}, "results": {n: p() for n, p in numpy_programs(d).items()}}
    else:
        if lib == "torch":
            if device == "gpu" and torch_gpu() is None:
                sys.exit("this PyTorch has no GPU device")
            programs, sync = torch_programs(d, device)
        elif lib == "mlx":
            programs, sync = mlx_programs(d, device, mlx_compile)
        else:
            import juzhen as jz
            if device == "gpu" and not jz.has_gpu():
                sys.exit("this Juzhen build has no GPU")
            programs, sync = juzhen_programs(d, device)
        report = {"environment": environment(lib, device), "results": {}}
        if mlx_compile:
            report["environment"]["compiled steps"] = True
        for name in PROGRAMS:
            try:
                timed(programs[name], sync)                  # the first run warms everything up
            except ValueError as error:
                if "is not available on device" not in str(error):
                    raise
                report["results"][name] = {"not available": str(error)}
                print(f"{lib:>6} {device} {name:<20} left out: {error}", flush=True)
                continue
            result, ms = timed(programs[name], sync)
            result["ms per step"] = ms
            report["results"][name] = result
            shown = {k: v for k, v in result.items() if k != "losses"}
            print(f"{lib:>6} {device} {name:<20} {json.dumps(shown)}", flush=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)


def compare(juzhen_file, torch_file=None, numpy_file=None):
    """Print the comparison as a table; returns the number of disagreements."""
    ours = json.load(open(juzhen_file))
    theirs = json.load(open(torch_file)) if torch_file else None
    reference = json.load(open(numpy_file))["results"] if numpy_file else {}
    lib = theirs["environment"]["lib"] if theirs else "torch"                  # torch or mlx
    print(f"\n## {ours['environment']['device']}")
    print("juzhen:", json.dumps(ours["environment"]))
    if theirs:
        print(f"{lib}: ", json.dumps(theirs["environment"]))
    print(f"\n| program | quantity | juzhen | {lib} | numpy float64 | agree |")
    print("|---|---|---|---|---|---|")
    bad = 0

    def row(name, quantity, mine, other, exact, tolerance):
        nonlocal bad
        against = [v for v in (other, exact) if v is not None]
        ok = all(abs(mine - v) <= tolerance * max(abs(v), 1e-3) for v in against)
        bad += not ok
        show = lambda v: "" if v is None else f"{v:.6g}"   # noqa: E731
        print(f"| {name} | {quantity} | {show(mine)} | {show(other)} | {show(exact)} | "
              f"{'yes' if ok else 'NO'}{'' if against else ' (nothing to compare with)'} |")

    left_out = [name for name in PROGRAMS if "not available" in ours["results"].get(name, {"not available": ""})]
    for name in PROGRAMS:
        if name in left_out:
            print(f"| {name} | | left out: no convolution on this device in this build | | | |")
            continue
        mine = ours["results"][name]
        other = theirs["results"].get(name, {}) if theirs else {}
        exact = reference.get(name, {})
        if "losses" in mine:
            there = other.get("losses")
            # the same weights and the same batch: the first loss is the same number up to rounding; after
            # that the two libraries round differently and the curves separate slowly
            for step, tolerance in ((0, 1e-4), (10, 1e-2), (50, 5e-2)):
                row(name, f"loss at step {step}", mine["losses"][step], there[step] if there else None, None, tolerance)
            tail = lambda l: sum(l[-20:]) / 20                # noqa: E731
            row(name, "mean of the last 20 losses", tail(mine["losses"]), tail(there) if there else None, None, 0.15)
        for quantity in mine:
            if quantity in ("losses", "ms per step"):
                continue
            row(name, quantity, mine[quantity], other.get(quantity), exact.get(quantity),
                0.02 if quantity == "test accuracy" else 2e-3)
        for quantity, value in exact.items():
            if quantity not in mine:
                print(f"| {name} | {quantity} | | | {value:.6g} | |")
    if theirs:
        print(f"\nmilliseconds per step; the last column is {lib} / juzhen (above 1: juzhen is faster)\n")
        print(f"| program | juzhen | {lib} | {lib} / juzhen |")
        print("|---|---|---|---|")
        for name in PROGRAMS:
            if name in left_out or name not in theirs["results"]:
                continue
            a, b = ours["results"][name]["ms per step"], theirs["results"][name]["ms per step"]
            print(f"| {name} | {a:.3f} | {b:.3f} | {b / a:.2f} |")
    print(f"\n{'every number agrees' if not bad else str(bad) + ' NUMBERS DISAGREE'} "
          "(to 0.2%; losses along training and accuracies more loosely, see compare())")
    return bad


def run_all(devices, folder):
    os.makedirs(folder, exist_ok=True)
    me = [sys.executable, os.path.abspath(__file__), "run"]
    numpy_file = os.path.join(folder, "numpy.json")
    subprocess.run(me + ["--lib", "numpy", "--out", numpy_file], check=True)
    bad = 0
    for device in devices:
        files = {}
        for lib in ("juzhen", "torch"):
            out = os.path.join(folder, f"{lib}_{device}.json")
            if subprocess.run(me + ["--lib", lib, "--device", device, "--out", out]).returncode == 0:
                files[lib] = out
            else:
                print(f"{lib} could not run on {device} here")
        if "juzhen" in files:
            bad += compare(files["juzhen"], files.get("torch"), numpy_file)
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--lib", choices=["juzhen", "torch", "mlx", "numpy"], required=True)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--mlx-compile", action="store_true", help="MLX: compile each training step (mx.compile)")
    p = commands.add_parser("all")
    p.add_argument("--devices", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    p.add_argument("--folder", default="learning_vs_torch_results")
    p = commands.add_parser("compare")
    p.add_argument("juzhen_file")
    p.add_argument("torch_file", nargs="?", help="the other library's file: PyTorch's or MLX's")
    p.add_argument("--numpy", dest="numpy_file")
    args = parser.parse_args()
    if args.command == "run":
        run(args.lib, args.device, args.out, args.mlx_compile)
    elif args.command == "all":
        sys.exit(1 if run_all(args.devices, args.folder) else 0)
    else:
        sys.exit(1 if compare(args.juzhen_file, args.torch_file, args.numpy_file) else 0)
