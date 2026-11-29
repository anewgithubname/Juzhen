"""A small time-series foundation model: a decoder-only forecaster in the style of TimesFM.

The Python version of examples/tsfm/demo_tsfm.cu (see examples/tsfm/README.md).
A context is cut into patches; each patch becomes one token (its normalized
values, a mask of missing points and a sinusoidal position code, through a
small MLP). Causal transformer blocks follow, then a LayerNorm and an MLP
head that predicts the next `horizon` points as nine quantiles, 0.1 to 0.9,
trained with the pinball loss. Because attention is causal, token j
forecasts from the first j + 1 patches only, so one window trains every
context length. A window is normalized by the mean and standard deviation
of its first patch that has data.

The C++ demo computes the pinball loss and its gradient in a CUDA kernel of
its own. Here they are written with matrix operations (pinball below), so
the script runs on every backend.

Data. By default every training window comes from the synthetic generator
of the C++ demo (trends, seasonalities, smooth random functions, random
walks, AR noise, level shifts, spikes, intermittent and count series).
--data DIR is the folder written by examples/tsfm/tsfm_prepare_data.py (a
2.4 GB download); then DIR/train is used too and --synth is the share of
synthetic windows, 0.3 in the C++ demo. The model is scored on fresh
synthetic series: the mean absolute error of the median forecast divided by
that of repeating the last value (below 1 is better than that).

The default is a small model and 1500 steps (about a minute on a CPU), which
shows the loss falling. --full is the default model of the C++ demo
(context 512, 8 blocks of width 256, batch 256, 100000 steps), for a GPU.
There the synthetic generator, which runs in Python on one core, is what
takes the time: about 0.2 s per step on an RTX 4090, where the C++ demo,
which draws its batches on other threads, takes 0.01 s. Not ported: the
forecasts of the Chronos backtests for examples/tsfm/tsfm_evaluate.py.

    python demo_tsfm.py [--device cpu|gpu] [--steps 1500] [--full] [--data DIR]
"""

import argparse
import glob
import math
import os
import time

import numpy as np

import juzhen as jz
from juzhen import nn, optim

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, help="training steps (default 1500, with --full 100000)")
parser.add_argument("--full", action="store_true", help="the default model of the C++ demo")
parser.add_argument("--data", help="folder from tsfm_prepare_data.py (uses DIR/train)")
parser.add_argument("--synth", type=float, default=0.3, help="share of synthetic windows when --data is given")
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--checkpoint", help="save the trained network to this file")
args = parser.parse_args()
device = args.device
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

if args.full:
    context, patch, horizon, d_model, layers, heads, batch = 512, 32, 128, 256, 8, 4, 256
    steps = args.steps or 100000
else:
    context, patch, horizon, d_model, layers, heads, batch = 256, 32, 64, 64, 2, 4, 32
    steps = args.steps or 1500
TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Q, POS, CLAMP, SIGMA_FLOOR = len(TAUS), 16, 100.0, 0.25
tokens, window = context // patch, context + horizon
in_dim, out_dim = 2 * patch + POS, horizon * Q


# ── synthetic series ─────────────────────────────────────────────────────────
def standardize(v):
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def log_uniform(r, a, b):
    return math.exp(r.uniform(math.log(a), math.log(b)))


CANONICAL = [4, 5, 6, 7, 12, 24, 48, 52, 60, 96, 144, 168, 288, 336, 365]


def synth_series(n, r):
    """A random series of n points: trend + seasons + smooth + random walk + AR noise, then transforms."""
    t = np.arange(n, dtype=np.float64)
    y = np.zeros(n)
    if r.random() < 0.6:                                   # trend
        kind = r.random()
        if kind < 0.4:
            c = t.copy()
        elif kind < 0.7:                                   # piecewise linear
            slopes = np.full(n, r.standard_normal())
            for cp in np.sort(r.integers(0, n, r.integers(1, 5))):
                slopes[cp:] = r.standard_normal()
            c = np.cumsum(slopes)
        elif kind < 0.85:                                  # exponential
            c = np.exp(r.uniform(-4, 4) / n * t)
        else:                                              # logistic
            c = 1 / (1 + np.exp(-(t - r.uniform(0, n)) / log_uniform(r, 1, n / 4)))
        y += r.uniform(0, 2) * standardize(c)
    for _ in range(0 if r.random() < 0.2 else r.integers(1, 4)):       # seasons
        P = CANONICAL[r.integers(0, 15)] if r.random() < 0.6 else log_uniform(r, 2, n / 3)
        if P > n / 2:
            P = log_uniform(r, 2, n / 2)
        if r.random() < 0.15:                              # pulses
            c = (np.fmod(t + r.uniform(0, P), P) < r.uniform(0.05, 0.5) * P).astype(np.float64)
        else:
            K = r.integers(1, max(1, min(6, int(P / 2))) + 1)
            decay = r.uniform(0, 2)
            k = np.arange(1, K + 1)
            a, b = r.standard_normal(K) / k ** decay, r.standard_normal(K) / k ** decay
            angle = 2 * np.pi * np.outer(t, k) / P
            c = np.cos(angle) @ a + np.sin(angle) @ b
        c = standardize(c)
        if r.random() < 0.3:                               # the amplitude drifts
            c = c * np.maximum(0, 1 + r.uniform(-0.8, 2) * t / n)
        y += r.uniform(0.3, 2) * c
    if r.random() < 0.35:                                  # a smooth random function (random Fourier features)
        F = 48
        omega = r.standard_normal(F) / log_uniform(r, 2, n)
        c = np.cos(np.outer(t, omega) + r.uniform(0, 2 * np.pi, F)) @ r.standard_normal(F)
        y += r.uniform(0.3, 1.5) * standardize(c)
    if r.random() < 0.15:                                  # random walk
        y += r.uniform(0.2, 1.5) * standardize(np.cumsum(r.standard_normal(n)))
    p1 = r.uniform(-0.5, 0.99)                             # AR(2) noise
    p2 = r.uniform(-0.4, 0.4) if r.random() < 0.3 else 0.0
    if abs(p1) + abs(p2) > 0.99:
        p2 = 0.0
    noise, c = r.standard_normal(n), np.zeros(n)
    a1 = a2 = 0.0
    for i in range(n):
        a1, a2 = p1 * a1 + p2 * a2 + noise[i], a1
        c[i] = a1
    y = standardize(y + log_uniform(r, 0.01, 1.0) * standardize(c))
    if r.random() < 0.1:                                   # level shifts
        for _ in range(r.integers(1, 4)):
            y[r.integers(0, n):] += r.standard_normal()
    if r.random() < 0.1:                                   # spikes
        for _ in range(r.integers(1, max(1, n // 50) + 1)):
            y[r.integers(0, n)] += r.standard_normal() * r.uniform(2, 8)
    kind = r.random()
    if kind < 0.15:                                        # multiplicative
        y = np.exp(r.uniform(0.1, 1.0) * y)
    elif kind < 0.27:                                      # intermittent: clipped at a random level
        y = np.maximum(0, y - r.uniform(-0.5, 1.5))
    elif kind < 0.37:                                      # counts
        mean, s = log_uniform(r, 0.3, 50), r.uniform(0.2, 1.0)
        y = r.poisson(np.minimum(mean * np.exp(s * y - s * s / 2), 1e6)).astype(np.float64)
    shift = r.standard_normal() * r.uniform(0, 5) if r.random() < 0.5 else 0.0
    return 10 ** r.uniform(-2, 4) * (y + shift)


# ── real series, if --data is given ──────────────────────────────────────────
def load_tsf(path):
    """One file of tsfm_prepare_data.py: "TSF1", four int32, n + 1 int64 offsets, then the float32 values."""
    with open(path, "rb") as f:
        if f.read(4) != b"TSF1":
            raise SystemExit(f"{path} is not a TSF1 file")
        n = int(np.fromfile(f, dtype=np.int32, count=4)[0])
        offsets = np.fromfile(f, dtype=np.int64, count=n + 1)
        start = f.tell()
    return offsets, np.memmap(path, dtype=np.float32, mode="r", offset=start, shape=(int(offsets[-1]),))


train_sets = []
if args.data:
    train_sets = [load_tsf(p) for p in sorted(glob.glob(os.path.join(args.data, "train", "*.bin")))]
    if not train_sets:
        raise SystemExit(f"no .bin files in {os.path.join(args.data, 'train')}")
    set_weights = np.sqrt([float(len(values)) for _, values in train_sets])
    set_weights /= set_weights.sum()
synth_share = args.synth if train_sets else 1.0


def draw_window(r):
    """One training window of context + horizon points, NaN where there is nothing."""
    if r.random() < synth_share:
        x = synth_series(window, r)
    else:                                                  # a dataset by sqrt(size), then a point in it
        offsets, values = train_sets[r.choice(len(train_sets), p=set_weights)]
        g = int(r.integers(0, offsets[-1]))
        i = int(np.searchsorted(offsets, g, side="right")) - 1
        length, cut = int(offsets[i + 1] - offsets[i]), max(1, g - int(offsets[i]))
        x = np.full(window, np.nan)
        lo, hi = max(0, cut - context), min(length, cut + horizon)
        x[lo - (cut - context):hi - (cut - context)] = values[offsets[i] + lo:offsets[i] + hi]
    if r.random() < 0.1:                                   # short contexts: hide whole leading patches
        x[:r.integers(1, tokens) * patch] = np.nan
    finite = np.flatnonzero(np.isfinite(x[:context]))
    if len(finite) and finite[0] % patch == 0:             # contexts that are not a multiple of the patch
        x[finite[0]:finite[0] + r.integers(0, patch)] = np.nan
    return x


# ── windows to tokens and targets ────────────────────────────────────────────
position_code = np.zeros((tokens, POS), dtype=np.float32)
for f in range(POS // 2):
    w = 100.0 ** (-f / (POS // 2))
    position_code[:, 2 * f], position_code[:, 2 * f + 1] = np.sin(np.arange(tokens) * w), np.cos(np.arange(tokens) * w)
target_index = (np.arange(tokens)[:, None] + 1) * patch + np.arange(horizon)      # tokens x horizon


def normalize(x):
    """Mean and scale of each window (rows of x): those of its first patch with data; first token with data."""
    ctx = x[:, :context]
    finite = np.isfinite(ctx)
    has_data = finite.any(1)
    j0 = np.where(has_data, finite.argmax(1) // patch, -1)
    mu, sigma = np.zeros(len(x)), np.ones(len(x))
    for b in np.flatnonzero(has_data):
        values = ctx[b][finite[b]]
        first = ctx[b, j0[b] * patch:(j0[b] + 1) * patch]
        first = first[np.isfinite(first)]
        mu[b] = first.mean()
        sigma[b] = max(first.std(), SIGMA_FLOOR * values.std(), 1e-6 * max(1.0, abs(values.mean())))
    return mu, sigma, j0


def make_tokens(x, mu, sigma):
    """The token features of a batch of windows: (batch * tokens) x in_dim, and the normalized windows."""
    normed = np.clip((x - mu[:, None]) / sigma[:, None], -CLAMP, CLAMP)
    ctx = normed[:, :context].reshape(len(x), tokens, patch)
    missing = ~np.isfinite(ctx)
    features = np.concatenate([np.where(missing, 0, ctx), missing,
                               np.broadcast_to(position_code, (len(x), tokens, POS))], axis=2)
    return features.reshape(-1, in_dim).astype(np.float32), normed


def make_batch(r):
    x = np.stack([draw_window(r) for _ in range(batch)])
    mu, sigma, j0 = normalize(x)
    features, normed = make_tokens(x, mu, sigma)
    inside = target_index < window
    target = normed[:, np.minimum(target_index, window - 1)]                      # batch x tokens x horizon
    counted = np.isfinite(target) & inside & (np.arange(tokens)[None, :, None] >= j0[:, None, None]) \
        & (j0 >= 0)[:, None, None]
    target = np.where(counted, target, 0).reshape(-1, horizon).astype(np.float32)
    return features, target, counted.reshape(-1, horizon).astype(np.float32)


def pinball(P, Y, M, want_value):
    """The pinball loss over the nine quantiles, averaged over the counted targets, and its gradient.

    P is (batch * tokens) x (9 * horizon), quantile after quantile; Y holds
    the targets and M is 1 where a target counts, both (batch * tokens) x
    horizon. For the quantile tau and u = y - p the loss is tau * u for
    u > 0 and (tau - 1) * u otherwise, which is tau * u + relu(-u).
    """
    inv = 1.0 / max(1.0, jz.sum(M).item())
    value, grads = None, []
    for k, tau in enumerate(TAUS):
        U = Y - P[:, k * horizon:(k + 1) * horizon]
        grads.append(M * ((U <= 0) - tau) * inv)           # -tau where u > 0, 1 - tau otherwise
        if want_value:
            part = jz.sum(M * (U * tau + jz.relu(U * -1)))
            value = part if value is None else value + part
    return (value.item() * inv if want_value else None), jz.hstack(grads)


# ── the network ──────────────────────────────────────────────────────────────
net = nn.Sequential(
    nn.Dense(in_dim, d_model, activation="relu"), nn.Linear(d_model),            # patch -> token
    *[nn.Transformer(d_model, d_model, 4 * d_model, tokens, batch, heads=heads, causal=True) for _ in range(layers)],
    nn.LayerNorm(),
    nn.Dense(d_model, activation="relu"), nn.Linear(out_dim),                    # token -> quantiles of the future
    device=device)
last = f"layer{layers + 4}"
z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816], dtype=np.float32)
for p in net.parameters():
    if p.name == last + ".bias":                           # the quantile heads start at the normal quantiles
        p.assign(jz.array(np.repeat(z, horizon).reshape(p.shape), device=device))
    elif p.name == last + ".weight":                       # and near zero
        p.assign(jz.randn(*p.shape, device=device) * math.sqrt(0.1 / d_model))
opt = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
n_params = sum(int(np.prod(p.shape)) for p in net.parameters())

print(f"=== TSFM: context {context} in {tokens} patches of {patch}, output patch {horizon}; "
      f"transformer {layers}x(d_model {d_model}, {heads} heads), batch {batch} ===")
print(f"parameters: {n_params:,}; {'synthetic data only' if not train_sets else f'{len(train_sets)} datasets'}"
      f"{'' if not train_sets else f', synthetic share {synth_share}'}; {steps} steps, device {device}")

# held-out series for the score: context points to read, horizon points to forecast
test_rng = np.random.default_rng(10_000 + args.seed)
test = np.stack([synth_series(window, test_rng) for _ in range(4 * batch)])


def score():
    """MAE of the median forecast over MAE of repeating the last value, and the mean pinball loss (normalized)."""
    model_error, naive_error, loss = 0.0, 0.0, 0.0
    for i in range(0, len(test), batch):
        x = test[i:i + batch].copy()
        future = x[:, context:].copy()
        x[:, context:] = np.nan                            # the model must not see the future
        mu, sigma, _ = normalize(x)
        features, _ = make_tokens(x, mu, sigma)
        P = net.predict(jz.array(features, device=device)).numpy().reshape(batch, tokens, Q, horizon)
        quantiles = np.sort(P[:, -1], axis=1)              # the last token; sorted, so quantiles do not cross
        forecast = quantiles * sigma[:, None, None] + mu[:, None, None]
        scale = np.abs(np.diff(x[:, :context], axis=1)).mean(1)       # each series in units of its own steps
        moves = scale > 0                                  # a constant context has no scale: left out
        model_error += (np.abs(forecast[:, Q // 2] - future).mean(1)[moves] / scale[moves]).sum()
        naive_error += (np.abs(x[:, context - 1:context] - future).mean(1)[moves] / scale[moves]).sum()
        u = np.clip((future - mu[:, None]) / sigma[:, None], -CLAMP, CLAMP)[:, None, :] - quantiles
        loss += np.maximum(np.array(TAUS)[None, :, None] * u, (np.array(TAUS)[None, :, None] - 1) * u).sum(1).mean()
    return model_error / naive_error, loss / (len(test) // batch)


warmup = min(2000, max(1, steps // 20))


def lr_at(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))


first_score, first_test_loss = score()
print(f"before training: MAE / last-value MAE {first_score:.3f}, test pinball {first_test_loss:.3f}")
log_every = max(1, min(200, steps // 6))
first = value = None
start = time.perf_counter()
for step in range(steps):
    features, target, counted = make_batch(rng)
    opt.lr = lr_at(step)
    opt.zero_grad()
    want = step % log_every == 0 or step == steps - 1
    value_now, grad = pinball(net(jz.array(features, device=device)), jz.array(target, device=device),
                              jz.array(counted, device=device), want)
    net.backward(grad)
    opt.clip_grad_norm(1.0)
    opt.step()
    if want:
        value = value_now
        first = value if first is None else first
        elapsed = time.perf_counter() - start
        print(f"step {step + 1:7d}  lr {lr_at(step):.2e}  loss {value:.4f}  "
              f"({1000 * elapsed / (step + 1):.0f} ms per step)")
train_seconds = time.perf_counter() - start

final_score, final_test_loss = score()
print(f"after training:  MAE / last-value MAE {final_score:.3f}, test pinball {final_test_loss:.3f}")
if args.checkpoint:
    jz.save_checkpoint(net, args.checkpoint, step=steps)
    print(f"saved {args.checkpoint}")
print(f"[done] pinball loss {first:.4f} -> {value:.4f} after {steps} steps; on {len(test)} unseen synthetic series "
      f"MAE / last-value MAE {first_score:.3f} -> {final_score:.3f}; {jz.backend()} backend, {device}: "
      f"{train_seconds:.1f} s of training")
