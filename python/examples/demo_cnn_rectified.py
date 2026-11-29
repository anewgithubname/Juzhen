"""Rectified flow on CIFAR-10 with a convolutional UNet.

The Python version of examples/demo_cnn_rectified.cu (the notebook
cifar_rectified_flow.ipynb tells the same story with pictures). The network
learns the velocity that carries noise x0 to an image x1 along the straight
line x_t = (1 - t) x0 + t x1; new images are drawn by integrating that
velocity from t = 0 to t = 1. Training uses a cosine learning-rate schedule
with warm-up, mirrored images and an exponential moving average of the
weights, which the images are drawn with.

CIFAR-10 (the binary version, 170 MB) is downloaded on first use to
datasets/CIFAR10. The run writes to --out (default res/generated_cifar10):
unet.npz and unet_ema.npz (the weights; sample_cnn_rectified.py reads them),
samples.bin (for examples/compute_fid.py) and final_samples.ppm.

The default is a look at the machinery, not at images: 30 steps of a narrow
network. An epoch is 390 steps of 128 images: 8 s on an RTX 4090, minutes on
a laptop GPU and far longer on a CPU. The C++ demo runs

    python demo_cnn_rectified.py --device gpu --epochs 10 --width 64 --batch 128 --euler_steps 100

A package with a GPU backend has convolutions on the GPU only, a package
without one has them on the CPU.

    python demo_cnn_rectified.py [--device cpu|gpu] [--steps 30 | --epochs N] [--width 16] [--batch 32]
"""

import argparse
import math
import os
import time

import numpy as np

import juzhen as jz
from juzhen import nn

import _data
from _cifar_unet import PIXELS, UNet, WeightAverage, save_grid, save_raw_samples

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--steps", type=int, default=30, help="training steps (ignored with --epochs)")
parser.add_argument("--epochs", type=int, help="train for whole passes over the 50000 images instead")
parser.add_argument("--width", type=int, default=16, help="channels of the first level (the C++ demo: 64)")
parser.add_argument("--batch", type=int, default=32, help="images per step (the C++ demo: 128)")
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--euler_steps", type=int, default=10, help="steps of the ODE solver (the C++ demo: 100)")
parser.add_argument("--sampler", default="euler", choices=["euler", "heun"])
parser.add_argument("--samples", type=int, help="images to draw at the end (default: one batch)")
parser.add_argument("--ema", type=float, default=0.9999)
parser.add_argument("--t_sampling", default="uniform", choices=["uniform", "logitnormal"])
parser.add_argument("--no-flip", action="store_true", help="do not mirror images")
parser.add_argument("--out", help="folder for the weights and the samples")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
device, batch = args.device, args.batch
jz.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
out = args.out or _data.results("generated_cifar10")
os.makedirs(out, exist_ok=True)

folder = _data.cifar10()
images = np.concatenate([np.fromfile(os.path.join(folder, f"data_batch_{k}.bin"), dtype=np.uint8)
                         .reshape(10000, 3073)[:, 1:] for k in range(1, 6)])      # drop the label byte
images = images.astype(np.float32) / 127.5 - 1
steps_per_epoch = len(images) // batch
total_steps = args.epochs * steps_per_epoch if args.epochs else args.steps

net = UNet(args.width, batch, device)
optimizers = net.optimizers(args.lr)
ema = WeightAverage(net.parameters(), args.ema)
n_params = sum(int(np.prod(p.shape)) for p in net.parameters())

print(f"=== Rectified Flow CIFAR-10 [{jz.backend()} backend, {device}] ===")
print(f"  {len(images)} images from {folder}")
print(f"  width={args.width} ({n_params:,} parameters)  bs={batch}  steps={total_steps}  lr={args.lr}  "
      f"ema={args.ema}  flip={not args.no_flip}  t_sampling={args.t_sampling}  "
      f"sampler={args.sampler} x{args.euler_steps}")


def learning_rate(step):
    warmup, low = total_steps // 20, args.lr * 0.01
    if step < warmup:
        return low + (args.lr - low) * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return low + 0.5 * (args.lr - low) * (1 + math.cos(math.pi * progress))


log_every = max(1, min(50, total_steps // 6))
smoothed = first = None
start = time.perf_counter()
for step in range(total_steps):
    if step % steps_per_epoch == 0:
        order = rng.permutation(len(images))
    k = step % steps_per_epoch
    x = images[order[k * batch:(k + 1) * batch]].reshape(batch, 3, 32, 32)
    if not args.no_flip:
        mirror = rng.random(batch) < 0.5
        x[mirror] = x[mirror, :, :, ::-1]
    t = rng.random(batch)
    if args.t_sampling == "logitnormal":
        t = 1 / (1 + np.exp(-rng.standard_normal(batch)))

    x1 = jz.array(x, device=device)                        # batch x 3072
    t = jz.array(t, device=device)                         # batch x 1
    x0 = jz.randn(batch, PIXELS, device=device)
    xt = x0 * (1 - t) + x1 * t                             # t broadcasts over the pixels

    for opt in optimizers:
        opt.lr = learning_rate(step)
        opt.zero_grad()
    loss = nn.mse(net(xt, t), x1 - x0)
    net.backward(loss.grad)
    for opt in optimizers:
        opt.step()
    ema.update(step)

    if step % log_every == 0 or step == total_steps - 1:
        value = loss.item()
        first = value if first is None else first
        smoothed = value if smoothed is None else 0.9 * smoothed + 0.1 * value
        elapsed = time.perf_counter() - start
        print(f"  step {step + 1}/{total_steps}  loss {value:.1f}  lr {learning_rate(step):.2e}  "
              f"{1000 * elapsed / (step + 1):.0f} ms per step")
    if (step + 1) % steps_per_epoch == 0:
        print(f"Epoch {(step + 1) // steps_per_epoch} done after {time.perf_counter() - start:.0f} s")
train_seconds = time.perf_counter() - start

net.save(os.path.join(out, "unet.npz"), step=total_steps)
ema.swap()                                                 # draw with the averaged weights
net.save(os.path.join(out, "unet_ema.npz"), step=total_steps)

n_samples = args.samples or batch
start = time.perf_counter()
drawn = np.concatenate([net.sample(args.euler_steps, args.sampler == "heun").numpy()
                        for _ in range(math.ceil(n_samples / batch))])[:n_samples]
sample_seconds = time.perf_counter() - start
ema.swap()
save_raw_samples(os.path.join(out, "samples.bin"), drawn)
save_grid(os.path.join(out, "final_samples.ppm"), drawn[:64])
print(f"  {n_samples} images drawn with {args.euler_steps} {args.sampler} steps in {sample_seconds:.1f} s; "
      f"pixel mean {drawn.mean():.3f}, std {drawn.std():.3f} (CIFAR-10: {images.mean():.3f}, {images.std():.3f})")
print(f"  weights and samples saved to {out}")
print(f"[done] loss {first:.1f} -> {value:.1f} after {total_steps} steps "
      f"({1000 * train_seconds / total_steps:.0f} ms per step), {jz.backend()} backend, {device}: "
      f"{train_seconds:.1f} s of training, {sample_seconds:.1f} s to draw {n_samples} images")
