"""Draw CIFAR-10 samples from weights saved by demo_cnn_rectified.py, for FID.

The Python version of examples/sample_cnn_rectified.cu. It writes the
samples in the format examples/compute_fid.py reads:

    python demo_cnn_rectified.py --device gpu --epochs 10 --width 64 --batch 128
    python sample_cnn_rectified.py --n 10000 --steps 100 --out samples.bin
    python ../../examples/compute_fid.py samples.bin

It reads the .npz files of demo_cnn_rectified.py, not the unet.ckpt of the
C++ demo: jz.load_checkpoint restores one nn.Sequential, and this UNet is
thirteen of them.

    python sample_cnn_rectified.py [--ckpt FILE] [--out FILE] [--n 64] [--bs 32] [--steps 10]
                                   [--sampler euler|heun] [--device cpu|gpu]
"""

import argparse
import os
import time

import numpy as np

import juzhen as jz

import _data
from _cifar_unet import UNet, save_raw_samples

folder = _data.results("generated_cifar10")
parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu" if jz.has_gpu() else "cpu")
parser.add_argument("--ckpt", default=os.path.join(folder, "unet_ema.npz"), help="weights from demo_cnn_rectified.py")
parser.add_argument("--out", default=os.path.join(folder, "samples_fid.bin"), help="the samples file to write")
parser.add_argument("--n", type=int, default=64, help="number of samples (for FID: 10000)")
parser.add_argument("--bs", type=int, default=32, help="batch size")
parser.add_argument("--steps", type=int, default=10, help="steps of the ODE solver (the C++ default: 100)")
parser.add_argument("--sampler", default="euler", choices=["euler", "heun"])
parser.add_argument("--seed", type=int, default=7)
args = parser.parse_args()
jz.manual_seed(args.seed)

if not os.path.exists(args.ckpt):
    raise SystemExit(f"no weights at {args.ckpt}: run demo_cnn_rectified.py first, or pass --ckpt")
width = int(np.load(args.ckpt)["width"])
net = UNet(width, args.bs, args.device)
trained_steps = int(net.load(args.ckpt)["step"])

start = time.perf_counter()
batches = []
for filled in range(0, args.n, args.bs):
    batches.append(net.sample(args.steps, args.sampler == "heun").numpy())
samples = np.concatenate(batches)[:args.n]
seconds = time.perf_counter() - start
save_raw_samples(args.out, samples)
print(f"[done] weights after {trained_steps} training steps (width {width}): {args.n} samples, "
      f"{args.steps} {args.sampler} steps in {seconds:.1f} s -> {args.out}; pixel mean {samples.mean():.3f}, "
      f"std {samples.std():.3f}; {jz.backend()} backend, {args.device}")
