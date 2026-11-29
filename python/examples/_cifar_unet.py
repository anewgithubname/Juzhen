"""The UNet of the CIFAR-10 rectified flow, shared by demo_cnn_rectified.py and sample_cnn_rectified.py.

The network of examples/demo_cnn_rectified.cu (class RectifiedUNet): three
levels (32x32, 16x16, 8x8), residual blocks and two skip connections. A
nn.Sequential is a chain, so the UNet is thirteen short chains ("pieces")
joined here by hand: the forward pass concatenates the skip connections
with jz.hstack and the backward pass splits the gradient again. An image is
a row of 3072 numbers, channel after channel.
"""

import math

import numpy as np

import juzhen as jz
from juzhen import nn, optim

PIXELS = 3 * 32 * 32
FREQUENCIES = [2 * math.pi * k for k in (1, 2, 4, 8)]
TIME_CHANNELS = 2 * len(FREQUENCIES)


class ResBlock:
    """x + b(relu(a(x))), where b starts at zero, so a new block passes x through unchanged."""

    def __init__(self, unet, channels, size):
        self.body = unet.piece(unet.conv(channels, channels, size), unet.conv(channels, channels, size, relu=False))
        for p in self.body.parameters():
            if p.name == "layer1.weight":
                p.assign(jz.zeros(*p.shape, device=unet.device))

    def __call__(self, x):
        return x + self.body(x)

    def predict(self, x):
        return x + self.body.predict(x)

    def backward(self, g):
        return self.body.backward(g) + g


class UNet:
    """velocity(x_t, t) for a batch of exactly `batch` images."""

    def __init__(self, width, batch, device):
        self.width, self.batch, self.device = width, batch, device
        c1, c2, c3 = width, 2 * width, 4 * width
        self.skip1, self.skip2 = c1 * 32 * 32, c2 * 16 * 16    # features of the two skip connections
        self.ones_plane = jz.ones(1, 32 * 32, device=device)
        conv, up, piece = self.conv, self.up, self.piece
        self.enc1 = piece(conv(3 + TIME_CHANNELS, c1, 32))
        self.res_e1 = ResBlock(self, c1, 32)
        self.enc2 = piece(conv(c1, c2, 32, stride=2))
        self.res_e2 = ResBlock(self, c2, 16)
        self.enc3_mid = piece(conv(c2, c3, 16, stride=2), conv(c3, c3, 8))
        self.res_mid = ResBlock(self, c3, 8)
        self.up2 = piece(up(c3, c2, 8))
        self.dec2 = piece(conv(2 * c2, c2, 16))
        self.res_d2 = ResBlock(self, c2, 16)
        self.up1 = piece(up(c2, c1, 16))
        self.dec1 = piece(conv(2 * c1, c1, 32))
        self.res_d1 = ResBlock(self, c1, 32)
        self.head = piece(conv(c1, 3, 32, relu=False))
        self.pieces = [self.enc1, self.res_e1.body, self.enc2, self.res_e2.body, self.enc3_mid,
                       self.res_mid.body, self.up2, self.dec2, self.res_d2.body, self.up1,
                       self.dec1, self.res_d1.body, self.head]

    def conv(self, c_in, c_out, size, stride=1, relu=True):
        return nn.Conv2d(c_in, c_out, 3, image_size=size, batch_size=self.batch, padding=1, stride=stride, relu=relu)

    def up(self, c_in, c_out, size):                       # doubles the height and width
        return nn.ConvTranspose2d(c_in, c_out, 4, image_size=size, batch_size=self.batch, padding=1, stride=2)

    def piece(self, *layers):
        return nn.Sequential(*layers, device=self.device)

    def time_channels(self, t):
        """Eight constant planes per image, sin and cos of four frequencies of its time: batch x (8 * 1024)."""
        planes = []
        for f in FREQUENCIES:
            planes += [jz.sin(t * f) @ self.ones_plane, jz.cos(t * f) @ self.ones_plane]
        return jz.hstack(planes)

    def __call__(self, x, t, train=True):
        run = (lambda f, v: f(v)) if train else (lambda f, v: f.predict(v))
        inputs = jz.hstack([x, self.time_channels(t)])
        e1 = run(self.res_e1, run(self.enc1, inputs))
        e2 = run(self.res_e2, run(self.enc2, e1))
        m = run(self.res_mid, run(self.enc3_mid, e2))
        d2 = run(self.res_d2, run(self.dec2, jz.hstack([run(self.up2, m), e2])))
        d1 = run(self.res_d1, run(self.dec1, jz.hstack([run(self.up1, d2), e1])))
        return run(self.head, d1)

    def backward(self, g):
        """g: the gradient of the loss with respect to the output of the last training call."""
        g_cat1 = self.dec1.backward(self.res_d1.backward(self.head.backward(g)))
        g_cat2 = self.dec2.backward(self.res_d2.backward(self.up1.backward(g_cat1[:, :self.skip1])))
        g_e2 = self.enc3_mid.backward(self.res_mid.backward(self.up2.backward(g_cat2[:, :self.skip2])))
        g_e2 += g_cat2[:, self.skip2:]                     # the skip connection's share
        g_e1 = self.enc2.backward(self.res_e2.backward(g_e2))
        g_e1 += g_cat1[:, self.skip1:]
        self.enc1.backward(self.res_e1.backward(g_e1))

    def parameters(self):
        return [p for s in self.pieces for p in s.parameters()]

    def optimizers(self, lr):
        """One AdamW per piece; set .lr, zero_grad() and step() on each of them."""
        return [optim.AdamW(s.parameters(), lr=lr, weight_decay=0) for s in self.pieces]

    def save(self, path, **extra):
        """All weights in one .npz file (not the format of the C++ demo's unet.ckpt)."""
        arrays = {f"p{i}": p.value.numpy() for i, p in enumerate(self.parameters())}
        np.savez(path, width=self.width, **extra, **arrays)

    def load(self, path):
        saved = np.load(path)
        if int(saved["width"]) != self.width:
            raise SystemExit(f"{path} was trained with --width {int(saved['width'])}, not {self.width}")
        for i, p in enumerate(self.parameters()):
            p.assign(jz.array(saved[f"p{i}"], device=self.device))
        return saved

    def sample(self, steps, heun=False):
        """Integrate dz/dt = velocity(z, t) from noise at t = 0 to images at t = 1: batch x 3072."""
        z = jz.randn(self.batch, PIXELS, device=self.device)
        dt = 1 / steps
        at = lambda tv: jz.ones(self.batch, 1, device=self.device) * tv
        for s in range(steps):
            v = self(z, at(s * dt), train=False)
            if heun:                                       # average the velocity at both ends of the step
                v_end = self(z + v * dt, at((s + 1) * dt), train=False)
                z = z + (v + v_end) * (dt / 2)
            else:
                z = z + v * dt
        return z


class WeightAverage:
    """An exponential moving average of the weights; images are drawn with it."""

    def __init__(self, params, decay):
        self.params, self.decay = params, decay
        self.average = [p.value for p in params]           # .value is a copy

    def update(self, step):
        d = min(self.decay, (1 + step) / (10 + step))      # a short warm-up
        for p, a in zip(self.params, self.average):
            a *= d
            a += p.value * (1 - d)

    def swap(self):
        """Exchange the network's weights and the averaged ones."""
        for i, p in enumerate(self.params):
            current = p.value
            p.assign(self.average[i])
            self.average[i] = current


def save_raw_samples(path, images):
    """The format examples/compute_fid.py reads: int32 N, 3, 32, 32, then N * 3072 float32 in [-1, 1]."""
    images = np.ascontiguousarray(images, dtype=np.float32)
    with open(path, "wb") as f:
        np.array([len(images), 3, 32, 32], dtype=np.int32).tofile(f)
        images.tofile(f)


def save_grid(path, images, columns=8):
    """A grid of images as a binary PPM file, which most image viewers open."""
    images = np.asarray(images)
    rows = len(images) // columns
    pictures = ((images[:rows * columns].reshape(rows, columns, 3, 32, 32) + 1) * 127.5).clip(0, 255)
    grid = pictures.transpose(0, 3, 1, 4, 2).reshape(rows * 32, columns * 32, 3).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(f"P6\n{columns * 32} {rows * 32}\n255\n".encode())
        f.write(grid.tobytes())
