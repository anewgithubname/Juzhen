# Examples

The C++ examples of Juzhen. Build them as [docs/building.md](../docs/building.md) says; each becomes a program of
its own in the build folder. Their Python versions are in [python/examples](../python/examples).

| # | Example | Description |
|---|---------|-------------|
| 1 | [helloworld.cu](helloworld.cu) | Basic matrix operations |
| 2 | [helloworld_nn.cu](helloworld_nn.cu) | Regression with Neural Net API |
| 3 | [demo.cu](demo.cu) | Mixed matrix operation demo |
| 4 | [demo_gemm.cu](demo_gemm.cu) | GEMM benchmark/demo |
| 5 | [demo_classification.cu](demo_classification.cu) | Binary logistic regression |
| 6 | [knn.cu](knn.cu) | KNN classification on MNIST |
| 7 | [demo_mnist.cu](demo_mnist.cu) | 10-class logistic regression on MNIST |
| 8 | [pagerank.cu](pagerank.cu) | PageRank demo |
| 9 | [demo_rectified.cu](demo_rectified.cu) | Rectified flow (two Gaussians) |
| 10 | [demo_cnn_mnist.cu](demo_cnn_mnist.cu) | CNN on MNIST (all backends) |
| 11 | [demo_cnn_rectified.cu](demo_cnn_rectified.cu) | Rectified flow on CIFAR-10 (conv UNet) |
| 12 | [demo_transformer.cu](demo_transformer.cu) | Character-level transformer LM on enwik8 |
| 13 | [demo_arithmetic.cu](demo_arithmetic.cu) | Transformer that learns integer addition, char by char |
| 14 | [demo_discretediffusion.cu](demo_discretediffusion.cu) | Masked discrete-diffusion char LM on enwik8 (D3PM/MDLM) |
| 15 | [compute_fid.py](compute_fid.py) | FID (2048-d Inception features, 50k real images) of CIFAR-10 samples |
| 16 | [sample_cnn_rectified.cu](sample_cnn_rectified.cu) | Draw CIFAR-10 samples from a `demo_cnn_rectified` checkpoint for FID |

`demo_transformer` and `demo_discretediffusion` train on `datasets/enwik8` / `datasets/text8`
if present (download instructions in the file headers), falling back to `datasets/corpus.txt`.
The PyTorch mirror scripts used by the parity tests live in `tests/`
(e.g. `tests/demo_transformer.py`, imported by `tests/testTransformerTorch.py`).

A larger project built on the library: a [TimesFM-style time-series foundation model](tsfm/README.md)
(CUDA), pretrained on public series and evaluated zero-shot on the Chronos benchmarks.

## Running an example

Neural-network training examples separate gradient calculation from parameter
updates: `zero_grad()` -> `eval()` -> `backward()` -> `step()`. Start with
[`demo_training`](demo_training.cu) and the [training API guide](../docs/training-api.md).
The migrated demos set weight decay to zero to retain their original Adam behavior.

```bash
# small regression using the explicit training API
./build_cpu/demo_training

# basic
./build/helloworld

# MNIST CNN (unified binary – adapts to whichever backend was built)
./build_cpu/demo_cnn_mnist
./build_cuda/demo_cnn_mnist

# rectified flow on CIFAR-10
./build_cuda/demo_cnn_rectified
```

## Environment variables

Environment variables for `demo_cnn_rectified`:

| Variable | Default | Description |
|---|---|---|
| `RF_EPOCHS` | 10 | Number of training epochs |
| `RF_BATCH_SIZE` | 128 | Mini-batch size |
| `RF_LR` | 2e-4 | Adam learning rate |
| `RF_EULER_STEPS` | 100 | ODE sampling steps |
| `RF_SAMPLER` | euler | ODE solver for samples: `euler` or `heun` |
| `RF_FID_SAMPLES` | 1000 | Images dumped per epoch for FID |
| `RF_SEED` | 42 | Random seed |
| `RF_CHECKPOINT` | `res/generated_cifar10/unet.ckpt` | Network saved after every epoch |
| `RF_EMA` | 0.9999 | Decay of the weight EMA (0 = off); saved as `*_ema.ckpt` |
| `RF_FLIP` | 1 | Random horizontal flips (0 = off) |
| `RF_T_SAMPLING` | uniform | Training times: `uniform` or `logitnormal` |
| `RF_CH` | 64 | UNet width: channels `ch`, `2ch`, `4ch` |

Examples:
```bash
RF_EPOCHS=200 RF_BATCH_SIZE=128 ./build_cuda/demo_cnn_rectified
RF_EPOCHS=10 RF_BATCH_SIZE=128 ./build/demo_cnn_rectified
```

FID-10k of a trained checkpoint (100 Euler steps; training time on an RTX 4090). These were
measured with the earlier default weight initialisation, N(0, 0.001^2); the default has since
changed (see docs/training-api.md), so a new run will not reproduce them exactly:

| Width | 200 epochs | 1000 epochs |
|---|---|---|
| `RF_CH=64` | 41 (30 min) | 29 (2.5 h) |
| `RF_CH=128` | 28 (1.4 h) | 22 (7 h) |

```bash
CKPT=res/generated_cifar10/unet.ckpt OUT=samples.bin ./build_cuda/sample_cnn_rectified
python examples/compute_fid.py samples.bin
```

Environment variables for `demo_cnn_mnist`:

| Variable | Default | Description |
|---|---|---|
| `CNN_MNIST_EPOCHS` | 10 | Number of training epochs |
| `CNN_MNIST_SEED` | 43 | Random seed |
| `CNN_MNIST_LOSS_PATH` | backend-specific CSV in `res/` | Output loss CSV path |

Example:
```bash
CNN_MNIST_EPOCHS=10 CNN_MNIST_SEED=43 ./build_cuda/demo_cnn_mnist
```
