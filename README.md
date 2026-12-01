# Juzhen (矩阵)

![GitHub](https://img.shields.io/github/license/anewgithubname/Juzhen?style=for-the-badge)
![GitHub last commit](https://img.shields.io/github/last-commit/anewgithubname/Juzhen?style=for-the-badge)

**TL;DR** Juzhen is a C++ library for machine learning tasks. It runs on CPUs and on NVIDIA, AMD and Apple GPUs. It also comes as a Python package: `pip install pyjuzhen`.

## What is Juzhen

Juzhen provides a higher-level interface for lower-level numerical calculation software like [CBLAS](http://www.netlib.org/blas/) and [CUDA](https://en.wikipedia.org/wiki/CUDA). It provides a Neural Net API similar to the ones used in PyTorch or TensorFlow, including convolutional and transformer layers backed by cuDNN and Metal on Apple Silicon.

- Matrix algebra on both the CPU (BLAS) and the GPU (CUDA, ROCm/HIP or Metal), with the same code.
- Predefined neural-network layers: dense, convolution, transposed convolution and Transformers, with losses, Adam and [checkpoints](docs/checkpoint-resume.md).
- Backprop for training, and forward-mode Jacobian-vector products (JVP), on every backend.

## Quick install

Juzhen comes with two interfaces, C++ and Python (the simpler one). To install the Python package:

| Device | Systems | Install |
|---|---|---|
| CPU | Windows x64, Linux x64, macOS on Apple silicon | `pip install pyjuzhen` |
| Metal | macOS on Apple silicon | `pip install pyjuzhen` |
| CUDA | Linux x64, Windows x64 | `pip install pyjuzhen-cu12` |
| ROCm (AMD GPU) | Windows x64 | two commands, see below |

```
pip install https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl
pip install pyjuzhen-rocm7
```

Install only one of the three packages: they provide the same `juzhen` module.

[python/README.md](python/README.md) has the details, such as the Python versions and building the package
from source. For building the C++ library, see [How to build](#how-to-build-c-library).

## Demo code

### C++

Matrix algebra on CPU:
```c++
#include <iostream>
#include "cpp/juzhen.hpp"
using namespace std;

int compute(){
    Matrix<float> A = {"A", {{1,2,3},{4,5,6}}};
    Matrix<float> B = {"B", {{.1,.2},{.3,.4},{.5,.6}}};
    cout << log(exp(A*B)+1.0f)/5.0f << endl;
    return 0;
}
```

The same code on GPU — just swap `float` for `CUDAfloat`:
```c++
int compute(){
    Matrix<CUDAfloat> A(Matrix<float>("A",{{1,2,3},{4,5,6}}));
    Matrix<CUDAfloat> B(Matrix<float>("B",{{.1,.2},{.3,.4},{.5,.6}}));
    cout << (log(exp(A*B)+1.0f)/5.0f) << endl;
    return 0;
}
```

Both print:
```
logM 2 by 2
0.461017 0.571807
0.981484 1.28033
```

For AMD GPUs, use `Matrix<ROCMfloat>` instead of `Matrix<CUDAfloat>`, and for Apple GPUs,
use `Matrix<MPSfloat>`. Use `.to_host()` to download a matrix to CPU memory.

### Python

```python
import numpy as np
import juzhen as jz
from juzhen import nn

device = "gpu" if jz.has_gpu() else "cpu"

# the matrices of the C++ example above; @ is the matrix product
A = jz.array([[1, 2, 3], [4, 5, 6]], device=device)
B = jz.array([[.1, .2], [.3, .4], [.5, .6]], device=device)
print(jz.log(jz.exp(A @ B) + 1) / 5)                     # 0.461 0.572 / 0.981 1.280

# a small network learns y = sin(x) from numpy arrays
x = np.linspace(-3, 3, 2000, dtype=np.float32).reshape(-1, 1)
net = nn.Sequential(nn.Dense(64, activation="tanh"), nn.Dense(64, activation="tanh"), nn.Linear(1), device=device)
net.fit(x, np.sin(x), epochs=300, batch_size=100, lr=3e-3, loss="mse", verbose=False)
print(net.predict(jz.array([[0.5]], device=device)))     # about 0.48: sin(0.5) is 0.479
```

Matrices by default live on the CPU or, with `device="gpu"`, on the GPU. For the rules of the
interface and everything else, see [python/README.md](python/README.md).

| | |
|---|---|
| [tutorial.ipynb](python/examples/tutorial.ipynb) | a guided tour, from matrices to training networks |
| [write_story.ipynb](python/examples/write_story.ipynb) | a trained transformer writes children's stories: the weights are downloaded, nothing is trained |
| [python/examples](python/examples) | Python versions of the [C++ examples](examples/README.md) |

## How to build C++ Library

Juzhen requires a C++20-capable compiler and CMake. The CPU-only build:

```bash
git submodule update --init --recursive
cmake -S . -B build_cpu -DAPPLE_SILICON=OFF -DNVIDIA_CUDA=OFF -DROCM_HIP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_cpu -j
./build_cpu/helloworld
```

For the GPU backends (CUDA, Metal, ROCm), what to install first, the CMake options and the tests, see
[docs/building.md](docs/building.md).

## Memory in C++

### `std::move` semantics

Consider the following examples:
1. Copy. 
    ```c++
    Matrix<float> A = {"A",{{1,2},{3,4},{5,6}}}; //A is created. Memory allocated. 
    auto B = A; //B is a copy of A. Extra space allocated for B.
    B.zeros(); //B is zero, but A remains the same.
    ```
2.  Ownership Transfer
    ```c++
    Matrix<float> A = {"A",{{1,2},{3,4},{5,6}}};
    auto B = std::move(A); // Transfer the memory owned by A to B. 
    ```
3. Return Value 
    ```c++
    Matrix<float> A = {"A",{{1,2},{3,4},{5,6}}};
    auto B = exp(A); // New memory allocated for B.  
    B.zeros(); // B is zero, but A is not affected. 
    ```
4.  Sacrificial Intermediate Results
    ```c++
    Matrix<float> A = {"A",{{1,2},{3,4},{5,6}}};
    auto B = exp(std::move(A)); // Using the memory space owned by A to create B. A does not own any memory any more. 
    ```
Allocating memory is expensive, so make good use of ```std::move``` semantics and steal memory from sacrificial intermediate results. 

### Garbage collection

The allocated memory will not be immediately released, so later computations can reclaim those spaces without calling memory allocation functions. To release the memory before the scope exits, please remember to add a line at the begining of the scope: 
```
MemoryDeleter<T> md1; 
```
where ```T``` is the type of your matrix.

## Documentation

| | |
|---|---|
| [python/README.md](python/README.md) | the Python package: installing, the rules of the interface, examples |
| [docs/building.md](docs/building.md) | building the C++ library on every backend, CMake options, running the tests |
| [examples/README.md](examples/README.md) | the list of C++ examples and their settings |
| [docs/training-api.md](docs/training-api.md) | training a network in C++: `zero_grad()`, `eval()`, `backward()`, `step()` |
| [docs/checkpoint-resume.md](docs/checkpoint-resume.md) | saving a training run and continuing it |
| [docs/profiling.md](docs/profiling.md) | timing a piece of code with the built-in profiler |
| [docs/tf32.md](docs/tf32.md) | faster matrix products on NVIDIA tensor cores |
| [docs/amd-transformer-optimization.md](docs/amd-transformer-optimization.md) | how the Transformer was made faster on AMD GPUs, with measurements |
| [docs/cpu-assignment.md](docs/cpu-assignment.md) | the linear assignment solver on the CPU |
| [docs/amd-cpu-benchmark.md](docs/amd-cpu-benchmark.md) | CPU and AMD benchmarks and how they were run |

## Known issues

1. GPU computation only supports single precision calculation. 
2. Currently, Hadamard multiplication does not support in place transpose on GPU. 
3. On Apple Silicon, `MPSMatrixMultiplication` silently writes NaNs into results that span a 2 GiB-aligned GPU address or end less than about 8 MiB below one (seen on an M2 with macOS 27.0.1). The Metal backend temporarily works around this by computing such results into scratch buffers, which costs extra time only for the affected results. To check whether a newer macOS has fixed the bug, configure with `-DJUZHEN_MPS_GEMM_WORKAROUND=OFF` and run `ctest -R mps_gemm_address_boundary`. If the test passes, the workaround can be removed.
