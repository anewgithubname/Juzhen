# Building the C++ library

Juzhen requires a C++20-capable compiler.

## Supported backends

| Backend | Hardware | Systems | Matrix type in C++ |
|---|---|---|---|
| CPU | any CPU, through BLAS | Linux, macOS, Windows | `Matrix<float>` |
| CUDA | NVIDIA GPUs, with CUDA 12.x (and cuDNN for convolutions) | Linux, Windows | `Matrix<CUDAfloat>` |
| Metal | Apple silicon, through Metal Performance Shaders | macOS | `Matrix<MPSfloat>` |
| ROCm/HIP | AMD GPUs | Linux, Windows | `Matrix<ROCMfloat>` |

A build has the CPU and at most one GPU backend. GPU matrices are single precision. On Windows, ROCm was
tested with ROCm 7.1 on a Radeon 8060S, with Visual Studio 2022 Build Tools and AMD Clang.

## Prerequisites

Initialize the repository's submodules before configuring:

```bash
git submodule update --init --recursive
```

CMake also fetches FTXUI on the first configuration. Install CBLAS:
- **Ubuntu/Debian**: `sudo apt install libopenblas-dev libboost-dev`
- **macOS**: BLAS ships with Xcode (Accelerate framework).
- **Windows**: the current CMake configuration uses the bundled `external/OpenBLAS` library and copies its DLL beside the executables.

Alternatively, configure with `-DBLAS_FREE=ON` to build without any external
BLAS: CPU `gemm`/`gemv` then use the handwritten kernels in
`cpp/cpulinalg.hpp`. Slower than OpenBLAS, but dependency-free and validated
against it by the `cpu_linalg` test.

For CUDA builds you also need:
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) (12.x recommended)
- [cuDNN](https://developer.nvidia.com/cudnn) (required for convolutional layers)

For AMD builds, install a HIP-capable C++ compiler, the HIP runtime, hipBLAS
and rocRAND, and configure the ROCm installation prefix and target GPU
architecture. GPU availability depends on the installed driver and runtime.

Use separate build directories per backend.

## Apple Silicon (Metal) build

```bash
cmake -S . -B build -DAPPLE_SILICON=ON -DNVIDIA_CUDA=OFF -DROCM_HIP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## CPU-only build

```bash
cmake -S . -B build_cpu -DAPPLE_SILICON=OFF -DNVIDIA_CUDA=OFF -DROCM_HIP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_cpu -j
```

## NVIDIA CUDA build

```bash
cmake -S . -B build_cuda -DNVIDIA_CUDA=ON -DROCM_HIP=OFF -DAPPLE_SILICON=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_cuda -j
```

This enables CUDA and automatically searches for cuDNN (in standard paths and the active conda environment). Convolutional layers (`ConvLayer`, `ConvTransLayer`) require cuDNN.

## AMD ROCm/HIP build

Example configuration for a Linux ROCm installation in `/opt/rocm` and a
`gfx1151` GPU. Adjust the compiler path, prefix and architecture for your system:

```bash
cmake -S . -B build_rocm -DROCM_HIP=ON -DNVIDIA_CUDA=OFF -DAPPLE_SILICON=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DROCM_OFFLOAD_ARCH=gfx1151
cmake --build build_rocm -j
```

The AMD tests and benchmarks in the linked reports were run on **Windows,
ROCm 7.1, Radeon 8060S (`gfx1151`)**, with AMD Clang and Visual Studio 2022
Build Tools. For that environment, use PowerShell with the x64 Visual Studio
developer environment initialized, and CMake/Ninja on PATH:

```powershell
$rocmRoot = "$env:ProgramFiles/AMD/ROCm/7.1"
$env:PATH = "$rocmRoot/bin;" + $env:PATH
New-Item -ItemType Directory -Force build_rocm | Out-Null
@'
set(CMAKE_CXX_USING_LINKER_DEFAULT "-fuse-ld=lld")
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW CACHE STRING "Consistent MSVC runtime")
'@ | Set-Content -Encoding ascii build_rocm/compiler-rules.cmake
cmake -S . -B build_rocm -G Ninja -DROCM_HIP=ON -DNVIDIA_CUDA=OFF -DAPPLE_SILICON=OFF `
  -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_COMPILER=$rocmRoot/bin/clang++.exe" `
  "-DCMAKE_PREFIX_PATH=$rocmRoot" -DROCM_OFFLOAD_ARCH=gfx1151 "-DCMAKE_CXX_FLAGS=" `
  "-DCMAKE_USER_MAKE_RULES_OVERRIDE=$PWD/build_rocm/compiler-rules.cmake"
cmake --build build_rocm --target testTransformer testTransformerRef testTransformerTorchDump testJVP testAssignment
```

The local rules file selects the linker accepted by this AMD Clang setup and
keeps dependency runtime settings consistent. This is the configuration tested
here, not a claim of validation on every Windows AMD device or SDK version.

## CMake options

| Option | Default | Description |
|---|---|---|
| `NVIDIA_CUDA` | ON | NVIDIA CUDA backend |
| `ROCM_HIP` | OFF | AMD ROCm/HIP backend |
| `APPLE_SILICON` | OFF | Apple Metal backend |
| `JUZHEN_MPS_GEMM_WORKAROUND` | ON | Metal only: work around the MPS GEMM bug near 2 GiB GPU addresses (see [Known issues](../README.md#known-issues)) |
| `BLAS_FREE` | OFF | Use handwritten CPU GEMM/GEMV without an external BLAS |
| `ROCM_OFFLOAD_ARCH` | empty | Target AMD architecture, e.g. `gfx1151` |

Only one GPU backend may be enabled at a time.

## Running examples

Neural-network training examples separate gradient calculation from parameter
updates: `zero_grad()` -> `eval()` -> `backward()` -> `step()`. Start with
[`demo_training`](../examples/demo_training.cu) and the [training API guide](training-api.md).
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

## Running tests

```bash
# after building a backend, run tests in that build directory
ctest --test-dir build --output-on-failure
```

For the AMD Transformer, JVP and CPU assignment checks:

```bash
cmake --build build_rocm --target testTransformer testTransformerRef testTransformerTorchDump testJVP testAssignment
cmake -E make_directory res
ctest --test-dir build_rocm --output-on-failure -R '^(test11|test13|test14|test15|transformer_.*|jvp_correctness|assignment_correctness)$'
```

The PyTorch comparisons need `python3` on PATH with NumPy and PyTorch installed
(CPU PyTorch is sufficient). Test fixtures generate the required dump files.
The dump programs expect the repository's `res` directory to exist; create it
before running them. Missing Python packages cause these comparisons to skip.

AMD checks cover Transformer outputs, input gradients, three steps of parameter
and Adam-state updates, and JVP CPU parity, finite differences and adjoint
consistency. Coverage includes causal/bidirectional attention and short/long
sequences. Assignment tests use exhaustive small-problem references and larger
known optima.

Checkpoint tests exercise CPU or the selected CUDA/ROCm backend, including all
Transformer parameters and Adam states, invalid-file handling and continuation
in a separate process. See [checkpoint usage and limits](checkpoint-resume.md),
especially the distinction between host and device random-number state.

Backend coverage is not identical: `testTransformerParity`, detailed cuDNN
convolution tests and diffusion-score tests still have CUDA-only paths;
Some older
tests return success after printing a skip message, so a passing CTest summary
alone does not establish that every test exercised the GPU. See the linked
validation notes for the checks actually run.
