# Windows 的 GPU 包，和各配置的测试（2026-11-29）

状态：分支 `windows-gpu-wheels`，只有本地提交，没有推送，没有发布。

要有的六种配置：Windows / Linux / macOS 的 CPU，Windows / Linux 的 CUDA，Windows 的 ROCm。macOS 的包同时带 Metal，所以实际测了七种。

## 1. 结论

- 六种配置的包都有了。四种是已经发布的 0.1.1（`pyjuzhen` 的三个系统、`pyjuzhen-cu12` 的 Linux）；两种是这次新做的，手工编译并在真机上测过：`pyjuzhen-cu12` 的 Windows 版，和新项目 `pyjuzhen-rocm7`（Windows，AMD 显卡）。之后 CI 也把这两种做了出来，CI 的产物在同样的两台机器上测试通过（见第 5 节）；都还没有发布。
- 正确性：七种配置上，16 种基础运算的结果和 PyTorch 一致（相对差不超过 1e-6），四个经典算法和 numpy（float64）一致（不超过 3e-6），三个网络（两个 MLP、一个卷积网络）从同样的权重出发、喂同样的批次，第一步的 loss 和 PyTorch 相同到舍入误差，之后的曲线贴在一起。Python 测试在每种配置上都通过。
- 性能：GPU 上和 PyTorch 相当或更快（RTX 4090 上七个程序快 1.2 到 3.6 倍）；CPU 上矩阵乘法相当，逐元素运算在中等大小（1024 × 1024）比 PyTorch 慢 2 到 8 倍，因为 Juzhen 的逐元素运算是单线程的。个别运算差得更多，列在第 6 节。
- 查出并修掉三个问题。一是 Metal 上“内维很长、结果很小”的矩阵乘法和求和（`X.T @ X`，样本多、特征少）比 CPU 慢 10 到 100 倍，k-means 因此比 PyTorch 慢 11 倍，修完后是 PyTorch 的 0.87 倍。二是 OpenBLAS 默认每个逻辑 CPU 开一个线程，超线程的机器上小矩阵反而慢；改成每个物理核一个（PyTorch 也是这样）后，Linux 上小网络每步快 1.4 到 1.7 倍。三是 `jz.topk`：GPU 上只取一两行时很慢（语言模型抽样时的一行 4096 个分数取前 40：RTX 4060 上 3.5 毫秒，ROCm 上 18 毫秒），CPU 和 Metal 上行多、k 大时也慢；改完后分别是 0.05、0.23 毫秒；一行时各后端快 6 到 80 倍。
- 每个 C++ demo 都有了 Python 版本（新写 16 个，含 TinyStories），加上原有的 8 个，在各配置上都能跑（第 7 节）。
- TinyStories：Python 和 C++ 算出的数逐位相同，速度差 1% 以内（第 8 节）。

## 2. 各配置的包

| 配置 | 包 | 来源 | 测试机器 | Python 测试 |
|---|---|---|---|---|
| Windows CPU | `pyjuzhen` 0.1.1 | PyPI | 笔记本（Ryzen AI Max）；另一台 Windows 笔记本 | 271 通过（发布时） |
| Linux CPU | `pyjuzhen` 0.1.1 | PyPI | Ryzen 7 5800X3D | CI 通过 |
| macOS CPU + Metal | `pyjuzhen` 0.1.1 | PyPI | M2 | 523 通过（发布时） |
| Linux CUDA | `pyjuzhen-cu12` 0.1.1 | PyPI | RTX 4090 | 524 通过（发布时） |
| Windows CUDA | `pyjuzhen-cu12` 0.1.1，Windows 版 | 这次手工编译 | RTX 4060 笔记本 | 552 通过，5 跳过 |
| Windows ROCm | `pyjuzhen-rocm7` 0.1.1 | 这次手工编译 | Radeon 8060S（本机） | 553 通过，4 跳过 |

（新包的测试数比发布时多，是因为这个分支加了测试。跳过的是：MNIST 数据不在包里；卷积只在 GPU 上的构建里 CPU 的卷积测试；“把 GPU 藏起来”的测试在 Windows 的 CUDA 上做不了。分支的最终代码另外在 Linux（CPU，从源码编译，286 通过）和 M2（Metal，从源码编译，551 通过，另有一个因为那份源码副本里缺 MNIST 的测试文件而失败）上跑过。）

两个新包的文件放在工作树的 `wheelhouse-local/`（没有进 git）：`pyjuzhen_cu12-0.1.1-cp313-cp313-win_amd64.whl`（13.9 MB，sm_61 到 sm_90）和 `pyjuzhen_rocm7-0.1.1-cp312-cp312-win_amd64.whl`（13.6 MB，七个 GPU 系列）。

## 3. Windows 的 CUDA 包

和 Linux 的一样：模块里不带 CUDA 的库，`nvidia-cuda-runtime-cu12`、`nvidia-cublas-cu12`、`nvidia-curand-cu12`、`nvidia-cudnn-cu12` 是它的依赖，pip 一起装上，机器上只需要 NVIDIA 驱动。

做的时候遇到的四件事：

1. **nvcc 编不过 spdlog。** spdlog 里的 fmt 在 Windows 上要求源文件按 UTF-8 编译（MSVC 的 `/utf-8`）。nvcc 自己的前端先读一遍文件，它没有这个开关，静态断言失败。给 nvcc 编译的文件加了 `FMT_UNICODE=0`（只关掉这项检查），MSVC 那一遍仍然带 `/utf-8`（`CMakeLists.txt`）。
2. **NVIDIA 的 pip 包里没有 nvcc，也没有 cuDNN 的导入库。** 编译器只能来自 NVIDIA 的安装程序。cuDNN 的 pip 包有头文件和 DLL，缺 `cudnn.lib`；`python/tools/cudnn_import_lib.py` 用 Visual Studio 自带的 `dumpbin` 和 `lib` 从 DLL 生成它（243 个函数）。
3. **运行时怎么找到 DLL。** Windows 不在 PATH 里找扩展模块的 DLL。`juzhen/__init__.py` 把 `site-packages/nvidia/<名字>/bin` 加进 DLL 搜索目录。
4. **cuDNN 第一次卷积时崩溃。** `cudnn64_9.dll` 只是个壳，第一次用时按名字去加载其余几个 DLL，这次查找走的是 PATH，找不到就直接终止进程（“Invalid handle. Cannot load symbol cudnnCreate”）。所以同样的目录也放进了本进程的 PATH。

测过的情形：

- RTX 4060，全新环境，PATH 只留 Windows 自己的目录：进程加载的 CUDA 库全部来自 pip 包，Python 测试全部通过，卷积走 cuDNN。
- 没有 NVIDIA 显卡的机器（本机）：能导入，`jz.has_gpu()` 是 False，CPU 测试 269 通过，`device="gpu"` 给出原因（“CUDA driver version is insufficient”）。
- 依赖没装（`--no-deps`）：导入时报错，并说出要装哪四个包。原先想在这种情况下退回到系统里的 CUDA 工具包，试了不行（工具包里没有 cuDNN），去掉了。

编译用的是那台机器上的 CUDA 12.4 工具包，运行用的是 pip 的 12.9 库；CI 里写的是 12.9。

## 4. Windows 的 ROCm 包

AMD 把 Windows 的 ROCm 发成了 pip 包，它自己的 PyTorch 就建在上面：`rocm-sdk-core`（运行库和编译器 clang）、`rocm-sdk-devel`（头文件和导入库）、`rocm-sdk-libraries-custom`（hipBLAS、rocBLAS、rocRAND 等），地址是 `https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`。所以 ROCm 包可以和 CUDA 包走同一条路：只用这些 pip 包就能编译，模块里不带 ROCm 的库，运行时去同一个 Python 环境里找（`site-packages/_rocm_sdk_core/bin` 和 `_rocm_sdk_libraries_custom/bin`）。

要知道的几件事：

1. **这些包不能写成依赖。** PyPI 上叫 `rocm`、`rocm-sdk-core`、`rocm-sdk-devel` 的项目不是 AMD 的（别人占的名字，版本 0.1.0，作者栏是“Your Name”），`rocm-sdk-libraries-custom` 在 PyPI 上根本没有。写成依赖的话 pip 会装错东西。所以 `pyjuzhen-rocm7` 只依赖 numpy，用户照 AMD 给 PyTorch 的说明先装好 ROCm 的包；已经在跑 AMD 的 PyTorch 的环境里本来就有。找不到时导入会报错并说明该装什么。
2. **AMD 的 HIP SDK 安装程序不能代替。** 它装的 hipBLAS 叫 `libhipblas.dll`，pip 包里的叫 `hipblas.dll`，按后者链接的模块在前者上加载不了。试过，去掉了这条退路。
3. **路径不能深。** AMD 的包里文件名最长 158 个字符，环境所在的文件夹超过大约 80 个字符就装不上（Windows 的 260 字符限制），开发包的解压也会失败。手工编译时的环境因此放在一个路径很短的临时文件夹里；CI 里用 `C:\r`。
4. **一个包覆盖七个 GPU 系列。** `ROCM_OFFLOAD_ARCH` 现在可以写多个（逗号分开）：gfx1100、gfx1101、gfx1102（RX 7000），gfx1150、gfx1151（Ryzen AI 300 / AI Max），gfx1200、gfx1201（RX 9000），正好是 AMD 的 Windows 库支持的那些。只有 gfx1151 在真机上跑过。编译一个 Python 版本在 16 核上 2 到 4 分钟。
5. **名字。** 我取的是 `pyjuzhen-rocm7`（仿照 `-cu12`：DLL 的主版本号是 7）。PyPI 上还没有这个项目，改名只需改 `python/tools/rocm_variant.py`。

测过的情形：

- Radeon 8060S，PATH 只留 Windows 自己的目录、`HIP_PATH` 清空：进程加载的 ROCm 库全部来自 pip 包，Python 测试全部通过。
- 和 AMD 的 PyTorch（2.9.1+rocm7.2.1）装在同一个环境、在同一个进程里用：两种导入顺序都试了，两个库轮流在同一块 GPU 上算矩阵乘法、各训练一个小网络，结果都对。这是最常见的用法（已经装了 AMD 的 PyTorch 的人再装 Juzhen）。
- 环境里没有 AMD 的包：导入时报错并说明该装什么。

## 5. CI

`.github/workflows/wheels.yml` 多了两个任务，是照手工编译的步骤写的：

- `cuda-windows`：用 NVIDIA 的网络安装程序装 CUDA 12.9 的编译器和头文件，cuDNN 用 pip 包加上面的脚本，Ninja + MSVC。产物和 Linux 的 CUDA 包一起上传到 `pyjuzhen-cu12`（`publish-cuda` 现在也等它）。
- `rocm-windows`：把 AMD 的 pip 包装进 `C:\r` 当工具链，编译 Python 3.11 到 3.13（AMD 自己的 PyTorch 只有 3.12；每个版本要为七个系列编译内核）。产物只保留，不上传：PyPI 上没有这个项目，可信发布也没有登记。CI 上不测试：测试环境里得再装一遍 AMD 的库（1.2 GB），而且没有这些库模块加载不了。

两个任务都在 `windows-2022` 上跑，不是 `windows-latest`。分支推送后第一次运行两个都失败了，原因相同：`windows-latest` 现在装的是 Visual Studio 2026，CUDA 12.9 的 `host_config.h` 只接受 2017 到 2022，AMD 的 clang 22 的 HIP 头文件和它的 `<cmath>` 冲突（`isgreater` 一类的函数）。`windows-2022` 上是 Visual Studio 2022，和手工编译时一样。GitHub 停用 `windows-2022` 之前要另想办法（更新的 CUDA、AMD 更新的编译器，或者在新镜像上选旧的工具集）。

改过之后的运行全部通过：`rocm-windows` 约 8 分钟（三个 Python 版本），`cuda-windows` 约 28 分钟（七个 Python 版本）。CI 的机器没有显卡，所以把 CI 的产物拿回真机上测了：

- CI 的 `pyjuzhen_rocm7` Python 3.12 版，Radeon 8060S：553 个通过，4 个跳过。3.11 和 3.13 的没有测。
- CI 的 `pyjuzhen_cu12` Windows Python 3.13 版，RTX 4060，全新环境加 PyPI 上 NVIDIA 的包：552 个通过，5 个跳过。其余六个 Python 版本没有在显卡上测。

## 6. 正确性和性能：和 PyTorch、numpy 比

两个脚本，每个库在自己的进程里跑，数据相同：

- `python/benchmarks/linalg_vs_torch.py`（原有）：16 种基础运算，n = 256、1024、4096，比结果，比用时。
- `python/benchmarks/learning_vs_torch.py`（新写）：七个完整的小程序，每个用 Juzhen、PyTorch 各写一遍，前四个再用 numpy（float64）写一遍：梯度下降解最小二乘、逻辑回归、k-means、幂迭代求最大特征值、MLP 分类（64-256-256-10，ReLU，AdamW，交叉熵）、MLP 回归（1-64-64-1，tanh，平方误差）、CNN 分类（12 × 12 的图，两层 3 × 3 卷积，第二层步长 2，再接一个线性层）。三个网络在两个库里从同样的权重出发，按同样的顺序看同样的批次。卷积是各后端差别最大的部分（CPU、CUDA 的 cuDNN、ROCm、Metal 各有各的实现）；一个构建里卷积只在一个设备上，另一个设备上这个程序略过。

每种配置上 Juzhen 用的是上表里的包；PyTorch 是那台机器上的：Windows (a) 是 AMD 的 ROCm 版 2.9.1（本机，它的 CPU 矩阵乘法很慢，所以这一列里 Juzhen 的乘法快 20 倍不说明问题），Windows (b) 是 2.14.1+cu126（RTX 4060 那台），Linux 是 2.15.0，macOS 是 2.15.0。

### 结果一致吗

表在文末附录 A。各配置全部一致：基础运算和 PyTorch 的相对差最大 9e-7；四个算法和 numpy 的相对差最大 2.3e-6；三个网络第一步的 loss 相对差不超过 9e-8；第 50 步在三个系统的 CPU、Linux 的 CUDA、Metal 上不超过 1e-6。Windows CUDA 上第 50 步差 5e-5（卷积网络，两边都是 cuDNN）。ROCm 上差 3e-4：Juzhen 在 ROCm 上的曲线和它在 CPU 上的相同，偏的是 PyTorch 的 ROCm 版。

### 用时

完整的表在附录 A（Linux 的两列是在那台机器空闲时量的；别的任务占着 GPU 时每次同步都被拖成 2.27 毫秒，那一轮的计时作废了，结果的核对仍然有效）。要点：

- **GPU**：RTX 4090 上七个程序 Juzhen 全部更快（1.15 到 3.6 倍）；RTX 4060 上 0.74 到 2.3 倍；ROCm 上 0.90 到 7 倍；Metal 上修完后 0.76 到 2.0 倍，另有幂迭代 0.25。卷积网络在三种 GPU 上分别是 PyTorch 的 2.3、1.6、0.76 倍速度。基础运算在 n = 4096 时几何平均是 PyTorch 的 0.87 到 1.00 倍。
- **CPU**：矩阵乘法相当或更快（Linux 0.93 到 1.15，macOS 0.91 到 1.06，Windows (b) 1.4 到 2.0）。逐元素运算 n = 4096 时相当或更快，n = 1024 时慢 2 到 8 倍：PyTorch 用多线程，Juzhen 单线程，这个大小正好是多线程划算而内存带宽还没成为瓶颈的地方。七个程序（0.1.1，改线程数之前）在 Linux 上是 PyTorch 的 0.24 到 1.19 倍，macOS 上 0.80 到 1.81 倍，Windows (b) 上 0.24 到 1.20 倍。CPU 上的卷积比 PyTorch 慢 1.5 到 4 倍。

明显慢的几项（PyTorch 用时 / Juzhen 用时，越小越差）：

| 运算 | 哪里 | 比值 | 原因 |
|---|---|---|---|
| `exp(A)` | 三个系统的 CPU | 0.05 到 0.36 | 逐个调用 C 库的 `exp`，没有向量化，单线程 |
| `max(A, axis=1)` | Windows、Linux 的 CPU | 0.02 到 0.16 | 单线程；Windows 上 MSVC 没有把那段循环向量化（比 Linux 的同一段慢 4 倍） |
| `A[n/4 行]` | 所有 CPU，CUDA、ROCm | 0.11 到 0.43 | 按行取数，逐个元素拷贝 |
| 逐元素运算，n = 1024 | 所有 CPU | 0.12 到 0.50 | 单线程 |
| 卷积网络 | Windows、Linux 的 CPU | 0.24 到 0.65 | CPU 上的卷积是库自己写的，没有专门优化 |
| 幂迭代（每步五六个很小的运算） | Metal；Windows (b) 的 CPU | 0.25 | 每个 Metal 内核的固定开销，约 40 微秒，PyTorch 约 10 微秒；CPU 上是小矩阵的线程开销，见下 |
| 长内维的乘积 | ROCm | 见下 | rocBLAS 本身慢，PyTorch 的 ROCm 版用的是同一个库 |

这些里只有线程开销那一项改了（见下）。前四项要么是给逐元素运算引入多线程，要么是换掉 `exp` 的实现（结果的最后一位会变），是需要你定的事。

### 修掉的一项：Metal 上长内维的乘积

k-means 在 Metal 上每步 9.7 毫秒，PyTorch 0.89。逐项计时后发现是两个运算：`H.T @ X`（16 × 20000 乘 20000 × 32）和对很长的行求和。MPS 的矩阵乘法和矩阵乘向量，用时和内维成正比：

| (m × k) @ (k × n) | 修之前，Metal | CPU | 修之后，Metal |
|---|---|---|---|
| 16 × 20000 × 32 | 1.5 到 4.0 毫秒 | 0.03 到 0.07 | 0.07 到 0.08 |
| 64 × 20000 × 64 | 1.8 到 5.4 | 0.14 到 0.19 | 0.19 到 0.26 |
| 16 × 100000 × 32 | 58 到 72 | 0.5 到 0.9 | 0.5 到 1.1 |
| 64 × 100000 × 64 | 78 到 92 | 1.3 到 1.9 | 1.9 到 2.4 |
| 16 行、每行 20000 个数求和 | 2.5 | 0.006 | 0.03 |

这是“样本多、特征少”的数据矩阵最常见的形状（`X.T @ X`、协方差、k-means 的中心更新）。Metal 的缓冲区是 CPU 也能读写的内存，所以改成：内维不小于 4096 且不小于结果行列数的 32 倍时，等 GPU 上排队的工作做完，直接在这些缓冲区上调用 CPU 的 BLAS（`cpp/mpsmatrix.cpp`，`long_inner`）。矩阵乘向量只有一个方向慢（沿缓冲区的列读），另一个方向留在 GPU 上：第一版把两个方向都改了，回归问题里的 `X.T @ r` 因为多等了一次 GPU 反而从 0.35 变成 0.78 毫秒，收窄后恢复。

修之后 k-means 每步 1.03 毫秒（PyTorch 的 0.87 倍），卷积网络从 1.50 降到 1.12 毫秒，其余程序不变。M2 上 Python 测试 535 通过（唯一没过的是那份源码里缺 MNIST 的测试文件），C++ 测试 61 个全过。新增了一个各种存储顺序下的长内维乘积测试。这项改动只影响 Metal，已发布的 0.1.1 里没有。

CUDA 没有这个问题（cuBLAS 在这些形状上很快）。ROCm 上 rocBLAS 也有（16 × 100000 × 32 要 10 毫秒，CPU 2.7），但 ROCm 的显存 CPU 读不到，退回 CPU 要先拷贝，而且 PyTorch 的 ROCm 版一样慢，没有动。

### 修掉的另一项：OpenBLAS 的线程数

Linux 的 CPU 上小网络明显慢（MLP 回归每步 1.5 毫秒，macOS 上 0.27）。换线程数试了一下已发布的包（Ryzen 7 5800X3D，8 核 16 线程；每步毫秒）：

| OpenBLAS 线程数 | 最小二乘 | 逻辑回归 | 幂迭代 | MLP 分类 | CNN |
|---|---|---|---|---|---|
| 16（默认：逻辑 CPU 数） | 0.61 | 0.54 | 0.077 | 1.65 | 4.1 |
| 8（物理核数） | 0.39 | 0.45 | 0.049 | 1.12 | 2.6 |
| 4 | 0.58 | 0.65 | 0.086 | 1.20 | 2.5 |
| 1 | 1.68 | 1.74 | 0.276 | 1.96 | 2.5 |

同一个核上的两个线程在中小规模的乘积里互相妨碍；大的乘积（n = 4096）两种线程数用时相同（161 对 158 毫秒）。PyTorch 默认就是物理核数。所以模块导入时把 OpenBLAS 的线程数降到物理核数（`juzhen/__init__.py` 的 `_physical_cores`：Linux 读 `/sys` 里的拓扑并尊重进程的 CPU 亲和性，Windows 问系统；查不到就不动）。用户设了 `OPENBLAS_NUM_THREADS` 或 `OMP_NUM_THREADS` 的话不碰。macOS 用 Accelerate，不受影响。

改完后从源码编译，在同一台机器上和已发布的包比：k-means 1.24 → 0.86，MLP 分类 1.60 → 1.12，MLP 回归 1.49 → 0.86，CNN 3.87 → 2.56 毫秒，其余不变。另一台 Windows 笔记本（16 个逻辑 CPU）上 8 线程比默认快 10% 到 30%。这项改动在已发布的 0.1.1 里没有；下面附录里 CPU 的数字都是 0.1.1 的，也就是改之前的。

MLP 回归（tanh）在 Linux 上 8 个线程以下都是 0.85 毫秒左右（默认 16 个时 1.5），仍比 macOS 慢 3 倍：剩下的是 glibc 的 `tanh` 逐个调用，和上表里的 `exp` 是同一类问题。

### 修掉的第三项：`topk`

TinyStories 的例子最初用 `scores[-1].topk(40)` 抽样，生成因此慢了 40%（第 8 节）。原因有两层：

- GPU 上每一行是一个线程，把这一行从头到尾扫 k 遍。行很多时（k 近邻一次 2000 行）这样正合适，只有一两行时就是一个线程在串行地干活。
- CPU 上（Metal 的选择也在主机上做）同样是扫 k 遍，用时和 k 成正比；而且这段循环只在 gcc 下被向量化，M2 上每个数每遍要 4 纳秒。

改法：CPU 上换成只扫一遍，手里一直留着按顺序排好的前 k 名，绝大多数数和第 k 名比一次就被放过，每个数约 1 纳秒，和 k 基本无关（k 大于 64 时改用 `nth_element`）。并列时仍然是位置靠前的在前，NaN 仍然跳过，不足 k 个时仍然补 NaN 和位置 -1，所以结果的约定和原来一样；新增的测试专门核对这三条。`topk` 的位置本来就是读回主机的 numpy 数组，调用它本来就要等 GPU，所以 CUDA 和 ROCm 上不超过四百万个数的选择现在直接拿到主机上做，更大的才留在设备上；Metal 全部走主机。

| 取前 k（毫秒，改之前 → 之后） | CUDA（RTX 4060） | ROCm | Metal | Linux CPU |
|---|---|---|---|---|
| 1 × 4096，k = 40（抽样） | 3.47 → 0.05 | 18.3 → 0.23 | 1.05 → 0.18 | 0.16 → 0.015 |
| 64 × 4096，k = 40 | 5.5 → 0.76 | 23.1 → 1.4 | 42.7 → 0.78 | |
| 256 × 4096，k = 40 | 19.8 → 2.9 | 24.8 → 3.8 | 168 → 2.5 | 21.4 → 3.4 |
| 2000 × 6000，k = 7（k 近邻） | 13.9 → 19.8（仍在设备上，是波动） | 26.5 → 25.4（同） | 349 → 15 | 40.8 → 9.9 |

中间走过两步弯路，记在这里免得重走：先是把 CPU 的算法整个换成 `nth_element`，结果 k 小的时候比原来慢一倍（k 近邻 41 → 78 毫秒）；再按 k 分两种算法，Linux 上好了，M2 上小 k 仍是 349 毫秒。最后才是上面的单遍做法。

## 7. 每个 demo 的 Python 版本

`examples/` 里的 C++ demo 原先有 8 个有 Python 版本，这次补了 15 个，每个 demo 都有了（两个网页版 demo 的计算就是 `demo_mnist.py` 和 `transformer_charlm.py`；TinyStories 语言模型见第 8 节）。新脚本都接受 `--device cpu|gpu` 和 `--steps`，默认很短（CPU 上一分钟左右），最后打印一行 `[done]`，开头几行写着 C++ demo 完整规模的命令。没有的数据第一次运行时自动下载（text8、CIFAR-10、TinyStories 的验证集，带大小检查），放在 `datasets/`。

新写的 15 个，默认设置下每个脚本的总用时（秒；`demo_gemm.py` 是 TFLOPS）。前五列用已发布的 0.1.1，后两列用新包：

| 脚本（对应的 C++ demo 同名） | Win CPU | Linux CPU | macOS CPU | Linux CUDA | macOS Metal | Win CUDA | Win ROCm |
|---|---|---|---|---|---|---|---|
| `demo_training.py` | 0.5 | 0.1 | 0.1 | 0.6 | 0.2 | 0.5 | 0.9 |
| `pagerank.py` | 0.4 | 0.1 | 0.1 | 0.5 | 0.1 | 0.5 | 1.0 |
| `helloworld_nn.py` | 1.0 | 1.0 | 0.5 | 3.2 | 2.4 | 7.7 | 6.5 |
| `demo.py` | 1.3 | 0.9 | 0.5 | 0.6 | 1.6 | 0.6 | 2.0 |
| `demo_gemm.py`（TFLOPS） | 0.32 | 0.75 | 1.08 | 26.8 | 1.75 | 5.87 | 0.64 |
| `demo_llm_tokens.py` | 0.6 | 0.2 | 0.2 | 0.8 | 0.5 | 1.1 | 2.6 |
| `demo_classification.py` | 34 | 42 | 10.9 | 0.7 | 4.2 | 1.1 | 3.7 |
| `demo_zeroflow.py` | 7.3 | 4.3 | 1.2 | 5.9 | 3.5 | 4.3 | 7.6 |
| `demo_arithmetic.py` | 112 | 82 | 35 | 5.0 | 15 | 6.0 | 20.8 |
| `demo_tsfm.py` | 44 | 45 | 14 | 21 | 18 | 29.6 | 35.4 |
| `demo_discretediffusion.py` | 66 | 53 | 22 | 2.4 | 14 | 4.9 | 19.0 |
| `demo_word2vec.py` | 81 | 88 | 34 | 2.7 | 19 | 10.2 | 28.8 |
| `demo_cnn_rectified.py` | 28 | 25 | 不能（见下） | 1.6 | 2.8 | 2.5 | 5.0 |
| `sample_cnn_rectified.py` | 5.3 | 5.6 | 不能（见下） | 0.9 | 0.5 | 0.8 | 1.3 |
| `demo_diffusion_tinystories.py` | 41 | 31 | 20 | 6.4 | 8.3 | 4.8 | 12.3 |

每个都跑到了 `[done]`，结果在各配置上是同样的数或同一个量级的数（比如加法 transformer 在七种配置上都把 4096 道没见过的三位数加法 100% 做对）。数字不完全相同的地方，是数据或初始权重来自 GPU 自己的随机数流；CIFAR 脚本第一步的 loss 随种子在 4400 到 7400 之间变，所以两个后端的首步 loss 不同不说明什么。macOS 的包里卷积只在 Metal 上，所以两个 CIFAR 脚本在 macOS 的 CPU 上跑不了。完整规模（C++ demo 的设置）在 RTX 4090 上各启动了 40 到 300 步后停掉，没有跑完。

原有的 8 个（`helloworld.py`、`fit_sin.py`、`fit_mnist.py`、`demo_mnist.py`、`knn.py`、`cnn_mnist.py`、`rectified_flow.py`、`transformer_charlm.py`）这次在 Windows CUDA、Windows ROCm 和 Windows CPU（0.1.1）上全部重跑了：都能跑（CPU 上 `cnn_mnist.py` 的 10 轮和 `transformer_charlm.py` 到 5 分钟的上限时停掉）。k 近邻在三者上的错误率都是 0.0306。`transformer_charlm.py` 默认 30000 步，CUDA 上 198 秒早停结束，ROCm 上到 15 分钟的上限时停掉（每步 220 毫秒，ROCm 上这个模型慢）。ROCm 上小网络普遍比 CUDA 慢一个量级（`demo_mnist.py` 2000 步：CUDA 1.9 秒，ROCm 24 秒；`cnn_mnist.py` 一轮：2 秒对 49 秒），PyTorch 的 ROCm 版在这块核显上也是同样的每次运算 0.1 毫秒的固定开销。

用 pip 装的包里没有 MNIST 数据，原有的四个 MNIST 例子（`fit_mnist.py`、`demo_mnist.py`、`knn.py`、`cnn_mnist.py`）因此在 pip 环境里一上来就报错。现在它们和别的例子一样：源码树里有就用，没有就从仓库下载那个 17 MB 的压缩包。

写 Python 版本时发现接口缺的东西（都没有补，记在这里）：

1. 不能往矩阵里写回若干行（没有 `A[rows] = M`，也没有“把这些行加到那些行上”）。word2vec 的更新只好像 C++ demo 那样乘一个 one-hot 矩阵。
2. `optim.AdamW` 和存档函数只接受一个 `nn.Sequential`，也没有拼接、跳连、残差的层。CIFAR 的 UNet 因此是手工接起来的 13 段网络、13 个优化器，权重存成 `.npz`，读不了 C++ 的 `unet.ckpt`。
3. 卷积在每个构建里只在一个设备上：Metal 和 CUDA 的包里 `--device cpu` 跑不了两个 CIFAR 脚本（库自己的报错说得清楚）。
4. 缺几个小东西：`Matrix.norm()`、`reshape`、`d_tanh`，脚本里各用一行代替。
5. 没有分位数（pinball）损失；C++ 里它是 demo 自带的 CUDA 内核，Python 里用矩阵运算写，所以每个后端都能跑。
6. 没有多线程的数据管线：时间序列 demo 的合成数据在 Python 里单核生成，完整规模下每步 0.2 秒（C++ 0.01 秒）。

## 8. TinyStories：Python 和 C++

`python/examples/tinystories.py` 是 `examples/demo_tinystories.cu` 的 Python 版；在 RTX 4090 上用已发布的 `pyjuzhen-cu12` 0.1.1 和本地编译的 C++ 比。全部结果、怎么重复、对接口的评价在 `python/benchmarks/tinystories_vs_cpp.md`，这里只记结论。设置是 demo 的：每步 64 个 256 词元的窗口，8 层 512 维 8 头，2950 万参数。

比的是四个程序：C++ demo（one-hot 输入进 `LinearLayer`）；C++“孪生”版（demo 换成 Python 例子用的词元层，由脚本生成）；Python 例子（`nn.Embedding` + `nn.PositionEmbedding`）；Python one-hot 版（逐层照搬 demo）。Python 例子和 demo 不是逐层相同的：demo 的第一层多一个偏置。孪生版和 one-hot 版就是为了同类相比。

**算出来的数一样。** 同一个计算的两边（C++ demo 对 Python one-hot，C++ 孪生对 Python 例子），从同样的初始权重、同样的窗口顺序出发，300 步的 loss 打印到 9 位全部相同。前提是学习率按 C++ 的方式取整：demo 用单精度算预热，Python 用双精度，1000 步预热里有 565 步的学习率差最后一位，不对齐的话曲线从第 14 到 19 步开始分开（到第 299 步差千分之二三）。同一个种子下两边建出来的 108 个参数矩阵逐位相同；Python 读 C++ 训练 1000 步的权重，验证 loss 2.70498133、准确率 41.9677734%，和 C++ 存下来的一模一样；权重文件两边互相能读，C++ 能用 Python 训练的权重写故事，反过来也行。各自从头训练 1000 步：Python 的验证 loss 2.7077，C++ demo 2.7050。

**一样快。**

| 程序 | 每步毫秒（中位数） | 词元/秒 | 显存 |
|---|---|---|---|
| C++ demo（one-hot） | 127.2 | 128,800 | 12,040 MiB |
| C++ 孪生（词元层） | 115.2 | 142,200 | 10,796 MiB |
| Python 例子 | 116.4 | 140,800 | 10,106 MiB |
| Python 例子，训练步放在 `@jz.compile` 里 | 116.4 | 140,800 | 10,362 MiB |
| Python one-hot | 136.6 | 119,900 | 11,944 MiB |

Python 比同一个网络的 C++ 慢 1%，比 C++ demo 快 8%（词元层不用造 one-hot 矩阵）。116 毫秒里 Python 自己的代码约占 0.25 毫秒。`@jz.compile` 能原样接受这个训练步，但没有变化：时间全在 GPU 上的大运算里。Python one-hot 版比 C++ demo 慢 9.4 毫秒，慢在造输入（两次 `nn.one_hot` 加 `jz.hstack` 要 8.2 毫秒，C++ 0.6 毫秒）。

**能写故事。** 训练 1000 步（约两分钟）后写出的故事和 C++ demo 同样水平；把 C++ 的随机抽样在 Python 里照做一遍，用 C++ 的权重写出的三个故事和 C++ 的逐字相同。每个词元 2.6 到 2.7 毫秒，C++ demo 3.04 到 3.06（Python 只把一行分数拷回主机，demo 拷整个 256 × 4096）。

**接口上碍事的地方**（按重要程度）：

1. `nn.Transformer` 是按固定的 batch 大小建的：生成要另建一个 batch 为 1 的网络，验证集必须正好 64 个窗口。
2. 序列必须正好 `seq_len` 个词元：短的提示要补到 256，每生成一个词元重算整个窗口（C++ 也一样）。
3. GPU 上的 `jz.topk` 慢：4096 个数里取前 40 要 1.8 毫秒（主机上 numpy 0.01 毫秒）。它看起来是抽样时最自然的写法，例子最初这样写，生成慢了 40%。（这一条已经修了，见第 6 节。）
4. 没有抽样函数（`jz.multinomial` 之类）。
5. 不能用 Python 写一个层，所以 demo 的第一层（查表加偏置）只能写成 one-hot 进 `nn.Linear`。
6. 不能冻结某个参数；参数的名字是位置（`layer2.Wq`），插一层后面全改名；存取权重要经过主机（113 MB 要 25 到 105 毫秒）。
7. `model.backward(loss.grad)` 调两次会悄悄把梯度加两遍。

顺带发现：C++ demo 如果换成词元层，会快 9%，省 1.2 GB 显存，两种语言跑的就是同一个程序。没有做的：训练到收敛（30000 步约一小时，两边都停在 1000 步）；别的机器和后端。

## 9. 这个分支里的改动

- `CMakeLists.txt`：nvcc + MSVC 下的 `FMT_UNICODE=0`；`ROCM_OFFLOAD_ARCH` 可以写多个。
- `python/CMakeLists.txt`、`python/juzhen/__init__.py`：Windows 上从厂商的 pip 包加载 GPU 的库（`JUZHEN_NVIDIA_PACKAGES`、新的 `JUZHEN_ROCM_PACKAGES`），找不到时的报错。
- `python/tools/cudnn_import_lib.py`、`python/tools/rocm_variant.py`（新）；`python/tools/cuda_variant.py`。
- `.github/workflows/wheels.yml`：`cuda-windows`、`rocm-windows`。
- `cpp/mpsmatrix.cpp`：Metal 上长内维的乘积和求和。
- `python/src/core.cu`、`python/juzhen/__init__.py`：OpenBLAS 每个物理核一个线程；`topk` 的选择算法和在哪里做。
- `python/benchmarks/learning_vs_torch.py`（新）；`python/benchmarks/tinystories_vs_cpp.py`、`tinystories_cpp_probe.py`、`tinystories_vs_cpp.md`（新）；`python/tests/test_matrix.py` 多三个测试，`topk` 的测试加了形状。
- `python/examples/`：16 个新脚本（含 `tinystories.py`）、`_data.py`、`_cifar_unet.py`；四个 MNIST 例子找数据的方式。`scripts/tinystories_prepare.py` 的数据目录改成从 `TS_DATA` 读。
- `python/README.md`：安装说明、例子的表。

## 10. 没有做的，和要你定的

1. **合并、发布都没有做。** 分支已推送（PR #39），新的两个 CI 任务已经跑通。发布下一个版本（0.1.2）之前还要：在 PyPI 上登记 `pyjuzhen-rocm7` 的可信发布（如果要上传它），给工作流加上它的上传任务，改版本号。
2. **CPU 上的多线程和 `exp` / `tanh`**（第 6 节的表）：要不要做，是设计上的取舍。
3. **ROCm 包只在 gfx1151 上跑过**；别的六个系列只是编译进去了。
4. **接口上缺的东西**（第 7、8 节的两个清单）除了 `topk` 的速度都没有补：往矩阵里写回若干行、多个网络共用一个优化器、不固定 batch 大小的 Transformer、抽样函数，是其中最碍事的四个。
5. **C++ 的 TinyStories demo 换成词元层**会快 9%、省 1.2 GB 显存，没有动 C++ 的 demo。
6. 三个修复（Metal 的长内维、OpenBLAS 的线程数、`topk`）都是库的行为变化，已发布的 0.1.1 里没有；测试都过了，但要不要随下一个版本发出去由你定。

## 附录 A：和 PyTorch 的对比，全部数字

列：Windows CPU (a) 是本机（Ryzen AI Max，PyTorch 是 AMD 的 ROCm 版，它的 CPU 矩阵乘法很慢）；Windows CPU (b) 和 Windows CUDA 是 RTX 4060 那台笔记本；Linux 两列是 Ryzen 7 5800X3D + RTX 4090；macOS 三列是 M2，“fixed”是这个分支从源码编译的（长内维的修复）。除“fixed”一列和两个新包（Windows CUDA、Windows ROCm）外，Juzhen 都是已发布的 0.1.1。

### 完整的小程序：每步毫秒，Juzhen | PyTorch | **PyTorch / Juzhen**（大于 1 是 Juzhen 快）

| 程序 | Windows CPU (a) | Windows CPU (b) | Linux CPU | macOS CPU | Windows CUDA | Linux CUDA | Windows ROCm | macOS Metal | macOS Metal, fixed |
|---|---|---|---|---|---|---|---|---|---|
| least squares | 1.30 \| 1.60 \| **1.23** | 1.42 \| 1.52 \| **1.07** | 0.61 \| 0.62 \| **1.02** | 0.36 \| 0.36 \| **1.02** | 0.09 \| 0.08 \| **0.83** | 0.03 \| 0.05 \| **1.76** | 2.36 \| 2.24 \| **0.95** | 0.35 \| 0.33 \| **0.95** | 0.35 \| 0.33 \| **0.94** |
| logistic regression | 1.28 \| 3.47 \| **2.71** | 1.56 \| 1.63 \| **1.04** | 0.54 \| 0.64 \| **1.19** | 0.48 \| 0.38 \| **0.80** | 0.11 \| 0.08 \| **0.74** | 0.05 \| 0.06 \| **1.15** | 2.40 \| 2.16 \| **0.90** | 0.40 \| 0.35 \| **0.88** | 0.38 \| 0.33 \| **0.87** |
| k-means | 1.59 \| 4.74 \| **2.98** | 1.62 \| 0.67 \| **0.41** | 1.22 \| 0.46 \| **0.38** | 0.63 \| 0.55 \| **0.87** | 0.27 \| 0.21 \| **0.76** | 0.10 \| 0.14 \| **1.50** | 2.09 \| 2.18 \| **1.04** | 9.99 \| 0.92 \| **0.09** | 1.04 \| 0.90 \| **0.86** |
| power iteration | 0.43 \| 0.39 \| **0.90** | 0.27 \| 0.06 \| **0.24** | 0.08 \| 0.07 \| **0.92** | 0.03 \| 0.03 \| **1.00** | 0.09 \| 0.07 \| **0.78** | 0.03 \| 0.04 \| **1.26** | 0.17 \| 0.19 \| **1.12** | 0.25 \| 0.06 \| **0.23** | 0.23 \| 0.06 \| **0.25** |
| MLP classifier | 2.92 \| 12.67 \| **4.34** | 2.08 \| 1.41 \| **0.68** | 1.65 \| 0.80 \| **0.48** | 0.38 \| 0.69 \| **1.81** | 0.54 \| 1.22 \| **2.28** | 0.23 \| 0.80 \| **3.41** | 1.48 \| 5.40 \| **3.66** | 0.63 \| 0.76 \| **1.20** | 0.63 \| 0.78 \| **1.23** |
| MLP regression | 0.90 \| 2.93 \| **3.26** | 0.69 \| 0.83 \| **1.20** | 1.50 \| 0.52 \| **0.35** | 0.27 \| 0.30 \| **1.10** | 0.59 \| 1.28 \| **2.16** | 0.24 \| 0.86 \| **3.63** | 0.70 \| 4.97 \| **7.07** | 0.27 \| 0.55 \| **2.03** | 0.28 \| 0.55 \| **1.98** |
| CNN classifier | 3.63 \| 2.37 \| **0.65** | 3.26 \| 1.49 \| **0.46** | 4.11 \| 0.97 \| **0.24** | 这个设备上没有卷积 | 0.76 \| 1.54 \| **2.03** | 0.36 \| 0.83 \| **2.31** | 2.09 \| 3.40 \| **1.63** | 1.50 \| 0.85 \| **0.57** | 1.12 \| 0.85 \| **0.76** |

### 完整的小程序：Juzhen 和别人的最大相对差

| 配置 | 对 numpy float64（四个算法） | 对 PyTorch（最后的数） | 网络第一步的 loss | 第 50 步的 loss |
|---|---|---|---|---|
| Windows CPU (a) | 5.8e-07 | 4.0e-07 | 8.7e-08 | 3.3e-07 |
| Windows CPU (b) | 5.8e-07 | 6.6e-07 | 8.7e-08 | 3.3e-07 |
| Linux CPU | 5.5e-07 | 9.4e-07 | 8.7e-08 | 3.4e-07 |
| macOS CPU | 4.8e-07 | 6.0e-07 | 8.7e-08 | 4.1e-07 |
| Windows CUDA | 9.8e-07 | 1.7e-07 | 0.0e+00 | 5.3e-05 |
| Linux CUDA | 5.8e-07 | 9.4e-08 | 8.7e-08 | 4.1e-07 |
| Windows ROCm | 1.1e-06 | 2.0e-04 | 0.0e+00 | 3.0e-04 |
| macOS Metal | 2.3e-06 | 2.4e-06 | 0.0e+00 | 7.0e-07 |
| macOS Metal, fixed | 1.7e-06 | 1.9e-06 | 0.0e+00 | 9.3e-07 |

### 基础运算（n × n，float32）：PyTorch 用时 / Juzhen 用时（大于 1 是 Juzhen 快）

n = 1024

| 运算 | Windows CPU (a) | Windows CPU (b) | Linux CPU | macOS CPU | Windows CUDA | Linux CUDA | Windows ROCm | macOS Metal | macOS Metal, fixed |
|---|---|---|---|---|---|---|---|---|---|
| `A @ B` | 19.48 | 1.37 | 0.93 | 0.91 | 1.18 | 0.90 | 1.02 | 0.84 | 0.84 |
| `A.T @ B` | 21.42 | 1.81 | 1.10 | 0.92 | 1.04 | 1.11 | 1.03 | 0.97 | 0.97 |
| `A @ v` | 0.49 | 0.44 | 1.18 | 1.01 | 1.26 | 1.47 | 0.98 | 0.78 | 0.78 |
| `A + B` | 0.28 | 0.23 | 0.18 | 0.47 | 0.76 | 1.02 | 0.72 | 0.98 | 0.98 |
| `A * B` | 0.32 | 0.22 | 0.19 | 0.40 | 0.70 | 1.34 | 0.73 | 0.98 | 0.98 |
| `A / B` | 0.22 | 0.18 | 0.12 | 0.40 | 0.95 | 1.30 | 0.93 | 0.98 | 0.98 |
| `2.5 * A` | 0.38 | 0.39 | 0.29 | 0.47 | 1.67 | 1.54 | 0.74 | 1.01 | 1.01 |
| `A + 0.5 * B` | 0.37 | 0.21 | 0.23 | 0.50 | 1.13 | 1.24 | 0.67 | 0.99 | 0.98 |
| `A.T + B` | 0.80 | 0.46 | 0.38 | 0.93 | 2.34 | 2.21 | 0.62 | 1.41 | 1.41 |
| `A += B` | 0.23 | 0.28 | 0.14 | 0.45 | 0.92 | 1.20 | 0.70 | 1.00 | 0.98 |
| `exp(A)` | 0.30 | 0.08 | 0.05 | 0.17 | 0.71 | 0.97 | 0.54 | 1.02 | 1.20 |
| `sum(A)` | 0.20 | 0.41 | 0.44 | 2.28 | 2.18 | 1.00 | 0.85 | 0.76 | 0.84 |
| `sum(A, axis=0)` | 0.48 | 0.49 | 1.44 | 3.15 | 2.37 | 1.22 | 1.05 | 1.00 | 1.00 |
| `max(A, axis=1)` | 0.02 | 0.03 | 0.07 | 0.43 | 1.63 | 1.64 | 0.72 | 1.13 | 1.14 |
| `sum(A * A)` | 0.28 | 0.30 | 0.12 | 0.60 | 1.32 | 1.07 | 0.90 | 0.69 | 0.69 |
| `A[n/4 rows]` | 0.14 | 0.21 | 0.16 | 0.34 | 0.36 | 0.43 | 0.24 | 0.75 | 0.75 |
| 几何平均 | **0.45** | **0.30** | **0.27** | **0.63** | **1.15** | **1.17** | **0.74** | **0.94** | **0.96** |

n = 4096

| 运算 | Windows CPU (a) | Windows CPU (b) | Linux CPU | macOS CPU | Windows CUDA | Linux CUDA | Windows ROCm | macOS Metal | macOS Metal, fixed |
|---|---|---|---|---|---|---|---|---|---|
| `A @ B` | 22.74 | 1.98 | 1.02 | 1.06 | 0.96 | 1.04 | 0.97 | 0.74 | 0.74 |
| `A.T @ B` | 23.26 | 1.93 | 1.15 | 1.00 | 1.09 | 1.00 | 1.00 | 0.91 | 0.91 |
| `A @ v` | 0.87 | 0.75 | 0.97 | 1.01 | 1.03 | 1.03 | 1.05 | 0.82 | 0.82 |
| `A + B` | 0.66 | 0.89 | 1.53 | 1.03 | 0.78 | 0.86 | 1.01 | 1.00 | 1.00 |
| `A * B` | 0.57 | 1.01 | 1.57 | 1.02 | 1.05 | 1.02 | 1.01 | 1.00 | 1.00 |
| `A / B` | 0.67 | 1.01 | 1.51 | 1.03 | 1.04 | 1.03 | 0.87 | 1.00 | 1.00 |
| `2.5 * A` | 0.63 | 1.13 | 2.06 | 1.05 | 1.02 | 1.05 | 0.93 | 1.00 | 1.00 |
| `A + 0.5 * B` | 0.65 | 1.02 | 1.63 | 1.03 | 0.85 | 0.90 | 0.63 | 1.00 | 1.00 |
| `A.T + B` | 1.54 | 1.56 | 1.19 | 1.78 | 1.45 | 1.23 | 1.72 | 2.23 | 2.23 |
| `A += B` | 0.57 | 1.03 | 0.47 | 1.02 | 1.28 | 1.01 | 0.98 | 0.95 | 0.95 |
| `exp(A)` | 0.36 | 0.15 | 0.30 | 0.16 | 0.71 | 0.70 | 0.49 | 1.00 | 1.00 |
| `sum(A)` | 0.53 | 0.74 | 0.48 | 0.36 | 1.01 | 0.96 | 0.91 | 0.69 | 1.01 |
| `sum(A, axis=0)` | 1.51 | 2.43 | 3.66 | 1.07 | 1.04 | 1.37 | 1.03 | 1.01 | 1.02 |
| `max(A, axis=1)` | 0.08 | 0.16 | 0.05 | 0.77 | 0.94 | 1.01 | 0.91 | 0.64 | 0.64 |
| `sum(A * A)` | 0.56 | 0.95 | 2.19 | 0.58 | 0.58 | 0.73 | 0.89 | 0.81 | 0.97 |
| `A[n/4 rows]` | 0.11 | 0.24 | 0.13 | 0.34 | 0.39 | 0.20 | 0.31 | 1.35 | 1.35 |
| 几何平均 | **0.83** | **0.83** | **0.84** | **0.78** | **0.91** | **0.89** | **0.87** | **0.97** | **1.00** |

### 基础运算：两个库的结果（每个结果的和、绝对值之和）最大相对差

- Windows CPU (a)：48 个结果，2.8e-07
- Windows CPU (b)：48 个结果，2.8e-07
- Linux CPU：48 个结果，2.6e-07
- macOS CPU：48 个结果，3.7e-07
- Windows CUDA：48 个结果，1.3e-07
- Linux CUDA：48 个结果，2.6e-07
- Windows ROCm：48 个结果，2.8e-07
- macOS Metal：48 个结果，9.0e-07
- macOS Metal, fixed：48 个结果，9.0e-07
