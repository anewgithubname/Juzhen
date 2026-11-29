"""Turn python/pyproject.toml into the project of the ROCm wheels for Windows, in place.

    python python/tools/rocm_variant.py

The ROCm wheels are a project of their own, pyjuzhen-rocm7, built from this same folder: the same module
(juzhen) compiled with the ROCm backend for AMD cards. Like the CUDA wheels they do not carry the GPU
libraries. AMD publishes ROCm for Windows as pip packages on its own server (repo.radeon.com), the ones its
PyTorch build runs on, and the module looks for them in the same Python environment
(JUZHEN_ROCM_PACKAGES in python/CMakeLists.txt). AMD's HIP SDK installer does not do instead: its
hipBLAS DLL has another name (libhipblas.dll) than the one these wheels are linked against.

Those packages are NOT requirements of the wheel, and must not become ones: the names rocm, rocm-sdk-core
and rocm-sdk-devel on PyPI are not AMD's (placeholder uploads by someone else, version 0.1.0), and
rocm-sdk-libraries-custom is not on PyPI at all, so pip could not find the right ones by name. The user
installs them from AMD's server, as for PyTorch.

This rewrites the name and the build options. The compiler has to be AMD's clang++ (CMAKE_CXX_COMPILER)
and CMake has to find AMD's packages (CMAKE_PREFIX_PATH); the build machine says where they are, see the
job rocm-windows in .github/workflows/wheels.yml. Run on a copy of the repository just before the wheels
are built, and never committed.
"""
import pathlib

# The families AMD's libraries for Windows have kernels for (ROCm 7.2): Radeon RX 7000 (gfx1100, gfx1101,
# gfx1102), Ryzen AI 300 and Ryzen AI Max (gfx1150, gfx1151), Radeon RX 9000 (gfx1200, gfx1201).
ARCHITECTURES = "gfx1100,gfx1101,gfx1102,gfx1150,gfx1151,gfx1200,gfx1201"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"rocm_variant.py: expected exactly one {old!r} in pyproject.toml")
    return text.replace(old, new)


def main():
    path = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    raw = path.read_bytes()
    ending = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    text = replace_once(text, 'name = "pyjuzhen"\n', 'name = "pyjuzhen-rocm7"\n')
    text = replace_once(text, 'NVIDIA_CUDA = "OFF"\n',
                        'NVIDIA_CUDA = "OFF"\n'
                        'ROCM_HIP = "ON"\n'
                        'HIP_PLATFORM = "amd"\n'
                        'JUZHEN_ROCM_PACKAGES = "ON"\n'
                        'JUZHEN_PROJECT_DIR = ""\n'
                        f'ROCM_OFFLOAD_ARCH = "{ARCHITECTURES}"\n')
    path.write_bytes(text.replace("\n", ending).encode("utf-8"))
    print(f"{path}: now the project pyjuzhen-rocm7")


if __name__ == "__main__":
    main()
