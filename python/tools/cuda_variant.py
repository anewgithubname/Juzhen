"""Turn python/pyproject.toml into the project of the CUDA wheels, in place.

    python python/tools/cuda_variant.py

The CUDA wheels are a project of their own on PyPI, pyjuzhen-cu12, built from this same folder: the same
module (juzhen) compiled with the CUDA backend. They do not carry the CUDA libraries. NVIDIA publishes them
as packages of their own, which become requirements here; pip installs them next to juzhen, and the module
looks for them there (JUZHEN_NVIDIA_PACKAGES in python/CMakeLists.txt). A machine then needs the NVIDIA
driver and nothing else.

This rewrites the name, the requirements and the build options. It is run on a copy of the repository
(the build machine's checkout) just before the wheels are built, and never committed.
"""
import pathlib

# The libraries the module links: cudart, cuBLAS, cuRAND and cuDNN, in the versions the wheels are built
# with (CUDA 12.9, see .github/workflows/wheels.yml) or later ones of CUDA 12 and cuDNN 9. A library of
# CUDA 12 runs code built with an earlier 12.x toolkit, not the other way round.
REQUIREMENTS = [
    "numpy",
    "nvidia-cuda-runtime-cu12>=12.9",
    "nvidia-cublas-cu12>=12.9",
    "nvidia-curand-cu12>=10.3.10",
    "nvidia-cudnn-cu12>=9.5,<10",
]
# Kernels for every generation from the GTX 10 series (sm_61) on; a newer card runs the nearest older one.
ARCHITECTURES = "61;70;75;80;86;89;90"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"cuda_variant.py: expected exactly one {old!r} in pyproject.toml")
    return text.replace(old, new)


def main():
    path = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    raw = path.read_bytes()
    ending = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    text = replace_once(text, 'name = "pyjuzhen"\n', 'name = "pyjuzhen-cu12"\n')
    text = replace_once(text, 'dependencies = ["numpy"]\n',
                        "dependencies = [\n" + "".join(f'    "{r}",\n' for r in REQUIREMENTS) + "]\n")
    text = replace_once(text, 'NVIDIA_CUDA = "OFF"\n',
                        'NVIDIA_CUDA = "ON"\n'
                        'JUZHEN_NVIDIA_PACKAGES = "ON"\n'
                        'JUZHEN_PROJECT_DIR = ""\n'
                        f'CMAKE_CUDA_ARCHITECTURES = "{ARCHITECTURES}"\n')
    path.write_bytes(text.replace("\n", ending).encode("utf-8"))
    print(f"{path}: now the project pyjuzhen-cu12")


if __name__ == "__main__":
    main()
