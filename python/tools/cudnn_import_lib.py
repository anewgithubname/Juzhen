"""Make the import library MSVC needs to link cuDNN, from the DLL in NVIDIA's pip package.

    python python/tools/cudnn_import_lib.py <folder of nvidia-cudnn-cu12> <output folder>

On Windows NVIDIA's package nvidia-cudnn-cu12 has the DLLs (nvidia/cudnn/bin) and the headers
(nvidia/cudnn/include) but not cudnn.lib, the small file the linker reads to learn which functions
cudnn64_9.dll offers. This writes that file from the DLL's own list of functions, with the tools of
Visual Studio (dumpbin and lib, so run it from a developer prompt). The build is then told where things are:

    -DCUDNN_INCLUDE_DIR=<folder of nvidia-cudnn-cu12>/include -DCUDNN_LIBRARY=<output folder>/cudnn.lib

Nothing of cuDNN itself goes into the wheel: at run time the module loads the DLLs of the pip package.
"""
import pathlib
import re
import subprocess
import sys


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    package, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    dlls = sorted((package / "bin").glob("cudnn64_*.dll"))
    if len(dlls) != 1:
        raise SystemExit(f"cudnn_import_lib.py: expected one cudnn64_*.dll in {package / 'bin'}, found {len(dlls)}")
    dll = dlls[0]
    listing = subprocess.run(["dumpbin", "/nologo", "/exports", str(dll)],
                             check=True, capture_output=True, text=True).stdout
    # A line of the export table: ordinal, hint, address, name.
    names = re.findall(r"^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]{8}\s+(\w+)", listing, flags=re.M)
    if not names:
        raise SystemExit(f"cudnn_import_lib.py: no functions found in {dll}")
    out.mkdir(parents=True, exist_ok=True)
    definition = out / "cudnn.def"
    definition.write_text(f"LIBRARY {dll.name}\nEXPORTS\n" + "".join(f"    {n}\n" for n in names))
    subprocess.run(["lib", "/nologo", f"/def:{definition}", f"/out:{out / 'cudnn.lib'}", "/machine:x64"], check=True)
    print(f"{out / 'cudnn.lib'}: {len(names)} functions of {dll.name}")


if __name__ == "__main__":
    main()
