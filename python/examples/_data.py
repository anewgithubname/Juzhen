"""Where the examples keep downloaded data, and how they fetch it.

The examples that need a public data set (text8, CIFAR-10, ...) call
fetch() the first time they run. The files go to the datasets/ folder of the
Juzhen source tree when the examples are run from one, and to a datasets/
folder next to the examples otherwise; both are ignored by git.
"""

import os
import sys
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))


def folder():
    """The folder for data sets (created on first use)."""
    tree = os.path.normpath(os.path.join(_HERE, "..", "..", "datasets"))
    path = tree if os.path.isdir(os.path.join(tree, "MNIST")) else os.path.join(_HERE, "datasets")
    os.makedirs(path, exist_ok=True)
    return path


def results(name):
    """The folder for what an example writes (weights, samples): res/<name> next to datasets/."""
    return os.path.join(os.path.dirname(folder()), "res", name)


def fetch(url, path, size):
    """Download url to path unless a file of the expected size is already there.

    size is the number of bytes the file should have; a download of a
    different size is refused and removed, so a broken transfer or an error
    page never passes for the data.
    """
    if os.path.exists(path) and os.path.getsize(path) == size:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"downloading {url}\n  to {path} ({size / 1e6:.0f} MB) ...", flush=True)
    partial = path + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
            done = 0
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if sys.stdout.isatty():
                    print(f"\r  {done / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
        if sys.stdout.isatty():
            print()
    except OSError as error:
        if os.path.exists(partial):
            os.remove(partial)
        raise SystemExit(f"could not download {url}: {error}\n"
                         f"Download it by hand and put it at {path}") from None
    got = os.path.getsize(partial)
    if got != size:
        os.remove(partial)
        raise SystemExit(f"{url} gave {got} bytes, expected {size}: not kept. "
                         f"Download it by hand and put it at {path}")
    os.replace(partial, path)
    return path


def mnist(download=True):
    """The folder with MNIST for jz.datasets.mnist(path), or None if it is not there.

    A package installed with pip has no MNIST files (a build from the source
    tree finds its own). The archive is the one of the Juzhen repository.
    """
    path = os.path.join(folder(), "MNIST")
    if os.path.exists(os.path.join(path, "train_x.matrix")) or os.path.exists(os.path.join(path, "dataset.zip")):
        return path
    if not download:
        return None
    fetch("https://github.com/anewgithubname/Juzhen/raw/main/datasets/MNIST/dataset.zip",
          os.path.join(path, "dataset.zip"), 17_077_106)
    return path


def text8(download=True):
    """The path of text8 (the first 100 MB of cleaned English Wikipedia), or None if it is not there."""
    import zipfile

    path = os.path.join(folder(), "text8")
    if os.path.exists(path) and os.path.getsize(path) == 100_000_000:
        return path
    if not download:
        return None
    archive = fetch("https://mattmahoney.net/dc/text8.zip", path + ".zip", 31_344_016)
    with zipfile.ZipFile(archive) as z:
        z.extract("text8", folder())
    return path


def cifar10(download=True):
    """The folder with the five data_batch_k.bin files of CIFAR-10, or None if it is not there."""
    import tarfile

    path = os.path.join(folder(), "CIFAR10", "cifar-10-batches-bin")
    names = [f"data_batch_{k}.bin" for k in range(1, 6)]
    if all(os.path.exists(os.path.join(path, n)) and os.path.getsize(os.path.join(path, n)) == 30_730_000
           for n in names):
        return path
    if not download:
        return None
    archive = fetch("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                    os.path.join(folder(), "CIFAR10", "cifar-10-binary.tar.gz"), 170_052_171)
    os.makedirs(path, exist_ok=True)
    with tarfile.open(archive) as tar:
        for n in names:                                    # only the files we know, by name
            member = tar.getmember("cifar-10-batches-bin/" + n)
            with tar.extractfile(member) as source, open(os.path.join(path, n) + ".part", "wb") as out:
                out.write(source.read())
            os.replace(os.path.join(path, n) + ".part", os.path.join(path, n))
    return path
