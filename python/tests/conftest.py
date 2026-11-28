import os

import numpy as np
import pytest

import juzhen as jz

# every device of the build, unless JUZHEN_TEST_DEVICES names them (a machine without a usable GPU can
# still test the CPU half of a GPU build: JUZHEN_TEST_DEVICES=cpu)
DEVICES = [d for d in os.environ.get("JUZHEN_TEST_DEVICES", "cpu,gpu").split(",")
           if d == "cpu" or (d == "gpu" and jz.has_gpu())]
GPU = "gpu" in DEVICES  # may a test that moves matrices between the devices use the GPU?


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def close(m, expected, tol=1e-5):
    """Compare a juzhen matrix with a numpy array (float32 tolerances)."""
    got = m.numpy() if isinstance(m, jz.Matrix) else np.asarray(m)
    expected = np.asarray(expected, dtype=np.float32)
    assert got.shape == expected.shape, f"shape {got.shape} != {expected.shape}"
    np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)
