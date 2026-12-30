"""Prebuilt Corpuscle kernels. Needs an NVIDIA driver to run them, but no CUDA toolkit, LLVM or Blood."""
from pathlib import Path

KERNELS = Path(__file__).resolve().parent / "kernels"


def available():
    """Map each kernel to the GPU targets it was compiled for."""
    out = {}
    for path in sorted(KERNELS.glob("*.cubin")):
        name, target = path.stem.rsplit(".", 1)
        out.setdefault(name, []).append(target)
    return out


from .api import Device, Matrix, UnsupportedGPU  # noqa: E402  api needs KERNELS.
