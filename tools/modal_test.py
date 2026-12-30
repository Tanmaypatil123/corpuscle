"""Run compiled kernels on Modal GPUs. Select the workspace with MODAL_PROFILE.

python tools/modal_test.py --folders build/kernels --gpus A100 L4 [--kernels gemm_mma_f16]
Each folder holds build_kernels.py output. All folders share one container per GPU.
"""
import argparse
import json
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "corpuscle"))  # In the container, gpu_test.py sits beside this file instead.
import gpu_test

app = modal.App("corpuscle-test")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.5", "torch").add_local_file(ROOT / "corpuscle" / "gpu_test.py", "/root/gpu_test.py")


@app.function(image=image, timeout=300, max_containers=1)
def remote(folders, names):
    import json
    import subprocess
    import sys
    from pathlib import Path
    import tempfile

    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    runs = {}
    for label, files in folders.items():
        folder = Path(tempfile.mkdtemp())
        for name, data in files.items():
            (folder / name).write_bytes(data)
        # A hung kernel can only be cleared by ending its process, and Modal restarts a container that dies.
        code = subprocess.run([sys.executable, "/root/gpu_test.py", folder, *names]).returncode
        found = list(folder.glob("gpu_sm*.json"))
        if not found:
            raise RuntimeError(f"{label}: the tests stopped with exit code {code}")
        runs[label] = json.loads(found[0].read_text())
    return dict(driver=driver, runs=runs, cublas=cublas())


def cublas(n=8192, trials=15, batch=5):
    """Time PyTorch matmul on the same GPU, with the same batching and event timing as gpu_test."""
    from statistics import median

    import torch

    out = {"torch": str(torch.__version__)}
    for kind, dtype in [("f16", torch.float16), ("bf16", torch.bfloat16)]:
        if kind == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            continue
        a, b, c = [torch.zeros(n, n, dtype=dtype, device="cuda") for _ in range(3)]
        for _ in range(5):
            torch.matmul(a, b, out=c)
        times = []
        for _ in range(trials):
            start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(batch):
                torch.matmul(a, b, out=c)
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) * 1000 / batch)
        out[kind] = dict(us=median(times), TFLOPs=2 * n**3 / median(times) / 1e6)
        del a, b, c
        torch.cuda.empty_cache()
    return out


def read(folder):
    files = {p.name: p.read_bytes() for p in folder.iterdir() if p.suffix == ".cubin"}
    return files | {p.name: p.read_bytes().split(b"\n", 1)[0] + b"\n" for p in folder.glob("*.mlir")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folders", nargs="+", type=Path, required=True)
    p.add_argument("--gpus", nargs="+", required=True)
    p.add_argument("--kernels", nargs="*", default=[])
    opts = p.parse_args()
    folders, failed = {f.name: read(f) for f in opts.folders}, False
    with modal.enable_output(), app.run():
        calls = {g: remote.with_options(gpu=g).spawn(folders, opts.kernels) for g in opts.gpus}
        for gpu, call in calls.items():
            try:
                result = call.get()
            except Exception as e:  # Report one GPU's failure without losing the others.
                print(gpu, "FAILED", repr(e))
                failed = True
                continue
            for folder in opts.folders:
                run = dict(requested=gpu, driver=result["driver"], **result["runs"][folder.name], cublas=result["cublas"])
                (folder / f"modal_{gpu}.json").write_text(json.dumps(run, indent=2) + "\n")
                failed |= gpu_test.failed(run)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
