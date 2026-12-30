"""Compare the Blood FlashAttention-4 kernel with the authors' own and with PyTorch on a Modal B200.

python benchmarks/fa4_compare.py [--folder build/kernels] [--out build/fa4_compare.json]
Starts a billed GPU container. Select the workspace with MODAL_PROFILE.
"""
import argparse
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("corpuscle-fa4")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy", "einops", "packaging")
         .pip_install("flash-attn-4==4.0.0b45").add_local_file(ROOT / "corpuscle" / "gpu_test.py", "/root/gpu_test.py"))


@app.function(image=image, gpu="B200", timeout=290)
def compare(files):
    import ctypes as c
    from statistics import median
    import sys
    import tempfile

    import torch
    import torch.nn.functional as F
    from flash_attn.cute.interface import flash_attn_func
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sys.path.insert(0, "/root")
    import gpu_test

    folder = Path(tempfile.mkdtemp())
    for name, data in files.items():
        (folder / name).write_bytes(data)
    torch.zeros(1, device="cuda")
    cuda = gpu_test.Cuda()
    kernel = gpu_test.Kernel(cuda, folder, "fa4_bf16", "sm_100a")

    def clock(run, trials=6, batch=4):
        for _ in range(2):
            run()
        out = []
        for _ in range(trials):
            start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(batch):
                run()
            stop.record()
            stop.synchronize()
            out.append(start.elapsed_time(stop) * 1000 / batch)
        return out

    rows, d = [], 128
    for s, h in ((2048, 32), (8192, 16), (32768, 8)):
        bshd = [torch.randn(1, s, h, d, dtype=torch.bfloat16, device="cuda") for _ in range(3)]
        bhsd = [x.transpose(1, 2).contiguous() for x in bshd]
        out = torch.empty_like(bhsd[0])
        maps = [cuda.head_map(c.c_void_p(x.data_ptr()), "bf16", 1, h, s, (d, s * d, h * s * d)) for x in (*bhsd, out)]
        for causal in (False, True):
            def torch_run():
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    return F.scaled_dot_product_attention(*bhsd, is_causal=causal)

            runs = {"blood": lambda: kernel.launch((s // 128, h, 1), *maps, s, s, int(causal)),
                    "authors": lambda: flash_attn_func(*bshd, causal=causal), "torch": torch_run}
            theirs = runs["authors"]()
            theirs = theirs[0] if isinstance(theirs, tuple) else theirs
            runs["blood"]()
            torch.cuda.synchronize()
            gap = (theirs.transpose(1, 2).float() - out.float()).abs().max().item()
            times = {name: [] for name in runs}
            for i in range(4):  # Alternate the order, so that heat and clocks affect all alike.
                for name in list(runs)[::1 if i % 2 else -1]:
                    times[name] += clock(runs[name])
            flops = 4 * h * s * s * d / (2 if causal else 1)
            rows.append(dict(heads=h, length=s, causal=causal, largest_difference=gap, largest_output=theirs.float().abs().max().item(),
                             us={k: median(v) for k, v in times.items()}, TFLOPs={k: flops / median(v) / 1e6 for k, v in times.items()}))
    return dict(gpu=cuda.name, torch=str(torch.__version__), flash_attn_4="4.0.0b45", dtype="bf16", head_dim=d, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", type=Path, default=ROOT / "build" / "kernels")
    p.add_argument("--out", type=Path, default=ROOT / "build" / "fa4_compare.json")
    opts = p.parse_args()
    files = {f"fa4_bf16.sm_100a{ext}": (opts.folder / f"fa4_bf16.sm_100a{ext}").read_bytes() for ext in (".cubin", ".mlir")}
    with modal.enable_output(), app.run():
        result = compare.remote(files)
    opts.out.write_text(json.dumps(result, indent=2) + "\n")
    for r in result["rows"]:
        rates = "  ".join(f"{k} {v:,.0f}" for k, v in r["TFLOPs"].items())
        print(f"{'causal' if r['causal'] else 'full':6} {r['heads']} x {r['length']}: {rates} TFLOP/s, outputs differ by at most {r['largest_difference']:.2g}")


if __name__ == "__main__":
    main()
