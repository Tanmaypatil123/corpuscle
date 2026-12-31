"""Build the Blood generator and compile every kernel for each GPU target in parallel.

python tools/build_kernels.py [--targets sm_80 sm_90a] [--kernels transpose ...] [--out build/kernels]
--package also writes OUT.zip, which gpu_test.py can run with only an NVIDIA driver, Python and NumPy,
and build/package, which pyproject.toml puts in the wheel.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PASSES = ["--canonicalize", "--cse", "--convert-scf-to-cf", "--convert-cf-to-llvm", "--convert-arith-to-llvm",
          "--convert-nvvm-to-llvm", "--mem2reg", "--reconcile-unrealized-casts", "--canonicalize", "--cse"]
# Portable targets run everywhere from their generation up. Targets ending in "a" use generation-specific ops.
PORTABLE = ["transpose", "transpose_views", "gemm_fma", "softmax", "rmsnorm", "layernorm", "swiglu", "rope", "gemv_f32"]
MMA = ["mma_peak_f16", "mma_peak_bf16", "gemm_mma_f16", "gemm_mma_bf16", "gemm_mma_i8"]
MATRIX = {"sm_75": PORTABLE, "sm_80": PORTABLE + MMA, "sm_86": PORTABLE + MMA, "sm_89": PORTABLE + MMA,
          "sm_90": PORTABLE + MMA + ["transpose16"], "sm_100": PORTABLE + MMA + ["transpose16"],
          "sm_90a": ["gemm_wgmma_f16", "gemm_wgmma_bf16", "gemm_wgmma_fp8", "chain_wgmma_f16", "chain_wgmma_bf16"],
          "sm_100a": ["gemm_tcgen05_f16", "gemm_tcgen05_bf16", "gemm_tcgen05_fp8",
                      "gemm_tcgen05_pair_f16", "gemm_tcgen05_pair_bf16", "gemm_tcgen05_pair_fp8",
                      "chain_tcgen05_f16", "chain_tcgen05_bf16", "fa4_f16", "fa4_bf16"]}
# height, stages, L2 strip, multiplies between copies. sm_86 and sm_89 have about 100 KB of shared memory per block, others more.
# tune.py searches for these.
PLANS = {"sm_80": (256, 3, 0, 4), "sm_86": (256, 2, 0, 2), "sm_89": (256, 2, 8, 2), "sm_90": (256, 3, 0, 4),
         "sm_100": (256, 3, 0, 4),
         "sm_90a": (128, 4, 2, 0), "sm_100a": (256, 3, 4, 0)}
# Each block of a pair stages half of b, which leaves room for a fourth stage.
PAIR_PLAN = (256, 4, 0, 0)


def plan_for(name, target):
    if name == "gemm_mma_i8" and target == "sm_86":
        return (256, 2, 4, 1)
    return PAIR_PLAN if "_pair_" in name else PLANS.get(target, [])


def compile_one(gen, out, name, target, plan, force=False):
    def run(*args, **kw):
        r = subprocess.run([str(a) for a in args], capture_output=True, **kw)
        if r.returncode:
            raise RuntimeError(f"{name} {target}: {Path(args[0]).name} failed\n{(r.stdout + r.stderr).decode()[:2000]}")
        return r.stdout + r.stderr

    base = out / f"{name}.{target}"
    path = lambda ext: base.with_name(base.name + ext)
    args = plan if re.match("gemm_(mma|wgmma|tcgen05)", name) else []
    mlir = run(gen, name, *args)
    sig = hashlib.sha256(mlir + f"|{target}|{' '.join(PASSES)}".encode()).hexdigest()
    sig_path = path(".sig")
    if not force and path(".cubin").exists() and path(".mlir").exists() and sig_path.exists():
        if sig_path.read_text().strip() == sig:
            return f"{name:22} {target:8} cached"
    path(".mlir").write_bytes(mlir)
    run("mlir-opt", path(".mlir"), *PASSES, "-o", path(".low"))
    run("mlir-translate", "--mlir-to-llvmir", path(".low"), "-o", path(".ll"))
    if "alloca" in path(".ll").read_text():
        raise RuntimeError(f"{name} {target}: a register was not promoted")
    run("llc", "-O3", "-mtriple=nvptx64-nvidia-cuda", f"-mcpu={target}", path(".ll"), "-o", path(".ptx"))
    # Warps are dealt over a core's four partitions, which hold 512 registers per lane each. CUDA refuses to
    # launch a block that needs more.
    block = int(re.search(rb"block=(\d+)", mlir)[1])
    fit = min(255, 512 // -(-block // 128) // 8 * 8)
    log = run("ptxas", "-v", f"-arch={target}", f"--maxrregcount={fit}", path(".ptx"), "-o", path(".cubin")).decode()
    # fa4 fills its registers with scores on purpose. A few per-tile constants spill, which costs nothing measurable.
    spilled = int(re.search(r"(\d+) bytes spill stores", log)[1])
    if spilled > (32 if name.startswith("fa4_") else 0):
        raise RuntimeError(f"{name} {target}: register spills\n{log}")
    notes = [line for line in log.splitlines() if re.search("warning|advisory|serializ|performance", line, re.I)]
    if notes:  # ptxas warns here when it has to serialize wgmma.
        raise RuntimeError(f"{name} {target}: " + "\n".join(notes[:5]))
    sig_path.write_text(sig + "\n")
    return f"{name:22} {target:8} {re.search(r'(\d+) registers', log)[1]:>3} registers"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", nargs="+", default=list(MATRIX), choices=list(MATRIX))
    p.add_argument("--kernels", nargs="+")
    p.add_argument("--plan", nargs=4, type=int, metavar=("HEIGHT", "STAGES", "STRIP", "GAP"), help="override the tensor-core plan")
    p.add_argument("--out", type=Path, default=ROOT / "build" / "kernels")
    p.add_argument("--force", action="store_true", help="recompile even when generated MLIR is unchanged")
    p.add_argument("--package", action="store_true", help="also zip the results and prepare the wheel")
    opts = p.parse_args()
    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    gen = out / ("generate.exe" if os.name == "nt" else "generate")
    subprocess.run(["blood", "build", "-o", gen], cwd=ROOT / "kernel", check=True)
    jobs = [(name, t) for t in opts.targets for name in MATRIX[t] if not opts.kernels or name in opts.kernels]
    failed = 0
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        futures = [pool.submit(compile_one, gen, out, n, t, opts.plan or plan_for(n, t), opts.force) for n, t in jobs]
        for f in futures:
            try:
                print(f.result(), flush=True)
            except RuntimeError as e:
                failed += 1
                print("FAIL", e, flush=True)
    print(f"Built {len(jobs) - failed}/{len(jobs)} kernels in {time.monotonic() - t0:.2f}s", flush=True)
    if opts.package and not failed:
        package = ROOT / "build" / "package"
        shutil.rmtree(package, ignore_errors=True)
        (package / "kernels").mkdir(parents=True)
        shutil.copy(ROOT / "corpuscle" / "gpu_test.py", package)
        for name, target in jobs:
            stem = f"{name}.{target}"
            shutil.copy(out / f"{stem}.cubin", package / "kernels")
            # The launcher reads only the first line, which holds the block and tile sizes.
            header = (out / f"{stem}.mlir").read_text().split("\n")[0] + "\n"
            (package / "kernels" / f"{stem}.mlir").write_text(header, newline="\n")
        with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(package.rglob("*.*")):
                z.write(path, path.relative_to(package))
        print("Packaged", out.with_suffix(".zip"))
    raise SystemExit(failed > 0)


if __name__ == "__main__":
    main()
