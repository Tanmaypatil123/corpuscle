"""Build the Blood generator, lower its MLIR, test and time the resulting CUDA kernel."""
import argparse
import ctypes as c
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
GEN = BUILD / ("generate.exe" if os.name == "nt" else "generate")
TARGETS = ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"]


def build(targets):
    BUILD.mkdir(exist_ok=True)
    timings = {}

    def run(stage, *args, output=None):
        start = time.perf_counter()
        result = subprocess.run(args, cwd=ROOT / "kernel", check=True,
                                stdout=subprocess.PIPE if output else None)
        if output:
            output.write_bytes(result.stdout)
        timings[stage] = round((time.perf_counter() - start) * 1000, 3)

    src = BUILD / "vector_add.mlir"
    opt = BUILD / "checked.mlir"
    ir = BUILD / "vector_add.ll"
    run("blood_build", "blood", "build", "-o", GEN)
    run("blood_emit", GEN, output=src)
    run("mlir_opt", "mlir-opt", src, "--canonicalize", "--cse", "-o", opt)
    run("translate", "mlir-translate", "--mlir-to-llvmir", opt, "-o", ir)
    for target in targets:
        ptx = BUILD / (target + ".ptx")
        run(target + "_llc", "llc", "-O3", "-mtriple=nvptx64-nvidia-cuda",
            "-mcpu=" + target, ir, "-o", ptx)
        run(target + "_ptxas", "ptxas", "-arch=" + target, ptx,
            "-o", BUILD / (target + ".cubin"))
    print("Build stages (ms)", timings)
    return timings


def cuda_api():
    lib = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(lib, name)(*args)
        if status:
            msg = c.c_char_p()
            lib.cuGetErrorString(status, c.byref(msg))
            raise RuntimeError(f"{name} failed ({status}): {msg.value}")
    return call


def benchmark(cuda, resources, target, folder=BUILD):
    import numpy as np

    header = (folder / "vector_add.mlir").read_text().splitlines()[0]
    threads, values = map(int, re.fullmatch(r"// threads=(\d+) values=(\d+)", header).groups())
    tile = threads * values
    module, fn = c.c_void_p(), c.c_void_p()
    cuda("cuModuleLoad", c.byref(module), os.fsencode(folder / (target + ".cubin")))
    resources.callback(cuda, "cuModuleUnload", module)
    cuda("cuModuleGetFunction", c.byref(fn), module, b"vector_add")
    events = [c.c_void_p(), c.c_void_p()]
    for event in events:
        cuda("cuEventCreate", c.byref(event), 0)
        resources.callback(cuda, "cuEventDestroy_v2", event)

    sizes = [1 << 20, 1 << 22, 1 << 24]
    checks = sorted(set([0, 1, tile - 1, tile, tile + 1, 123457] + sizes))
    capacity = max(checks) + tile
    rng = np.random.default_rng(42)
    a, b = [rng.standard_normal(capacity, dtype=np.float32) for _ in range(2)]
    out = np.empty_like(a)
    ptrs = [c.c_void_p() for _ in range(3)]
    for ptr in ptrs:
        cuda("cuMemAlloc_v2", c.byref(ptr), c.c_size_t(a.nbytes))
        resources.callback(cuda, "cuMemFree_v2", ptr)
    for ptr, host in zip(ptrs, (a, b)):
        cuda("cuMemcpyHtoD_v2", ptr, c.c_void_p(host.ctypes.data), c.c_size_t(host.nbytes))

    length = c.c_int()
    params = (c.c_void_p * 4)(*(c.addressof(p) for p in [*ptrs, length]))
    rows = []
    for n in checks:
        length.value = n
        grid = (n + tile - 1) // tile
        args = (fn, grid, 1, 1, threads, 1, 1, 0, None, params, None)
        # A full guard tile catches any stores to out-of-range lanes.
        cuda("cuMemsetD32_v2", ptrs[2], c.c_uint(0x7fc00000), c.c_size_t(n + tile))
        if n:
            cuda("cuLaunchKernel", *args)
        cuda("cuMemcpyDtoH_v2", c.c_void_p(out.ctypes.data), ptrs[2], c.c_size_t((n + tile) * 4))
        if not np.array_equal(out[:n], a[:n] + b[:n]) or not np.isnan(out[n:n+tile]).all():
            raise AssertionError(f"incorrect result or guard at n={n}")
        print(f"PASS {n:,} elements")
        if n not in sizes:
            continue
        for _ in range(20):
            cuda("cuLaunchKernel", *args)
        cuda("cuCtxSynchronize")
        samples = []
        for _ in range(11):
            cuda("cuEventRecord", events[0], None)
            for _ in range(50):
                cuda("cuLaunchKernel", *args)
            cuda("cuEventRecord", events[1], None)
            cuda("cuEventSynchronize", events[1])
            elapsed = c.c_float()
            cuda("cuEventElapsedTime", c.byref(elapsed), *events)
            samples.append(elapsed.value * 1000 / 50)
        us = median(samples)
        gbps = 12 * n / (us * 1000)
        print(f"{n:,}: {us:.2f} us, {gbps:.1f} GB/s effective")
        rows.append(dict(n=n, median_us=us, effective_GB_s=gbps, batch_means_us=samples))
    return dict(threads=threads, values=values, tested_sizes=checks, timings=rows)


def device():
    cuda = cuda_api()
    cuda("cuInit", 0)
    name = c.create_string_buffer(256)
    major, minor, driver = c.c_int(), c.c_int(), c.c_int()
    cuda("cuDeviceGetName", name, len(name), 0)
    cuda("cuDeviceComputeCapability", c.byref(major), c.byref(minor), 0)
    cuda("cuDriverGetVersion", c.byref(driver))
    target = f"sm_{major.value}{minor.value}"
    print(name.value.decode(), target)
    return cuda, dict(gpu=name.value.decode(), target=target, cuda_driver_api=driver.value)


def run(cuda, info, folder, stages):
    with ExitStack() as resources:
        ctx = c.c_void_p()
        cuda("cuDevicePrimaryCtxRetain", c.byref(ctx), 0)
        resources.callback(cuda, "cuDevicePrimaryCtxRelease_v2", 0)
        cuda("cuCtxSetCurrent", ctx)
        report = benchmark(cuda, resources, info["target"], folder)
    report.update(**info, build_ms=stages, warmup=20, launches_per_batch=50, seed=42)
    return report


def remote(header, cubins, stages):
    from tempfile import TemporaryDirectory

    cuda, info = device()
    target = info["target"]
    if target not in cubins:
        raise RuntimeError(f"No cubin for {info['gpu']} ({target}), built {sorted(cubins)}")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "vector_add.mlir").write_bytes(header)
        (folder / (target + ".cubin")).write_bytes(cubins[target])
        return run(cuda, info, folder, stages)


def run_modal(gpus):
    import modal

    stages = build(TARGETS)
    header = (BUILD / "vector_add.mlir").read_bytes().splitlines()[0] + b"\n"
    cubins = {t: (BUILD / (t + ".cubin")).read_bytes() for t in TARGETS}
    app = modal.App("corpuscle-vector-add")
    image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.5")
    worker = app.function(image=image, timeout=300, max_containers=1)(remote)
    calls, results = {}, {}
    with modal.enable_output(), app.run():
        for gpu in dict.fromkeys(gpus):
            try:
                calls[gpu] = worker.with_options(gpu=gpu).spawn(header, cubins, stages)
            except Exception as e:
                results[gpu] = {"error": repr(e)}
        for gpu, call in calls.items():
            try:
                results[gpu] = call.get()
            except Exception as e:
                results[gpu] = {"error": repr(e)}
    (BUILD / "modal_results.json").write_text(json.dumps(results, indent=2) + "\n")
    failed = [gpu for gpu in results if "error" in results[gpu]]
    for gpu in failed:
        print(gpu, "FAILED", results[gpu]["error"])
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-targets", action="store_true", help="also cross-compile the GPU matrix")
    parser.add_argument("--compile-only", action="store_true", help="build the matrix without a GPU")
    parser.add_argument("--modal", nargs="+", metavar="GPU",
                        help="run on billed Modal GPUs and write build/modal_results.json")
    args = parser.parse_args()
    if args.compile_only:
        if args.modal:
            parser.error("--compile-only cannot be combined with --modal")
        build(TARGETS)
        return
    if args.modal:
        return run_modal(args.modal)
    cuda, info = device()
    target = info["target"]
    targets = sorted(set(TARGETS + [target])) if args.all_targets else [target]
    report = run(cuda, info, BUILD, build(targets))
    (BUILD / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
