"""Measure Blood and Python CUDA dispatch on a single immutable vector-add cubin."""
import argparse
import ctypes as c
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

from bench import BUILD, ROOT, build, cuda_api

CUBIN = BUILD / "vector_add.cubin"
RUNTIME = BUILD / ("runtime.exe" if os.name == "nt" else "runtime")
CLOCK = time.perf_counter_ns
STARTUP = {
    "first_result_ms": "Parent starts worker through receipt of pass 1, including process startup, imports, "
                       "CUDA setup, allocations, uploads, zero-size check and first verified launch.",
    "cuInit_ms": "Worker cuInit only.",
    "context_ms": "Worker primary context retain and set current on device 0.",
    "module_load_ms": "Worker cuModuleLoad only, excluding function lookup.",
    "driver_setup_ms": "Worker cuInit through cuModuleGetFunction, including context and module load.",
}


def python_worker():
    import numpy as np

    header = (BUILD / "vector_add.mlir").read_text().splitlines()[0]
    threads, values = map(int, re.fullmatch(r"// threads=(\d+) values=(\d+)", header).groups())
    tile = threads * values
    cuda = cuda_api()
    driver = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")
    # Resolve symbols and marshal arguments once. No getattr or list building per launch.
    launch, sync = driver.cuLaunchKernel, driver.cuCtxSynchronize
    clock = CLOCK
    ctx, module, fn = c.c_void_p(), c.c_void_p(), c.c_void_p()
    with ExitStack() as stack:
        t0 = clock()
        cuda("cuInit", 0)
        t1 = clock()
        cuda("cuDevicePrimaryCtxRetain", c.byref(ctx), 0)
        stack.callback(cuda, "cuDevicePrimaryCtxRelease_v2", 0)
        cuda("cuCtxSetCurrent", ctx)
        t2 = clock()
        cuda("cuModuleLoad", c.byref(module), b"vector_add.cubin")
        t3 = clock()
        stack.callback(cuda, "cuModuleUnload", module)
        cuda("cuModuleGetFunction", c.byref(fn), module, b"vector_add")
        print("setup", clock() - t0)
        print("phases", t1-t0, t2-t1, t3-t2)
        print("frequency", 10**9)
        start, stop = c.c_void_p(), c.c_void_p()
        for ev in [start, stop]:
            cuda("cuEventCreate", c.byref(ev), 0)
            stack.callback(cuda, "cuEventDestroy_v2", ev)

        idx = np.arange(2**24 + tile, dtype=np.uint32)
        x = (idx % 251).astype(np.float32) * 0.5
        y = (idx % 127).astype(np.float32) - 64
        del idx
        result = np.empty_like(x)
        buffers = [c.c_void_p() for _ in range(3)]
        for p in buffers:
            cuda("cuMemAlloc_v2", c.byref(p), c.c_size_t(x.nbytes))
            stack.callback(cuda, "cuMemFree_v2", p)
        for p, host in zip(buffers, [x, y]):
            cuda("cuMemcpyHtoD_v2", p, c.c_void_p(host.ctypes.data), c.c_size_t(x.nbytes))

        length = c.c_int()
        params = (c.c_void_p * 4)(*(c.addressof(p) for p in [*buffers, length]))
        for n in [0, 1, tile-1, tile, tile+1, 123457, 2**20, 2**22, 2**24]:
            length.value = n
            args = (fn, c.c_uint((n+tile-1)//tile), c.c_uint(1), c.c_uint(1),
                    c.c_uint(threads), c.c_uint(1), c.c_uint(1), c.c_uint(0),
                    c.c_void_p(), c.cast(params, c.c_void_p), c.c_void_p())
            cuda("cuMemsetD32_v2", buffers[2], c.c_uint(0x7fc00000), c.c_size_t(n+tile))
            if n:
                cuda("cuLaunchKernel", *args)
            cuda("cuMemcpyDtoH_v2", c.c_void_p(result.ctypes.data), buffers[2], c.c_size_t((n+tile)*4))
            if not np.array_equal(result[:n], x[:n]+y[:n]) or not np.isnan(result[n:n+tile]).all():
                raise AssertionError(n)
            print("pass", n, flush=True)
            if n not in (tile, 2**20, 2**24):
                continue
            for _ in range(32):
                cuda("cuLaunchKernel", *args)
            cuda("cuCtxSynchronize")
            for count in (1, 32):
                launches = range(count)
                for _ in range(20):
                    t0 = clock()
                    for _i in launches:
                        if launch(*args):
                            raise RuntimeError("launch failed")
                    t1 = clock()
                    if sync():
                        raise RuntimeError("sync failed")
                    t2 = clock()
                    cuda("cuEventRecord", start, None)
                    for _i in launches:
                        if launch(*args):
                            raise RuntimeError("event batch failed")
                    cuda("cuEventRecord", stop, None)
                    cuda("cuEventSynchronize", stop)
                    ms = c.c_float()
                    cuda("cuEventElapsedTime", c.byref(ms), start, stop)
                    print("sample", n, count, t1-t0, t2-t0, ms.value)


def read_worker(label):
    cmd = [RUNTIME] if label == "blood" else [sys.executable, Path(__file__).resolve(), "--worker"]
    data = {"launcher": label, "checks": [], "samples": {}}
    lines = []
    t0 = CLOCK()
    with subprocess.Popen(cmd, cwd=BUILD, stdout=subprocess.PIPE, text=True) as worker:
        for line in worker.stdout:
            if line.strip() == "pass 1" and "first_result_ms" not in data:
                data["first_result_ms"] = (CLOCK() - t0) / 1e6
            lines.append(line)
    if worker.returncode:
        raise subprocess.CalledProcessError(worker.returncode, cmd)
    for line in lines:
        kind, *fields = line.split()
        if kind == "frequency":
            frequency = int(fields[0])
        elif kind == "setup":
            setup = int(fields[0])
        elif kind == "phases":
            phases = list(map(int, fields))
        elif kind == "pass":
            data["checks"].append(int(fields[0]))
        elif kind == "sample":
            n, count, enqueue, wall = map(int, fields[:4])
            row = [enqueue * 1e6 / frequency / count, wall * 1e6 / frequency / count,
                   float(fields[4]) * 1000 / count]
            data["samples"].setdefault(f"{n}/{count}", []).append(row)
    data["driver_setup_ms"] = setup * 1000 / frequency
    for key, ticks in zip(("cuInit_ms", "context_ms", "module_load_ms"), phases, strict=True):
        data[key] = ticks * 1000 / frequency
    if "first_result_ms" not in data or len(data["checks"]) != 9 or len(data["samples"]) != 6 or any(
            len(rows) != 20 for rows in data["samples"].values()):
        raise RuntimeError("incomplete worker results")
    return data


def startup_medians(runs):
    medians = {}
    for label in ("blood", "python"):
        workers = [r for r in runs if r["launcher"] == label]
        medians[label] = {k: round(statistics.median(r[k] for r in workers), 4) for k in STARTUP}
        print(label, "startup medians (ms)", medians[label])
    return medians


def summarize(runs):
    summary = {}
    for key in runs[0]["samples"]:
        summary[key] = {}
        for label in ("blood", "python"):
            samples = [row for r in runs if r["launcher"] == label for row in r["samples"][key]]
            metrics = []
            for col in zip(*samples):
                q = statistics.quantiles(col, n=4, method="inclusive")
                metrics.append([round(x, 4) for x in q])
            summary[key][label] = metrics
        print(key, "medians (enqueue, synchronized, event) us/launch",
              {k: [v[1] for v in vals] for k, vals in summary[key].items()})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rounds", type=int, default=4)
    opts = parser.parse_args()
    if opts.worker:
        return python_worker()
    if opts.rounds < 2 or opts.rounds % 2:
        parser.error("choose a positive even number of rounds")
    cuda = cuda_api()
    cuda("cuInit", 0)
    name, major, minor, driver = c.create_string_buffer(256), c.c_int(), c.c_int(), c.c_int()
    cuda("cuDeviceGetName", name, len(name), 0)
    cuda("cuDeviceComputeCapability", c.byref(major), c.byref(minor), 0)
    cuda("cuDriverGetVersion", c.byref(driver))
    target = f"sm_{major.value}{minor.value}"
    stages = build([target])
    shutil.copyfile(BUILD / f"{target}.cubin", CUBIN)
    digest = hashlib.sha256(CUBIN.read_bytes()).hexdigest()
    t0 = CLOCK()
    if os.name == "nt":
        subprocess.run(["cmd.exe", "/d", "/c", r".\build.cmd"], cwd=ROOT / "runtime", check=True)
    else:
        subprocess.run(["blood", "build", "--release", "-o", RUNTIME], cwd=ROOT / "runtime", check=True)
    native_build_ms = (CLOCK()-t0) / 1e6
    runs = []
    for i in range(opts.rounds):
        for label in (["blood", "python"] if i % 2 == 0 else ["python", "blood"]):
            print("Round", i+1, label, flush=True)
            data = read_worker(label)
            if runs and (data["checks"] != runs[0]["checks"] or
                         data["samples"].keys() != runs[0]["samples"].keys()):
                raise RuntimeError("launchers ran different workloads")
            if hashlib.sha256(CUBIN.read_bytes()).hexdigest() != digest:
                raise RuntimeError("cubin changed during benchmark")
            runs.append(data)
    report = dict(gpu=name.value.decode(), target=target, cuda_api=driver.value,
                  cubin_sha256=digest, kernel_build_ms=stages, native_build_and_checks_ms=native_build_ms,
                  python=sys.version, blood=subprocess.check_output(["blood", "--version"], text=True).strip(),
                  startup_definitions=STARTUP, startup_medians_ms=startup_medians(runs),
                  units="us per launch", columns=["enqueue", "synchronized", "event"],
                  key="elements/launches per batch", warmup=32, quartiles=summarize(runs), runs=runs)
    (BUILD / "launch.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
