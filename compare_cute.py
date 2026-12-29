"""Paired FP32 vector-add comparison. Both cubins use the same CUDA Driver API launcher."""
import ctypes as c
from contextlib import ExitStack, chdir
import json
import os
import re
import time
from statistics import median
import importlib.metadata
import numpy as np
from bench import BUILD, build, cuda_api
from cute_vector import compile_cute


def compare(cuda, stack, target):
    stages = build([target])
    if (BUILD / "vector_add.mlir").read_text().splitlines()[0] != "// threads=128 values=4":
        raise ValueError("Update the CuTe layout to match Blood before comparing")
    with chdir(BUILD):
        start = time.perf_counter()
        compiled = compile_cute()
        jit_ms = (time.perf_counter() - start) * 1000
    ptx = compiled.__ptx__
    (BUILD / "cute.ptx").write_text(ptx)
    (BUILD / "cute.cubin").write_bytes(compiled.__cubin__)
    entry = re.search(r"\.entry\s+(\w+)\((.*?)\)", ptx, re.S)
    if not entry or re.findall(r"\.param\s+\.([a-z0-9]+)", entry[2]) != ["u64"]*3 + ["u32"]:
        raise ValueError("Unexpected CuTe kernel ABI")

    functions = {}
    registers = {}
    for label, file, symbol in [("blood", target, "vector_add"), ("cute", "cute", entry[1])]:
        module, fn = c.c_void_p(), c.c_void_p()
        cuda("cuModuleLoad", c.byref(module), os.fsencode(BUILD / (file + ".cubin")))
        stack.callback(cuda, "cuModuleUnload", module)
        cuda("cuModuleGetFunction", c.byref(fn), module, symbol.encode())
        functions[label] = fn
        count = c.c_int()
        cuda("cuFuncGetAttribute", c.byref(count), 4, fn)  # CU_FUNC_ATTRIBUTE_NUM_REGS
        registers[label] = count.value

    sizes = [2**20, 2**22, 2**24]
    tests = [0, 1, 511, 512, 513, 123457] + sizes
    rng = np.random.default_rng(42)
    a, b = [rng.standard_normal(max(tests)+512, dtype=np.float32) for _ in range(2)]
    out = np.empty_like(a)
    buffers = [c.c_void_p() for _ in range(3)]
    for ptr in buffers:
        cuda("cuMemAlloc_v2", c.byref(ptr), c.c_size_t(a.nbytes))
        stack.callback(cuda, "cuMemFree_v2", ptr)
    for ptr, host in zip(buffers, (a, b)):
        cuda("cuMemcpyHtoD_v2", ptr, c.c_void_p(host.ctypes.data), c.c_size_t(a.nbytes))
    events = [c.c_void_p(), c.c_void_p()]
    for ev in events:
        cuda("cuEventCreate", c.byref(ev), 0)
        stack.callback(cuda, "cuEventDestroy_v2", ev)
    length = c.c_int()
    params = (c.c_void_p*4)(*(c.addressof(x) for x in [*buffers, length]))
    labels = list(functions)
    rows = []
    for n in tests:
        length.value = n
        args = ((n+511)//512, 1, 1, 128, 1, 1, 0, None, params, None)
        for label, fn in functions.items():
            cuda("cuMemsetD32_v2", buffers[2], c.c_uint(0x7fc00000), c.c_size_t(n+512))
            if n:
                cuda("cuLaunchKernel", fn, *args)
            cuda("cuMemcpyDtoH_v2", c.c_void_p(out.ctypes.data), buffers[2], c.c_size_t((n+512)*4))
            if not np.array_equal(out[:n], a[:n]+b[:n]) or not np.isnan(out[n:n+512]).all():
                raise AssertionError((label, n))
        if n not in sizes:
            continue
        for _ in range(30):
            for fn in functions.values():
                cuda("cuLaunchKernel", fn, *args)
        cuda("cuCtxSynchronize")
        samples = {label: [] for label in labels}
        for i in range(30):
            for label in (labels if i % 2 == 0 else labels[::-1]):
                fn = functions[label]
                cuda("cuEventRecord", events[0], None)
                for _ in range(50):
                    cuda("cuLaunchKernel", fn, *args)
                cuda("cuEventRecord", events[1], None)
                cuda("cuEventSynchronize", events[1])
                elapsed = c.c_float()
                cuda("cuEventElapsedTime", c.byref(elapsed), *events)
                samples[label].append(elapsed.value * 1000 / 50)
        med = {key: median(vals) for key, vals in samples.items()}
        gains = 100 * (1 - np.array(samples["blood"]) / np.array(samples["cute"]))
        q = np.percentile(gains, [25, 50, 75]).tolist()
        print(n, med, "paired Blood time savings % (p25, median, p75)", q)
        rows.append(dict(n=n, median_us=med, paired_savings_pct=q, batch_us=samples))
    return dict(tests=tests, registers=registers, timings=rows, blood_build_ms=stages,
                cute_compile_call_ms=jit_ms, warmup=30, batches=30, launches_per_batch=50,
                cute_version=importlib.metadata.version("nvidia-cutlass-dsl"))


def main():
    cuda = cuda_api()
    cuda("cuInit", 0)
    name, major, minor = c.create_string_buffer(256), c.c_int(), c.c_int()
    cuda("cuDeviceGetName", name, len(name), 0)
    cuda("cuDeviceComputeCapability", c.byref(major), c.byref(minor), 0)
    target = f"sm_{major.value}{minor.value}"
    with ExitStack() as stack:
        ctx = c.c_void_p()
        cuda("cuDevicePrimaryCtxRetain", c.byref(ctx), 0)
        stack.callback(cuda, "cuDevicePrimaryCtxRelease_v2", 0)
        cuda("cuCtxSetCurrent", ctx)
        report = compare(cuda, stack, target)
    report.update(gpu=name.value.decode(), target=target)
    print("Both passed all sizes.", report["registers"], "registers/thread")
    (BUILD / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
