"""Check and time compiled corpuscle kernels. Runs anywhere with a CUDA driver and NumPy."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import re
import time
from statistics import median

import numpy as np

GUARD = 0x5A


def driver():
    return c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")


class Cuda:
    def __init__(self, device=0):
        self.lib = driver()
        self("cuInit", 0)
        ctx, name, major, minor = c.c_void_p(), c.create_string_buffer(256), c.c_int(), c.c_int()
        self("cuDeviceGetName", name, 256, device)
        self("cuDeviceComputeCapability", c.byref(major), c.byref(minor), device)
        self("cuDevicePrimaryCtxRetain", c.byref(ctx), device)
        self("cuCtxSetCurrent", ctx)
        self.device, self.ctx = device, ctx
        self.name, self.sm = name.value.decode(), major.value * 10 + minor.value
        self.events = [c.c_void_p(), c.c_void_p()]
        for e in self.events:
            self("cuEventCreate", c.byref(e), 0)

    def __call__(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            msg = c.c_char_p()
            self.lib.cuGetErrorString(status, c.byref(msg))
            raise RuntimeError(f"{name} failed ({status}): {msg.value}")

    def upload(self, array):
        raw = np.ascontiguousarray(array)
        p = c.c_void_p()
        self("cuMemAlloc_v2", c.byref(p), c.c_size_t(max(raw.nbytes, 16)))
        try:
            if raw.nbytes:
                self("cuMemcpyHtoD_v2", p, c.c_void_p(raw.ctypes.data), c.c_size_t(raw.nbytes))
        except BaseException:
            self.lib.cuMemFree_v2(p)
            raise
        return p

    def download(self, p, like):
        out = np.empty_like(like)
        self("cuMemcpyDtoH_v2", c.c_void_p(out.ctypes.data), p, c.c_size_t(out.nbytes))
        return out

    def finish(self, seconds=20):
        """Wait for the GPU, but not forever. A deadlocked kernel can only be cleared by ending the process."""
        self("cuEventRecord", self.events[1], None)
        deadline = time.monotonic() + seconds
        while (status := self.lib.cuEventQuery(self.events[1])) == 600:  # CUDA_ERROR_NOT_READY
            if time.monotonic() > deadline:
                print("GPU HUNG: a kernel did not finish", flush=True)
                os._exit(3)
            time.sleep(0.0005)
        if status:
            self("cuCtxSynchronize")

    def filled(self, size):
        """Allocate size bytes of guard pattern, or return None when they do not fit."""
        free, total, p = c.c_size_t(), c.c_size_t(), c.c_void_p()
        self("cuMemGetInfo_v2", c.byref(free), c.byref(total))
        if free.value < size + 2**29:
            return None
        self("cuMemAlloc_v2", c.byref(p), c.c_size_t(size))
        self("cuMemsetD8_v2", p, c.c_ubyte(GUARD), c.c_size_t(size))
        return p

    def tensor_map(self, p, kind, rows, cols, pitch, box_rows):
        """Encode a TMA view of a pitched matrix: boxes of box_rows x 128 bytes, 128-byte swizzle, zero fill outside."""
        raw = (c.c_uint64 * 24)()
        aligned = (c.addressof(raw) + 63) // 64 * 64
        # TMA copies E4M3 as CU_TENSOR_MAP_DATA_TYPE_UINT8.
        size = 1 if kind == "fp8" else 2
        self("cuTensorMapEncodeTiled", c.c_void_p(aligned), {"fp8": 0, "f16": 6, "bf16": 9}[kind], 2, p,
             (c.c_uint64 * 2)(cols, rows), (c.c_uint64 * 1)(pitch * size), (c.c_uint32 * 2)(128 // size, box_rows),
             (c.c_uint32 * 2)(1, 1), 0, 3, 3, 0)
        return self.upload(np.frombuffer(c.string_at(aligned, 128), np.uint8))

    def head_map(self, p, kind, batch, heads, rows, pitches):
        """A TMA view of (batch, heads, rows, 128) in boxes of 128 rows x 64. pitches are the row, head and batch strides."""
        raw = (c.c_uint64 * 24)()
        aligned = (c.addressof(raw) + 63) // 64 * 64
        self("cuTensorMapEncodeTiled", c.c_void_p(aligned), {"f16": 6, "bf16": 9}[kind], 4, p,
             (c.c_uint64 * 4)(128, rows, heads, batch), (c.c_uint64 * 3)(*[x * 2 for x in pitches]),
             (c.c_uint32 * 4)(64, 128, 1, 1), (c.c_uint32 * 4)(1, 1, 1, 1), 0, 3, 3, 0)
        return self.upload(np.frombuffer(c.string_at(aligned, 128), np.uint8))

    def free(self, *ptrs):
        for p in ptrs:
            self("cuMemFree_v2", p)


class Kernel:
    def __init__(self, cuda, folder, name, target):
        head = (folder / f"{name}.{target}.mlir").read_text().splitlines()[0]
        self.block, self.smem, self.tile_m, self.tile_n, self.cluster = map(int, re.fullmatch(r"// kernel=\w+ block=(\d+) smem=(\d+) tile=(\d+)x(\d+) cluster=(\d+)", head).groups())
        self.tma = "wgmma" in name or "tcgen05" in name
        self.cuda, self.module, self.fn = cuda, c.c_void_p(), c.c_void_p()
        cuda("cuModuleLoad", c.byref(self.module), os.fsencode(folder / f"{name}.{target}.cubin"))
        cuda("cuModuleGetFunction", c.byref(self.fn), self.module, name.encode())
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES lifts the 48 KB default.
        cuda("cuFuncSetAttribute", self.fn, 8, self.smem)

    def launch(self, grid, *args):
        values = [a if isinstance(a, c._SimpleCData) else (c.c_float(a) if isinstance(a, float) else c.c_int(a)) for a in args]
        params = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))
        self.cuda("cuLaunchKernel", self.fn, *(*grid, 1)[:3], self.block, 1, 1, self.smem, None, params, None)

    def time_us(self, grid, *args, warmup=5, trials=15, batch=5):
        for _ in range(warmup):
            self.launch(grid, *args)
        out = []
        for _ in range(trials):
            self.cuda("cuEventRecord", self.cuda.events[0], None)
            for _ in range(batch):
                self.launch(grid, *args)
            self.cuda("cuEventRecord", self.cuda.events[1], None)
            self.cuda("cuEventSynchronize", self.cuda.events[1])
            ms = c.c_float()
            self.cuda("cuEventElapsedTime", c.byref(ms), *self.cuda.events)
            out.append(ms.value * 1000 / batch)
        return median(out)


def up(x, n):
    return (x + n - 1) // n


def encode(x, kind):
    if kind == "fp8":
        # E4M3 satfinite. Round in units of the last bit, fixed at 2^-9 for subnormals.
        mag = np.minimum(np.abs(np.asarray(x, dtype=np.float64)), 448)
        exponent = np.frexp(np.maximum(mag, 2**-6))[1] - 1
        units = np.rint(np.ldexp(mag, 3 - exponent))
        bits = np.where(np.isnan(mag), 127, (exponent + 6) * 8 + units)
        return bits.astype(np.uint8) | (np.signbit(x).astype(np.uint8) << 7)
    if kind == "bf16":  # Round to nearest, ties to even.
        u = x.astype(np.float32).view(np.uint32)
        return ((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)
    return x.astype(np.float16 if kind == "f16" else np.float32)


def decode(x, kind):
    if kind == "fp8":
        exponent = ((x >> 3) & 15).astype(np.int32)
        mantissa = (x & 7) + 8 * (exponent != 0)
        mag = np.ldexp(mantissa.astype(np.float32), np.maximum(exponent, 1) - 10)
        mag = np.where((x & 127) == 127, np.float32(np.nan), mag)
        return np.where(x & 128, -mag, mag)
    return (x.astype(np.uint32) << 16).view(np.float32) if kind == "bf16" else x.astype(np.float32)


def test_e4m3():
    codes = np.arange(256, dtype=np.uint8)
    values = decode(codes, "fp8")
    np.testing.assert_array_equal(encode(values, "fp8"), codes)
    np.testing.assert_array_equal(values[[1, 7, 8, 56, 126, 127, 184]], [2**-9, 7 * 2**-9, 2**-6, 1, 448, np.nan, -1])
    # Every midpoint rounds to the even code, including across exponent boundaries.
    mid = (values[:126] + values[1:127]) / 2
    np.testing.assert_array_equal(encode(mid, "fp8"), codes[:126] + (codes[:126] & 1))
    np.testing.assert_array_equal(encode(np.array([-0., -500, np.inf, -np.inf]), "fp8"), [128, 254, 126, 254])


def gemm_output(kind):
    return "bf16" if kind == "fp8" else kind


def pitched(x, pitch, kind):
    """Poison the padding between rows."""
    if kind == "i8":
        full = np.full((x.shape[0], pitch), -91, np.int8)
        full[:, :x.shape[1]] = x
        return full
    full = np.full((x.shape[0], pitch), np.nan, np.float32)
    full[:, :x.shape[1]] = x
    return encode(full, kind)


def shifted(p, size):
    return c.c_void_p(p.value + size)


def guarded(rows, pitch, dtype):
    x = np.empty((rows + 3, pitch), dtype)
    x.view(np.uint8)[:] = GUARD
    return x


def check(out, want, label):
    want = np.ascontiguousarray(want)
    rows, cols = want.shape
    if not np.array_equal(out[:rows, :cols].view(np.uint8), want.view(np.uint8)):
        bad = np.argwhere(out[:rows, :cols] != want)
        raise AssertionError(f"{label}: {len(bad)} wrong of {want.size}, first {bad[:3].tolist()}")
    check_guards(out, rows, cols, label)


def check_guards(out, rows, cols, label):
    if (out[:rows, cols:].copy().view(np.uint8) != GUARD).any() or (out[rows:].copy().view(np.uint8) != GUARD).any():
        raise AssertionError(f"{label}: wrote outside the output")


def test_transpose(cuda, kernel):
    rng = np.random.default_rng(7)
    for rows, cols in [(1, 1), (1, 77), (32, 32), (33, 31), (257, 100), (1024, 2048)]:
        x = rng.integers(0, 2**32, (rows, cols), dtype=np.uint32)
        out = guarded(cols, rows, np.uint32)
        a, b = cuda.upload(x), cuda.upload(out)
        kernel.launch((up(cols, 32), up(rows, 32)), a, b, rows, cols)
        check(cuda.download(b, out), x.T, f"transpose {rows}x{cols}")
        cuda.free(a, b)
    a, b = [cuda.upload(np.zeros((8192, 8192), np.float32)) for _ in range(2)]
    us = kernel.time_us((256, 256), a, b, 8192, 8192)
    cuda.free(a, b)
    return dict(cases=6, large=large_transpose(cuda, kernel), size="8192x8192", us=us, GB_s=2 * 8192 * 8192 * 4 / us / 1000)


def large_transpose(cuda, kernel):
    """Element offsets past 2^31. Needs 17 GB, so small GPUs skip it."""
    rows, cols = 65536, 32769
    size = rows * cols * 4
    a = cuda.filled(size)
    b = cuda.filled(size) if a else None
    if not b:
        cuda.free(*[p for p in (a,) if p])
        return "skipped: memory"
    cuda("cuMemsetD32_v2", a, c.c_uint(0x12345678), c.c_size_t(rows * cols))
    kernel.launch((up(cols, 32), up(rows, 32)), a, b, rows, cols)
    last = cuda.download(shifted(b, (cols - 1) * rows * 4), np.empty((1, rows), np.uint32))
    cuda.free(a, b)
    check(last, np.full((1, rows), 0x12345678, np.uint32), "large transpose")
    return "pass"


def i8_matrices(rng, m, n, k):
    return [rng.integers(-128, 128, shape, dtype=np.int8) for shape in ((m, k), (k, n))]


def slices(rows, cols, kernel, grid_rows=65535):
    """Yield (first row, row count, grid). CUDA allows 65535 blocks in y, so tall matrices take several launches."""
    for row in range(0, rows, grid_rows * kernel.tile_m):
        count = min(rows - row, grid_rows * kernel.tile_m)
        yield row, count, (up(cols, kernel.tile_n) * kernel.cluster, up(count, kernel.tile_m))


class Gemm:
    """Launch c = a @ b through whichever interface the kernel has. FP8 takes prepacked b (n x k) and writes BF16."""

    def __init__(self, cuda, kernel, kind, m, n, k, lda, ldb, ldc, a, b, out, grid_rows=65535):
        self.cuda, self.kernel, self.out, self.owned, self.calls = cuda, kernel, out, [], []
        try:
            self.prepare(kind, m, n, k, lda, ldb, ldc, a, b, out, grid_rows)
        except BaseException:
            self.close()
            raise

    def prepare(self, kind, m, n, k, lda, ldb, ldc, a, b, out, grid_rows):
        cuda, kernel = self.cuda, self.kernel
        pa, pb, self.pc = [x if isinstance(x, c.c_void_p) else self.own(cuda.upload(x)) for x in (a, b, out)]
        if 0 in (m, n):
            return
        size = {"i8": 1, "fp8": 1, "f32": 4}.get(kind, 2)
        out_size = 4 if kind in ("i8", "f32") else 2
        # A TMA view cannot be empty. With k = 0 the kernel never reads it.
        dims = (n, max(k, 1)) if kind == "fp8" else (max(k, 1), n)
        map_b = self.own(cuda.tensor_map(pb, kind, *dims, ldb, 64)) if kernel.tma else None
        for row, rows, grid in slices(m, n, kernel, grid_rows):
            a_row, c_row = shifted(pa, row * lda * size), shifted(self.pc, row * ldc * out_size)
            if kernel.tma:
                map_a = self.own(cuda.tensor_map(a_row, kind, rows, max(k, 1), lda, 128))
                self.calls.append((grid, map_a, map_b, c_row, rows, n, k, ldc))
            else:
                self.calls.append((grid, a_row, pb, c_row, rows, n, k, lda, ldb, ldc))

    def own(self, p):
        self.owned.append(p)
        return p

    def launch(self):
        for call in self.calls:
            self.kernel.launch(*call)

    def result(self):
        self.launch()
        self.cuda.finish()
        return self.cuda.download(self.pc, self.out)

    def close(self):
        self.cuda.free(*self.owned)


def multiply(cuda, kernel, kind, a, b, pad=5, **opts):
    """Run one case with poisoned inputs and a guarded output. An odd pad leaves output rows unaligned."""
    (m, k), n = a.shape, b.shape[1]
    if kind == "fp8":
        b = b.T
    word = 16 if kind in ("i8", "fp8") else 8
    lda, ldb, ldc = up(k, word) * word + word, up(b.shape[1], word) * word + 2 * word, n + pad
    out = guarded(m, ldc, np.int32 if kind == "i8" else encode(np.zeros(1), gemm_output(kind)).dtype)
    g = Gemm(cuda, kernel, kind, m, n, k, lda, ldb, ldc, pitched(a, lda, kind), pitched(b, ldb, kind), out, **opts)
    try:
        return g.result()
    finally:
        g.close()


def small_ints(rng, kind, m, n, k):
    """Integer operands whose product is exact in the output type, so any difference is a bug."""
    hi = 4 if kind == "f32" else 2
    a, b = rng.integers(-hi, hi, (m, k), endpoint=True), rng.integers(-hi, hi, (k, n), endpoint=True)
    limit = {"f32": 2**24, "f16": 2048, "bf16": 256}[kind]
    if k > 1000 or abs(a @ b).max() > limit:
        a = a * (rng.random(a.shape) < (160 / k if k > 1000 else 0.1))
    assert abs(a @ b).max() <= limit
    return a, b


def large_gemm(cuda, kernel, kind):
    """Element offsets past 2^31 in c, then in a. Only the rows beyond the limit are checked."""
    m, n, k, pitch, first = 32777, 8, 8, 65536, 32760
    a, b = small_ints(np.random.default_rng(5), gemm_output(kind), m, n, k)
    want = encode(a @ b, gemm_output(kind))
    ldb = 32 if kind == "fp8" else 24
    pb = pitched(b.T if kind == "fp8" else b, ldb, kind)
    row = pitch * want.itemsize
    big = cuda.filled(m * row)
    if not big:
        return "skipped: memory"
    tail = shifted(big, first * row)
    try:
        g = Gemm(cuda, kernel, kind, m, n, k, 16, ldb, pitch, pitched(a, 16, kind), pb, big)
        g.launch()
        got = cuda.download(tail, np.empty((m - first, pitch), want.dtype))
        g.close()
        check(got, want[first:], f"gemm {kind} large c")
        rows = pitched(a[first:], pitch, kind)
        tail = shifted(big, first * rows.strides[0])
        cuda("cuMemcpyHtoD_v2", tail, c.c_void_p(rows.ctypes.data), c.c_size_t(rows.nbytes))
        g = Gemm(cuda, kernel, kind, m, n, k, pitch, ldb, n + 5, big, pb, guarded(m, n + 5, want.dtype))
        got = g.result()
        g.close()
        check(got[first:], want[first:], f"gemm {kind} large a")
    finally:
        cuda.free(big)
    return "pass"


def wide_pitch(cuda, kernel, kind):
    """Rows spaced to cross 2^31 elements, first in a and then in b."""
    size = {"fp8": 1, "f32": 4}.get(kind, 2)
    row, rows, other = 2**28 // size, 33, 8
    big = cuda.filled(rows * row * size)
    if not big:
        return "skipped: memory"
    try:
        b_shape = (other, rows, other) if kind == "fp8" else (other, other, rows)
        for name, m, n, k in (("a", rows, other, other), ("b", *b_shape)):
            a, b = small_ints(np.random.default_rng(6), gemm_output(kind), m, n, k)
            want = encode(a @ b, gemm_output(kind))
            if kind == "fp8":
                b = b.T
            far = encode(a if name == "a" else b, kind)
            for i in range(rows):
                line = np.ascontiguousarray(far[i])
                cuda("cuMemcpyHtoD_v2", shifted(big, i * row * size), c.c_void_p(line.ctypes.data), c.c_size_t(line.nbytes))
            if kind == "fp8":
                lda, ldb = (row, 32) if name == "a" else (16, row)
            else:
                lda, ldb = (row, 24) if name == "a" else (up(k, 8) * 8, row)
            pa, pb = (big, pitched(b, ldb, kind)) if name == "a" else (pitched(a, lda, kind), big)
            g = Gemm(cuda, kernel, kind, m, n, k, lda, ldb, n + 5, pa, pb, guarded(m, n + 5, want.dtype))
            got = g.result()
            g.close()
            check(got, want, f"gemm {kind} wide pitch {name}")
    finally:
        cuda.free(big)
    return "pass"


# Empty k, many trips around the staging ring, several launches and aligned output rows.
GEMM_SHAPES = [(1, 1, 1), (16, 16, 16), (17, 5, 9), (128, 128, 64), (129, 127, 65), (64, 300, 200),
               (300, 200, 513), (130, 257, 0), (129, 257, 8193), (1100, 40, 70), (600, 584, 130)]


def test_gemm(cuda, kernel, kind, bench):
    rng = np.random.default_rng(11)
    output = gemm_output(kind)
    shapes = GEMM_SHAPES
    if kind == "fp8":
        test_e4m3()
        shapes = shapes + [(256, 256, 128), (513, 257, 129)]
    failures = []

    def case(label, test):
        try:
            return test()
        except AssertionError as e:
            failures.append(str(e))

    for m, n, k in shapes:
        a, b = small_ints(rng, output, m, n, k)
        opts = {1100: dict(grid_rows=2), 600: dict(pad=8)}.get(m, {})
        label = f"gemm {kind} {m}x{n}x{k}"
        case(label, lambda: check(multiply(cuda, kernel, kind, a, b, **opts), encode(a @ b, output), label))
    # With k = 1 every product is exact in FP32, or rounded once for FP32, so rounding is checked bit for bit.
    a, b = [decode(encode(rng.uniform(1, 2, shape) * rng.choice([-1, 1], shape), kind), kind) for shape in ((150, 1), (1, 270))]
    case("rounding", lambda: check(multiply(cuda, kernel, kind, a, b), encode(a * b, output), f"gemm {kind} rounding"))
    if kind == "fp8":
        # 257 and 259 round in opposite directions at the BF16 store.
        a = np.ones((1, 259))
        b = np.ones((259, 2))
        b[-2:, 0] = 0
        case("ties", lambda: check(multiply(cuda, kernel, kind, a, b), encode(a @ b, output), "gemm fp8 ties"))
    # Random reals against a float64 reference.
    m = n = k = 512
    a, b = [decode(encode(x, kind), kind) for x in rng.standard_normal((2, m, k), dtype=np.float32)]
    out = multiply(cuda, kernel, kind, a, b)
    case("guards", lambda: check_guards(out, m, n, f"gemm {kind} random"))
    # Elementwise FP32 accumulation bound plus one rounding to the output type. Unwritten guards fail it.
    ref = a.astype(np.float64) @ b.astype(np.float64)
    err = float((np.abs(decode(out[:m, :n], output) - ref) / (np.abs(a).astype(np.float64) @ np.abs(b))).max())
    limit = (k + 1) * 2**-24 + {"f32": 0, "f16": 2**-11, "bf16": 2**-8}[output]
    if not err <= limit:
        failures.append(f"gemm {kind} scaled error {err} over {limit}")
    large = case("large", lambda: large_gemm(cuda, kernel, kind))
    wide = case("wide", lambda: wide_pitch(cuda, kernel, kind))
    if failures:
        raise AssertionError("; ".join(failures))
    s = bench
    zero = np.zeros((s, s), encode(np.zeros(1), kind).dtype)
    result = np.zeros((s, s), np.uint16) if kind == "fp8" else zero
    g = Gemm(cuda, kernel, kind, s, s, s, s, s, s, zero, zero, result)
    us = kernel.time_us(*g.calls[0])
    g.close()
    return dict(cases=len(shapes) + 2 + int(kind == "fp8"), large=large, wide=wide, scaled_error=err, size=f"{s}^3", us=us, TFLOPs=2 * s**3 / us / 1e6)


def large_i8(cuda, kernel, which, rows, pitch):
    """Cross 2^31 elements in a copy pass or in a single stride. Only allocate through the last row."""
    m, n, k = (rows, 7, 8) if which != "b" else (8, 7, rows)
    size = 4 if which == "c" else 1
    big = cuda.filled(((rows - 1) * pitch + 32) * size)
    if not big:
        return "skipped: memory"
    try:
        rng = np.random.default_rng(6)
        a, b = i8_matrices(rng, m, n, k)
        want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.int32)
        lda = pitch if which == "a" else up(k, 16) * 16 + 16
        ldb = pitch if which == "b" else 32
        ldc = pitch if which == "c" else n + 5
        if which != "c":
            for i, line in enumerate(a if which == "a" else b):
                cuda("cuMemcpyHtoD_v2", shifted(big, i * pitch), c.c_void_p(line.ctypes.data), c.c_size_t(line.nbytes))
        pa = big if which == "a" else pitched(a, lda, "i8")
        pb = big if which == "b" else pitched(b, ldb, "i8")
        out = big if which == "c" else guarded(m, ldc, np.int32)
        g = Gemm(cuda, kernel, "i8", m, n, k, lda, ldb, ldc, pa, pb, out)
        try:
            if which == "c":
                g.launch()
                got = np.stack([cuda.download(shifted(big, i * pitch * size), np.empty(32, np.int32)) for i in range(m)])
            else:
                got = g.result()
            check(got, want, f"gemm i8 {which} pitch {pitch}")
        finally:
            g.close()
    finally:
        cuda.free(big)
    return "pass"


def test_i8(cuda, kernel, bench):
    rng = np.random.default_rng(11)
    shapes = GEMM_SHAPES + [(256, 128, 128), (257, 129, 129), (2, 2, 131073)]
    for m, n, k in shapes:
        a, b = i8_matrices(rng, m, n, k)
        if k == 1:
            a[0, 0] = b[0, 0] = -128
        if k == 131073:
            # A partial sum reaches 2^31 before the last term brings it back into range.
            a[0] = -128
            b[:, 0], b[:, 1] = -128, 127
            a[0, -1] = 1
        opts = {1100: dict(grid_rows=2), 600: dict(pad=8)}.get(m, {})
        want = a.astype(np.int64) @ b.astype(np.int64)
        got = multiply(cuda, kernel, "i8", a, b, **opts)
        check(got, want.astype(np.int32), f"gemm i8 {m}x{n}x{k}")
    large = {x: large_i8(cuda, kernel, x, 257, 2**23 + 16) for x in "abc"}
    jumps = {x: large_i8(cuda, kernel, x, 33, 2**26 + 16) for x in "ab"}
    wide = {x: large_i8(cuda, kernel, x, 2, 2**31 + 16) for x in "abc"}
    s = bench
    a, b = i8_matrices(rng, s, s, s)
    g = Gemm(cuda, kernel, "i8", s, s, s, s, s, s, a, b, np.zeros((s, s), np.int32))
    try:
        us = kernel.time_us(*g.calls[0])
        # Sample the timed product across block boundaries.
        rows = [0, s // 2, s - 1]
        want = a[rows].astype(np.int64) @ b[:, ::127].astype(np.int64)
        for i, row in enumerate(rows):
            got = cuda.download(shifted(g.pc, row * s * 4), np.empty(s, np.int32))
            np.testing.assert_array_equal(got[::127], want[i])
    finally:
        g.close()
    return dict(cases=len(shapes), large=large, jumps=jumps, wide=wide, size=f"{s}^3", us=us, TOPS=2 * s**3 / us / 1e6)


def test_softmax(cuda, kernel):
    rng = np.random.default_rng(3)
    worst = 0
    shapes = [(1, 1), (3, 31), (8, 32), (9, 33), (70, 1000), (16, 1024), (16, 2048), (9, 4097)]
    for m, n in shapes:
        x = (rng.standard_normal((m, n)) * 10).astype(np.float32)
        x[rng.random((m, n)) < 0.2] = -np.inf  # Masked scores must come out as exactly zero.
        x[:, 0] = 1
        x[m // 2] = x[m // 2] if m == 1 else -np.inf  # One row with everything masked gives zeros.
        padded = np.full((m, n + 3), np.nan, np.float32)
        padded[:, :n] = x
        out = guarded(m, n + 5, np.float32)
        a, b = cuda.upload(padded), cuda.upload(out)
        kernel.launch((1, up(m, 8)), a, b, m, n, n + 3, n + 5)
        got = cuda.download(b, out)
        cuda.free(a, b)
        check_guards(got, m, n, f"softmax {m}x{n}")
        peak = x.max(1, keepdims=True)
        e = np.exp(x.astype(np.float64) - np.where(np.isinf(peak), 0, peak))
        want, have = e / np.maximum(e.sum(1, keepdims=True), 1e-300), got[:m, :n]
        if not np.array_equal(have == 0, want < 2**-126):
            raise AssertionError(f"softmax {m}x{n}: zeros in the wrong places")
        some = want >= 2**-126
        worst = max(worst, float((np.abs(have - want)[some] / want[some]).max()))
    if not worst < 1e-5:
        raise AssertionError(f"softmax relative error {worst}")
    # Benchmark both the shared-memory fast path (n=1024) and the online 2-pass path (n=4096).
    a, b = [cuda.upload(np.zeros((4096, 1024), np.float32)) for _ in range(2)]
    us = kernel.time_us((1, up(4096, 8)), a, b, 4096, 1024, 1024, 1024)
    cuda.free(a, b)
    return dict(cases=len(shapes), relative_error=worst, size="4096x1024", us=us, GB_s=2 * 4096 * 1024 * 4 / us / 1000)


def test_rmsnorm(cuda, kernel):
    rng, eps, worst = np.random.default_rng(23), 1e-5, 0.0
    shapes = [(1, 1), (3, 31), (8, 32), (9, 33), (64, 512), (32, 4096), (17, 4099)]
    for m, n in shapes:
        x = rng.standard_normal((m, n)).astype(np.float32)
        w = rng.standard_normal((n,)).astype(np.float32)
        for pad in (0, 3):
            ldx = n + pad
            ldy = n + (5 if pad else 0)
            padded = np.full((m, ldx), np.nan, np.float32)
            padded[:, :n] = x
            out = guarded(m, ldy, np.float32)
            px, pw, py = cuda.upload(padded), cuda.upload(w), cuda.upload(out)
            kernel.launch((1, m), px, pw, py, m, n, ldx, ldy, eps)
            got = cuda.download(py, out)
            cuda.free(px, pw, py)
            check_guards(got, m, n, f"rmsnorm {m}x{n} pad={pad}")
            x64, w64 = x.astype(np.float64), w.astype(np.float64)
            want = x64 / np.sqrt((x64 * x64).mean(1, keepdims=True) + eps) * w64
            err = float(np.abs(got[:m, :n] - want).max() / max(1.0, float(np.abs(want).max())))
            worst = max(worst, err)
            if not err < 1e-5:
                raise AssertionError(f"rmsnorm {m}x{n}: error {err}")
    a, w, b = cuda.upload(np.ones((4096, 4096), np.float32)), cuda.upload(np.ones(4096, np.float32)), cuda.upload(np.zeros((4096, 4096), np.float32))
    us = kernel.time_us((1, 4096), a, w, b, 4096, 4096, 4096, 4096, eps)
    cuda.free(a, w, b)
    return dict(cases=2 * len(shapes), max_error=worst, size="4096x4096", us=us, GB_s=(2 * 4096 * 4096 + 4096) * 4 / us / 1000)


def test_layernorm(cuda, kernel):
    rng, eps, worst = np.random.default_rng(29), 1e-5, 0.0
    shapes = [(1, 1), (3, 31), (8, 32), (9, 33), (64, 512), (16, 4096), (8, 5000)]
    for m, n in shapes:
        x = (rng.standard_normal((m, n)) + 100.0).astype(np.float32)
        g = rng.standard_normal((n,)).astype(np.float32)
        b = rng.standard_normal((n,)).astype(np.float32)
        ldx, ldy = n + 3, n + 5
        padded = np.full((m, ldx), np.nan, np.float32)
        padded[:, :n] = x
        out = guarded(m, ldy, np.float32)
        px, pg, pb, py = cuda.upload(padded), cuda.upload(g), cuda.upload(b), cuda.upload(out)
        kernel.launch((1, m), px, pg, pb, py, m, n, ldx, ldy, eps)
        got = cuda.download(py, out)
        cuda.free(px, pg, pb, py)
        check_guards(got, m, n, f"layernorm {m}x{n}")
        x64 = x.astype(np.float64)
        mean = x64.mean(1, keepdims=True)
        var = ((x64 - mean) ** 2).mean(1, keepdims=True)
        want = (x64 - mean) / np.sqrt(var + eps) * g.astype(np.float64) + b.astype(np.float64)
        err = float(np.abs(got[:m, :n] - want).max() / max(1.0, float(np.abs(want).max())))
        worst = max(worst, err)
        if not err < 2e-5:
            raise AssertionError(f"layernorm {m}x{n}: error {err}")
    x, g, b, y = cuda.upload(np.ones((4096, 4096), np.float32)), cuda.upload(np.ones(4096, np.float32)), cuda.upload(np.zeros(4096, np.float32)), cuda.upload(np.zeros((4096, 4096), np.float32))
    us = kernel.time_us((1, 4096), x, g, b, y, 4096, 4096, 4096, 4096, eps)
    cuda.free(x, g, b, y)
    return dict(cases=len(shapes), max_error=worst, size="4096x4096", us=us, GB_s=(2 * 4096 * 4096 + 2 * 4096) * 4 / us / 1000)


def test_swiglu(cuda, kernel):
    rng, worst = np.random.default_rng(31), 0.0
    sizes = [1, 3, 4, 31, 1023, 1024, 1025, 100003]
    for n in sizes:
        gate = (rng.standard_normal(n) * 4).astype(np.float32)
        up_v = rng.standard_normal(n).astype(np.float32)
        out = guarded(1, n + 7, np.float32)
        pg, pu, po = cuda.upload(gate), cuda.upload(up_v), cuda.upload(out)
        kernel.launch((up(n, 1024), 1), pg, pu, po, n)
        got = cuda.download(po, out)
        cuda.free(pg, pu, po)
        check_guards(got, 1, n, f"swiglu {n}")
        g64 = gate.astype(np.float64)
        want = (g64 / (1.0 + np.exp(-g64))) * up_v.astype(np.float64)
        err = float(np.abs(got[0, :n] - want).max() / max(1.0, float(np.abs(want).max())))
        worst = max(worst, err)
        if not err < 1e-5:
            raise AssertionError(f"swiglu {n}: error {err}")
    n = 16 * 1024 * 1024
    pg, pu, po = [cuda.upload(np.ones(n, np.float32)) for _ in range(3)]
    us = kernel.time_us((up(n, 1024), 1), pg, pu, po, n)
    cuda.free(pg, pu, po)
    return dict(cases=len(sizes), max_error=worst, size=f"{n}", us=us, GB_s=3 * n * 4 / us / 1000)


def test_rope(cuda, kernel):
    rng, worst = np.random.default_rng(37), 0.0
    cases = [(1, 2, 1), (3, 64, 3), (32, 128, 16), (128, 128, 64), (257, 66, 257), (24, 514, 12)]
    for rows, dim, seq_len in cases:
        half = dim // 2
        x = rng.standard_normal((rows, dim)).astype(np.float32)
        angles = rng.uniform(-3.0, 3.0, (seq_len, half)).astype(np.float32)
        cos_t, sin_t = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
        ldx, ldy = dim + 3, dim + 5
        padded = np.full((rows, ldx), np.nan, np.float32)
        padded[:, :dim] = x
        out = guarded(rows, ldy, np.float32)
        px, pc, ps, py = cuda.upload(padded), cuda.upload(cos_t), cuda.upload(sin_t), cuda.upload(out)
        kernel.launch((1, up(rows, 8)), px, pc, ps, py, rows, dim, ldx, ldy, seq_len)
        got = cuda.download(py, out)
        cuda.free(px, pc, ps, py)
        check_guards(got, rows, dim, f"rope {rows}x{dim}")
        idx = np.arange(rows) % seq_len
        c64, s64 = cos_t[idx].astype(np.float64), sin_t[idx].astype(np.float64)
        x0, x1 = x[:, :half].astype(np.float64), x[:, half:].astype(np.float64)
        want = np.concatenate([x0 * c64 - x1 * s64, x0 * s64 + x1 * c64], axis=1)
        err = float(np.abs(got[:rows, :dim] - want).max() / max(1.0, float(np.abs(want).max())))
        worst = max(worst, err)
        if not err < 1e-5:
            raise AssertionError(f"rope {rows}x{dim}: error {err}")
    rows, dim = 32768, 128
    px, pc, ps, py = cuda.upload(np.ones((rows, dim), np.float32)), cuda.upload(np.ones((2048, dim // 2), np.float32)), cuda.upload(np.zeros((2048, dim // 2), np.float32)), cuda.upload(np.zeros((rows, dim), np.float32))
    us = kernel.time_us((1, up(rows, 8)), px, pc, ps, py, rows, dim, dim, dim, 2048)
    cuda.free(px, pc, ps, py)
    return dict(cases=len(cases), max_error=worst, size=f"{rows}x{dim}", us=us, GB_s=2 * rows * dim * 4 / us / 1000)


def test_gemv_f32(cuda, kernel):
    rng, worst = np.random.default_rng(41), 0.0
    shapes = [(1, 1), (1, 7), (7, 1), (8, 32), (9, 33), (64, 512), (129, 1025), (300, 4096)]
    for m, k in shapes:
        a = rng.standard_normal((m, k)).astype(np.float32)
        x = rng.standard_normal((k,)).astype(np.float32)
        for pad in (0, 3):
            lda = up(k, 4) * 4 if pad == 0 else k + pad
            padded = np.full((m, lda), np.nan, np.float32)
            padded[:, :k] = a
            out = guarded(1, m + 5, np.float32)
            pa, px, py = cuda.upload(padded), cuda.upload(x), cuda.upload(out)
            kernel.launch((1, up(m, 8)), pa, px, py, m, k, lda)
            got = cuda.download(py, out)
            cuda.free(pa, px, py)
            check_guards(got, 1, m, f"gemv {m}x{k} pad={pad}")
            ref = a.astype(np.float64) @ x.astype(np.float64)
            scale = np.abs(a.astype(np.float64)) @ np.abs(x.astype(np.float64))
            err = float((np.abs(got[0, :m] - ref) / np.maximum(scale, 1e-12)).max())
            worst = max(worst, err)
            if not err < (k + 1) * 2**-23:
                raise AssertionError(f"gemv {m}x{k}: scaled error {err}")
    m = k = 4096
    pa, px, py = cuda.upload(np.ones((m, k), np.float32)), cuda.upload(np.ones(k, np.float32)), cuda.upload(np.zeros(m, np.float32))
    us = kernel.time_us((1, up(m, 8)), pa, px, py, m, k, k)
    cuda.free(pa, px, py)
    return dict(cases=2 * len(shapes), scaled_error=worst, size="4096x4096", us=us, GB_s=(m * k + k + m) * 4 / us / 1000)


def test_transpose16(cuda, kernel):
    rng = np.random.default_rng(7)
    for rows, cols in [(1, 1), (1, 77), (64, 64), (65, 63), (257, 100), (1024, 2048)]:
        x = rng.integers(0, 2**16, (rows, cols), dtype=np.uint16)
        out = guarded(cols, rows, np.uint16)
        a, b = cuda.upload(x), cuda.upload(out)
        kernel.launch((up(cols, 64), up(rows, 64)), a, b, rows, cols)
        check(cuda.download(b, out), x.T, f"transpose16 {rows}x{cols}")
        cuda.free(a, b)
    return dict(cases=6)


def test_chain(cuda, kernel, kind):
    """o = (q k^T) v. Small integers keep every step exact, so any difference is a bug."""
    rng, d = np.random.default_rng(13), 64
    limit = {"f16": 2048, "bf16": 256}[kind]
    shapes = [(1, 1), (64, 128), (128, 128), (65, 129), (129, 127), (300, 1000), (200, 0)]
    for m, n in shapes:
        q, k = [rng.integers(-2, 2, (rows, d), endpoint=True) * (rng.random((rows, d)) < 0.5) for rows in (m, n)]
        v = rng.integers(-2, 2, (n, d), endpoint=True)
        scores = q @ k.T
        assert abs(scores).max(initial=0) <= limit
        want = encode(scores @ v, kind)
        pq, pk, pv = [cuda.upload(pitched(x, d + 16, kind) if len(x) else np.zeros(d + 16, np.uint16)) for x in (q, k, v)]
        out = guarded(m, d + 16, want.dtype)
        po = cuda.upload(out)
        maps = [cuda.tensor_map(p, kind, max(rows, 1), d, d + 16, box)
                for p, rows, box in ((pq, m, kernel.tile_m), (pk, n, 128), (pv, n, 128), (po, m, kernel.tile_m))]
        kernel.launch((1, up(m, kernel.tile_m)), *maps, m, n)
        cuda.finish()
        got = cuda.download(po, out)
        cuda.free(pq, pk, pv, po, *maps)
        check(got, want, f"chain {kind} {m}x{n}")
    return dict(cases=len(shapes))


def attention(q, k, v, causal):
    """Reference in float64. Rows that see no key give zeros."""
    s = q.astype(np.float64) @ k.swapaxes(-1, -2).astype(np.float64) / np.sqrt(q.shape[-1])
    if causal:
        s = np.where(np.tri(*s.shape[-2:], dtype=bool), s, -np.inf)
    if not k.shape[-2]:
        return np.zeros(q.shape), np.zeros(q.shape)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return p @ v, p @ abs(v.astype(np.float64))


def run_fa4(cuda, kernel, kind, q, k, v, causal):
    """Launch with NaN between rows and between heads, and check nothing outside the output changes."""
    (b, h, m, d), n = q.shape, k.shape[2]
    row = d + 16

    def pad(x):
        full = np.full((b, h, x.shape[2] + 1, row), np.nan, np.float32)
        full[:, :, :x.shape[2], :d] = x
        return encode(full, kind)

    out = np.empty((b, h, m + 1, row), np.float16 if kind == "f16" else np.uint16)
    out.view(np.uint8)[:] = GUARD
    ptrs = [cuda.upload(x) for x in (pad(q), pad(k), pad(v), out)]
    maps = [cuda.head_map(p, kind, b, h, max(rows, 1), (row, (rows + 1) * row, h * (rows + 1) * row))
            for p, rows in zip(ptrs, (m, n, n, m))]
    kernel.launch((up(m, 128), h, b), *maps, m, n, int(causal))
    cuda.finish()
    got = cuda.download(ptrs[3], out)
    cuda.free(*ptrs, *maps)
    edges = got.copy()
    edges[:, :, :m, :d].view(np.uint8)[:] = GUARD
    if (edges.view(np.uint8) != GUARD).any():
        raise AssertionError("wrote outside the output")
    return decode(got[:, :, :m, :d], kind)


def test_fa4(cuda, kernel, kind):
    rng, d, worst, failures = np.random.default_rng(17), 128, 0, []
    eps = {"f16": 2**-11, "bf16": 2**-8}[kind]
    # scale sharpens the softmax. rising makes later keys match better, so every tile corrects the output.
    cases = [(1, 1, 1, 1, 1, ""), (1, 1, 128, 128, 1, ""), (1, 2, 129, 127, 1, ""), (2, 3, 300, 1000, 1, ""), (1, 1, 200, 0, 1, ""),
             (1, 2, 1000, 1000, 3, ""), (1, 1, 700, 3000, 1, "rising"), (1, 1, 256, 2000, 1, "falling"), (1, 1, 300, 1500, 1, "mixed"),
             (1, 1, 200, 8200, 1, "")]
    for b, h, m, n, scale, trend in cases:
        q, k, v = [rng.standard_normal((b, h, rows, d)) for rows in (m, n, n)]
        q *= scale
        if trend:
            way = rng.standard_normal(d)
            q = q * 0.3 + way
            if trend == "mixed":  # Neighbouring rows rise and fall, so only some lanes of a warp correct.
                q[:, :, ::2] -= 2 * way
            slope = np.linspace(-1, 1, n)[:, None] * (-2 if trend == "falling" else 2)
            k = k * 0.3 + slope * way
        q, k, v = [decode(encode(x.astype(np.float32), kind), kind) for x in (q, k, v)]
        for causal in (False, True):
            label = f"fa4 {kind} {b}x{h}x{m}x{n} {trend} causal={causal}"
            try:
                got = run_fa4(cuda, kernel, kind, q, k, v, causal)
            except AssertionError as e:
                failures.append(f"{label}: {e}")
                continue
            want, size = attention(q, k, v, causal)
            # Rounding p and then o each cost up to eps of the weighted size of v. Scores add FP32 error.
            peak = float((abs(q).max() * abs(k).max(initial=0)) * d / np.sqrt(d))
            err = float((abs(got - want) / np.maximum(size, 1e-30)).max()) if n else float(abs(got).max())
            if not err <= 2.5 * eps + peak * 2**-20:
                bad = np.argwhere(abs(got - want) > 2.5 * eps * size)
                failures.append(f"{label}: error {err:.3g}, {len(bad)} wrong, first {bad[:2].tolist()}")
            else:
                worst = max(worst, err)
    if failures:
        raise AssertionError("; ".join(failures))
    timed = {}
    for s, h in ((2048, 32), (8192, 16), (32768, 8)):
        x = [cuda.upload(encode(rng.standard_normal((1, h, s, d), dtype=np.float32), kind)) for _ in range(4)]
        maps = [cuda.head_map(p, kind, 1, h, s, (d, s * d, h * s * d)) for p in x]
        for causal in (0, 1):
            us = kernel.time_us((s // 128, h, 1), *maps, s, s, causal)
            timed[f"{'causal' if causal else 'full'} {h}x{s}"] = dict(us=us, TFLOPs=4 * h * s * s * d / (2 if causal else 1) / us / 1e6)
        cuda.free(*x, *maps)
    return dict(cases=2 * len(cases), scaled_error=worst, timed=timed, TFLOPs=timed["full 8x32768"]["TFLOPs"])


def test_peak(cuda, kernel):
    out, blocks, iters = cuda.upload(np.zeros(256, np.float32)), 2048, 2000
    us = kernel.time_us((blocks, 1), out, iters, warmup=2, trials=5, batch=1)
    cuda.free(out)
    return dict(us=us, TFLOPs=blocks * iters * 8 * 16 * 4096 / us / 1e6)


TESTS = {
    "mma_peak_f16": (80, test_peak),
    "mma_peak_bf16": (80, test_peak),
    "transpose": (75, test_transpose),
    "transpose_views": (75, test_transpose),
    "transpose16": (90, test_transpose16),
    "softmax": (75, test_softmax),
    "rmsnorm": (75, test_rmsnorm),
    "layernorm": (75, test_layernorm),
    "swiglu": (75, test_swiglu),
    "rope": (75, test_rope),
    "gemv_f32": (75, test_gemv_f32),
    "chain_wgmma_f16": (90, lambda c_, k: test_chain(c_, k, "f16")),
    "chain_wgmma_bf16": (90, lambda c_, k: test_chain(c_, k, "bf16")),
    "chain_tcgen05_f16": (100, lambda c_, k: test_chain(c_, k, "f16")),
    "chain_tcgen05_bf16": (100, lambda c_, k: test_chain(c_, k, "bf16")),
    "fa4_f16": (100, lambda c_, k: test_fa4(c_, k, "f16")),
    "fa4_bf16": (100, lambda c_, k: test_fa4(c_, k, "bf16")),
    "gemm_fma": (75, lambda c_, k: test_gemm(c_, k, "f32", 2048)),
    "gemm_mma_i8": (80, lambda c_, k: test_i8(c_, k, 8192)),
    "gemm_mma_f16": (80, lambda c_, k: test_gemm(c_, k, "f16", 8192)),
    "gemm_mma_bf16": (80, lambda c_, k: test_gemm(c_, k, "bf16", 8192)),
    "gemm_wgmma_f16": (90, lambda c_, k: test_gemm(c_, k, "f16", 8192)),
    "gemm_wgmma_bf16": (90, lambda c_, k: test_gemm(c_, k, "bf16", 8192)),
    "gemm_wgmma_fp8": (90, lambda c_, k: test_gemm(c_, k, "fp8", 8192)),
    "gemm_tcgen05_f16": (100, lambda c_, k: test_gemm(c_, k, "f16", 8192)),
    "gemm_tcgen05_bf16": (100, lambda c_, k: test_gemm(c_, k, "bf16", 8192)),
    "gemm_tcgen05_fp8": (100, lambda c_, k: test_gemm(c_, k, "fp8", 8192)),
    "gemm_tcgen05_pair_f16": (100, lambda c_, k: test_gemm(c_, k, "f16", 8192)),
    "gemm_tcgen05_pair_bf16": (100, lambda c_, k: test_gemm(c_, k, "bf16", 8192)),
    "gemm_tcgen05_pair_fp8": (100, lambda c_, k: test_gemm(c_, k, "fp8", 8192)),
}


def run(folder, names=None):
    cuda, report = Cuda(), {}
    for name in names or TESTS:
        need, test = TESTS[name]
        found = [f for f in folder.glob(f"{name}.sm_*.cubin") if re.search(rf"sm_{cuda.sm}a?\.cubin$", f.name)]
        if cuda.sm < need or not found:
            if names:
                report[name] = dict(error=f"no build of {name} for sm_{cuda.sm}")
            continue
        target = found[0].name.split(".")[1]
        if any("(700)" in r.get("error", "") for r in report.values()):
            report[name] = dict(target=target, error="not run: an earlier kernel crashed the GPU context")
            continue
        try:
            report[name] = dict(target=target, **test(cuda, Kernel(cuda, folder, name, target)))
        except (AssertionError, RuntimeError) as e:
            report[name] = dict(target=target, error=str(e))
        print(name, report[name], flush=True)
    return dict(gpu=cuda.name, sm=cuda.sm, kernels=report)


def failed(result):
    """True when any kernel failed or nothing ran."""
    return not result["kernels"] or any("error" in r for r in result["kernels"].values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs="*")
    opts = parser.parse_args()
    result = run(opts.folder, opts.names)
    (opts.folder / f"gpu_sm{result['sm']}.json").write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(failed(result))
