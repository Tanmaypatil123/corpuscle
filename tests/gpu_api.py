"""Test corpuscle/api.py on this machine's GPU against NumPy.

python tests/gpu_api.py build/kernels [TestCase.test_name ...]
"""
import ctypes as c
from pathlib import Path
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpuscle
from corpuscle import api, gpu_test
from corpuscle.gpu_test import GUARD, check, decode, encode, guarded, pitched, small_ints

SHAPES = [(1, 1, 1), (17, 5, 9), (128, 128, 64), (129, 127, 65), (300, 200, 513), (130, 257, 0), (600, 584, 130)]
KINDS = {kind: (dtype, result) for dtype, (kind, result, *_) in api.MATMUL.items()}


class CountingDriver:
    """Pass every call to the driver and keep track of live allocations. The GPU is shared, so its free memory proves nothing."""

    def __init__(self, lib):
        self.lib, self.live, self.fail = lib, {}, ()

    def __getattr__(self, name):
        call = getattr(self.lib, name)

        def counted(*args):
            if name in self.fail:
                return 999
            status = call(*args)
            if not status and name == "cuMemAlloc_v2":
                self.live[args[0]._obj.value] = args[1].value
            if not status and name == "cuMemFree_v2":
                del self.live[args[0].value]
            return status
        return counted


def operands(rng, kind, m, n, k):
    """a, b as they go in, and the exact product."""
    if kind == "i8":
        a, b = gpu_test.i8_matrices(rng, m, n, k)
        return a, b, (a.astype(np.int64) @ b.astype(np.int64)).astype(np.int32)
    a, b = small_ints(rng, kind, m, n, k)
    return encode(a, kind), encode(b, kind), encode(a @ b, kind)


class GpuCase(unittest.TestCase):
    folder = None

    def setUp(self):
        self.gpu = corpuscle.Device(kernels=self.folder)
        self.lib = self.gpu._cuda.lib = CountingDriver(self.gpu._cuda.lib)
        self.rng = np.random.default_rng(21)
        self.addCleanup(self.finish)

    def finish(self):
        self.assertFalse(self.gpu._owned)
        self.assertFalse(self.lib.live)
        self.gpu.close()

    def kinds(self):
        """The input types this GPU has a kernel for."""
        return [k for k, (dtype, _) in KINDS.items() if api.find_kernel(self.folder, api.MATMUL[dtype][3], self.gpu.sm)]


class Matmul(GpuCase):
    def test_arrays(self):
        self.assertIn("f32", self.kinds())
        for kind in self.kinds():
            for m, n, k in SHAPES:
                with self.subTest(kind=kind, shape=(m, n, k)):
                    a, b, want = operands(self.rng, kind, m, n, k)
                    got = self.gpu.matmul(a, b)
                    self.assertEqual(got.dtype, want.dtype)
                    np.testing.assert_array_equal(got, want)

    def test_strided_arrays(self):
        a, b, want = operands(self.rng, "f32", 40, 30, 50)
        np.testing.assert_array_equal(self.gpu.matmul(np.asfortranarray(a), np.repeat(b, 2, 1)[:, ::2]), want)
        np.testing.assert_array_equal(self.gpu.matmul(a[::-1], b), want[::-1])

    def test_reals(self):
        for kind in {"f16", "bf16", "f32"} & set(self.kinds()):
            a, b = [encode(x, kind) for x in self.rng.standard_normal((2, 300, 300), dtype=np.float32)]
            x, y = [decode(v, kind).astype(np.float64) for v in (a, b)]
            # Elementwise FP32 accumulation bound plus one rounding to the output type, as in gpu_test.
            limit = 301 * 2**-24 + {"f32": 0, "f16": 2**-11, "bf16": 2**-8}[kind]
            error = abs(decode(self.gpu.matmul(a, b), kind) - x @ y) / (abs(x) @ abs(y))
            self.assertLessEqual(error.max(), limit, kind)

    def test_matrices(self):
        """Pointers from elsewhere, NaN between the input rows, and guards around the output."""
        cuda = self.gpu._cuda
        for kind in self.kinds():
            word = 16 if kind == "i8" else 8
            for m, n, k in SHAPES:
                a, b, want = operands(self.rng, kind, m, n, k)
                lda, ldb = (k // word + 2) * word, (n // word + 3) * word
                full = [pitched(x if kind == "i8" else decode(x, kind), pitch, kind) for x, pitch in ((a, lda), (b, ldb))]
                out = guarded(m, n + 5, want.dtype)
                with self.gpu._current():
                    pa, pb, pc = [cuda.upload(x) for x in (*full, out)]
                views = [self.gpu.view(p, x.shape, x.dtype, pitch) for p, x, pitch in ((pa, a, lda), (pb, b, ldb), (pc, want, n + 5))]
                with self.subTest(kind=kind, shape=(m, n, k)):
                    self.assertIs(self.gpu.matmul(views[0], views[1], out=views[2]), views[2])
                    with self.gpu._current():
                        check(cuda.download(pc, out), want, "matmul")
                    np.testing.assert_array_equal(views[2].numpy(), want)
                    # A matrix and an array together.
                    np.testing.assert_array_equal(self.gpu.matmul(views[0], b), want)
                with self.gpu._current():
                    cuda.free(pa, pb, pc)

    def test_chain(self):
        """A product stays on the GPU and feeds the next one, with the default pitch."""
        x = self.rng.integers(-3, 4, (3, 70, 70)).astype(np.float32)
        gpu = self.gpu
        with gpu.upload(x[0]) as a, gpu.upload(x[1]) as b, gpu.empty((70, 70), np.float32) as ab, gpu.empty((70, 70), np.float32) as abc:
            gpu.matmul(gpu.matmul(a, b, out=ab), x[2], out=abc)
            np.testing.assert_array_equal(abc.numpy(), x[0] @ x[1] @ x[2])

    def test_columns_of_one_matrix(self):
        """a and out share an allocation without overlapping."""
        a, b, want = operands(self.rng, "f32", 50, 16, 16)
        with self.gpu.upload(np.hstack([a, np.zeros_like(want)])) as both:
            left = self.gpu.view(both.ptr, (50, 16), np.float32, both.pitch)
            right = self.gpu.view(both.ptr + 64, (50, 16), np.float32, both.pitch)
            self.gpu.matmul(left, b, out=right)
            np.testing.assert_array_equal(both.numpy(), np.hstack([a, want]))

    def test_tall(self):
        """More rows than one launch can cover."""
        kernel = self.gpu._kernel("matmul", np.dtype(np.float32), ("gemm_fma",))
        m = 65535 * kernel.tile_m + 17
        a = self.rng.integers(-4, 5, (m, 2)).astype(np.float32)
        b = self.rng.integers(-4, 5, (2, 3)).astype(np.float32)
        np.testing.assert_array_equal(self.gpu.matmul(a, b), a @ b)


class Fp8(GpuCase):
    def test_product(self):
        a, b = small_ints(self.rng, "bf16", 300, 200, 513)
        want, a, bt = encode(a @ b, "bf16"), encode(a, "fp8"), encode(b.T, "fp8")
        if not api.find_kernel(self.folder, api.FP8[a.dtype][3], self.gpu.sm):
            with self.assertRaises(corpuscle.UnsupportedGPU):
                self.gpu.matmul_fp8(a, bt)
            return
        np.testing.assert_array_equal(self.gpu.matmul_fp8(a, bt), want)
        with self.gpu.upload(a, 544) as x, self.gpu.upload(bt, 528) as y, self.gpu.empty(want.shape, np.uint16) as z:
            np.testing.assert_array_equal(self.gpu.matmul_fp8(x, y, out=z).numpy(), want)
        with self.assertRaises(ValueError):
            self.gpu.matmul_fp8(a, bt[:, 1:])


class Transpose(GpuCase):
    def bits(self, shape, dtype):
        size = np.dtype(dtype).itemsize
        return self.rng.integers(0, 256, (shape[0], shape[1] * size), dtype=np.uint8).view(dtype)

    def types(self):
        return [t for t, name in api.TRANSPOSE.items() if api.find_kernel(self.folder, [name], self.gpu.sm)]

    def same(self, got, want):
        self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype))
        self.assertEqual(got.tobytes(), want.tobytes())  # The bits may be NaN.

    def test_arrays(self):
        self.assertIn(np.float32, self.types())
        for dtype in self.types():
            for shape in ((1, 1), (1, 77), (33, 31), (257, 100), (1024, 2048)):
                x = self.bits(shape, dtype)
                self.same(self.gpu.transpose(x), x.T)

    def test_pitches(self):
        x = self.bits((100, 45), np.uint32)
        for pitch in (45, 48, 61):
            for out_pitch in (100, 103):
                with self.gpu.upload(x, pitch) as src, self.gpu.empty((46, out_pitch), np.uint32, out_pitch) as whole:
                    with self.gpu._current() as cuda:
                        cuda("cuMemsetD8_v2", c.c_void_p(whole.ptr), c.c_ubyte(GUARD), c.c_size_t(46 * out_pitch * 4))
                    self.gpu.transpose(src, out=self.gpu.view(whole.ptr, (45, 100), np.uint32, out_pitch))
                    check(whole.numpy(), x.T, f"pitch {pitch} to {out_pitch}")

    def test_tall(self):
        x = self.bits((65535 * 32 + 33, 3), np.uint32)
        self.same(self.gpu.transpose(x), x.T)


class Softmax(GpuCase):
    def close_to(self, got, x):
        peak = x.max(1, keepdims=True)
        e = np.exp(x.astype(np.float64) - np.where(np.isinf(peak), 0, peak))
        want = e / np.maximum(e.sum(1, keepdims=True), 1e-300)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=2**-126)
        np.testing.assert_array_equal(got[np.isinf(x)], 0)

    def test_values(self):
        for m, n in ((1, 1), (3, 31), (9, 33), (70, 1000)):
            x = self.rng.standard_normal((m, n), dtype=np.float32) * 5
            x[self.rng.random((m, n)) < 0.2] = -np.inf
            x[m // 2] = -np.inf
            self.close_to(self.gpu.softmax(x), x)
            for pitch in (n, n + 3):
                with self.gpu.upload(x, pitch) as src, self.gpu.empty((m, n), np.float32, n + 5) as dst:
                    self.close_to(self.gpu.softmax(src, out=dst).numpy(), x)
                    self.close_to(self.gpu.softmax(src, out=src).numpy(), x)

    def test_tall(self):
        x = self.rng.standard_normal((65535 * 8 + 9, 3), dtype=np.float32)
        self.close_to(self.gpu.softmax(x), x)


class NnKernels(GpuCase):
    def test_rmsnorm(self):
        eps = 1e-5
        for m, n in ((1, 1), (9, 33), (32, 512), (16, 1024)):
            x = self.rng.standard_normal((m, n), dtype=np.float32)
            w = self.rng.standard_normal((n,), dtype=np.float32)
            x64 = x.astype(np.float64)
            want = x64 / np.sqrt((x64 * x64).mean(1, keepdims=True) + eps) * w.astype(np.float64)
            np.testing.assert_allclose(self.gpu.rmsnorm(x, w, eps=eps), want, rtol=1e-5, atol=1e-5)
            with self.gpu.upload(x, n + 3) as mx, self.gpu.upload(w.reshape(1, n)) as mw:
                np.testing.assert_allclose(self.gpu.rmsnorm(mx, mw, eps=eps, out=mx).numpy(), want, rtol=1e-5, atol=1e-5)

    def test_layernorm(self):
        eps = 1e-5
        for m, n in ((1, 1), (9, 33), (16, 512), (4, 4100)):
            x = (self.rng.standard_normal((m, n)) + 50.0).astype(np.float32)
            g = self.rng.standard_normal((n,), dtype=np.float32)
            b = self.rng.standard_normal((n,), dtype=np.float32)
            x64 = x.astype(np.float64)
            mean = x64.mean(1, keepdims=True)
            var = ((x64 - mean) ** 2).mean(1, keepdims=True)
            want = (x64 - mean) / np.sqrt(var + eps) * g.astype(np.float64) + b.astype(np.float64)
            np.testing.assert_allclose(self.gpu.layernorm(x, g, b, eps=eps), want, rtol=2e-5, atol=2e-5)
            with self.gpu.upload(x, n + 3) as mx:
                np.testing.assert_allclose(self.gpu.layernorm(mx, g, b, eps=eps, out=mx).numpy(), want, rtol=2e-5, atol=2e-5)

    def test_swiglu(self):
        for shape in ((1, 1), (7, 13), (64, 256)):
            g = (self.rng.standard_normal(shape) * 3).astype(np.float32)
            u = self.rng.standard_normal(shape, dtype=np.float32)
            g64 = g.astype(np.float64)
            want = (g64 / (1.0 + np.exp(-g64))) * u.astype(np.float64)
            np.testing.assert_allclose(self.gpu.swiglu(g, u), want, rtol=1e-5, atol=1e-5)
            with self.gpu.upload(g) as mg, self.gpu.upload(u) as mu:
                np.testing.assert_allclose(self.gpu.swiglu(mg, mu, out=mg).numpy(), want, rtol=1e-5, atol=1e-5)

    def test_rope(self):
        for rows, dim, seq_len in ((1, 2, 1), (32, 128, 16), (45, 66, 15)):
            half = dim // 2
            x = self.rng.standard_normal((rows, dim), dtype=np.float32)
            ang = self.rng.uniform(-3.0, 3.0, (seq_len, half)).astype(np.float32)
            cos_t, sin_t = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
            idx = np.arange(rows) % seq_len
            c64, s64 = cos_t[idx].astype(np.float64), sin_t[idx].astype(np.float64)
            x0, x1 = x[:, :half].astype(np.float64), x[:, half:].astype(np.float64)
            want = np.concatenate([x0 * c64 - x1 * s64, x0 * s64 + x1 * c64], axis=1)
            np.testing.assert_allclose(self.gpu.rope(x, cos_t, sin_t), want, rtol=1e-5, atol=1e-5)
            with self.gpu.upload(x, dim + 3) as mx:
                np.testing.assert_allclose(self.gpu.rope(mx, cos_t, sin_t, out=mx).numpy(), want, rtol=1e-5, atol=1e-5)

    def test_gemv(self):
        for m, k in ((1, 1), (9, 33), (64, 512), (129, 1025)):
            a = self.rng.standard_normal((m, k), dtype=np.float32)
            x = self.rng.standard_normal((k,), dtype=np.float32)
            want = a.astype(np.float64) @ x.astype(np.float64)
            np.testing.assert_allclose(self.gpu.gemv(a, x), want, rtol=1e-4, atol=1e-4)
            with self.gpu.upload(a, k + 3) as ma, self.gpu.upload(x.reshape(1, k)) as mx, self.gpu.empty((1, m), np.float32) as my:
                np.testing.assert_allclose(self.gpu.gemv(ma, mx, out=my).numpy().reshape(m), want, rtol=1e-4, atol=1e-4)


class Resources(GpuCase):
    def calls(self):
        x = self.rng.standard_normal((90, 90), dtype=np.float32)
        yield from (lambda: self.gpu.matmul(x, x), lambda: self.gpu.transpose(x), lambda: self.gpu.softmax(x))
        for kind in self.kinds():
            y = np.ones((90, 90), KINDS[kind][0])
            yield lambda: self.gpu.matmul(y, y)

    def test_repeated_calls_free_everything(self):
        for _ in range(50):
            for call in self.calls():
                call()
                self.assertFalse(self.lib.live)

    def test_failures_free_everything(self):
        for call in self.calls():
            call()
            for names in (["cuMemAlloc_v2"], ["cuMemcpy", "cuMemcpy2DUnaligned_v2"], ["cuLaunchKernel"], ["cuEventSynchronize"]):
                self.lib.fail = names
                with self.assertRaisesRegex(RuntimeError, "|".join(names)):
                    call()
                self.lib.fail = ()
                self.assertFalse(self.lib.live)
            call()

    def test_out_of_memory(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.gpu.empty((2**20, 2**20), np.float32)

    def test_close_frees_matrices(self):
        gpu = corpuscle.Device(kernels=self.folder)
        lib = gpu._cuda.lib = CountingDriver(gpu._cuda.lib)
        gpu.upload(np.ones((5, 5), np.float32))
        self.assertEqual(len(lib.live), 1)
        gpu.close()
        self.assertFalse(lib.live)

    def test_bad_inputs(self):
        gpu, x = self.gpu, np.ones((8, 8), np.float32)
        host = np.ones(64, np.float32)
        with self.assertRaisesRegex(ValueError, "not CUDA memory"):
            gpu.view(host.ctypes.data, (8, 8), np.float32)
        with self.assertRaisesRegex(TypeError, "float64"):
            gpu.matmul(x.astype(np.float64), x)
        with self.assertRaisesRegex(ValueError, "columns"):
            gpu.matmul(x, x[:7])
        with gpu.upload(x, 9) as odd, self.assertRaisesRegex(ValueError, "pitch 9"):
            gpu.matmul(odd, x)
        with gpu.upload(x) as a, self.assertRaisesRegex(ValueError, "16-byte aligned"):
            gpu.matmul(gpu.view(a.ptr + 4, (7, 7), np.float32, 16), x[:7])
        with gpu.upload(x) as a, self.assertRaisesRegex(ValueError, "overlaps"):
            gpu.matmul(a, a, out=a)
        with self.assertRaises(RuntimeError):
            corpuscle.Device(99, self.folder)
        if gpu.sm < 90:
            with self.assertRaisesRegex(corpuscle.UnsupportedGPU, f"sm_{gpu.sm}"):
                gpu.transpose(x.astype(np.float16))

    def test_threads_and_context(self):
        """Any thread may call, and each gets its own current context back."""
        x, seen = np.arange(600, dtype=np.float32).reshape(20, 30), []

        def work():
            before, after = c.c_void_p(), c.c_void_p()
            self.lib.cuCtxGetCurrent(c.byref(before))
            good = all((self.gpu.transpose(x) == x.T).all() for _ in range(20))
            self.lib.cuCtxGetCurrent(c.byref(after))
            seen.append((good, before.value, after.value))

        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(seen, [(True, None, None)] * 4)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    GpuCase.folder = Path(sys.argv.pop(1))
    unittest.main()
