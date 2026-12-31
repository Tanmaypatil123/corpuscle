"""Test corpuscle/api.py without a GPU: kernel choice, grids, arguments, validation and cleanup.

python -m unittest discover tests
A stand-in for the CUDA driver backs GPU memory with host memory and records launches. It does not run kernels.
"""
import ctypes as c
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_kernels
import corpuscle
from corpuscle import api, gpu_test

# Block, tile and cluster sizes unlike the real ones, so a grid that ignores the header is wrong.
HEADERS = {"gemm_fma": (48, 80, 1), "gemm_mma": (192, 64, 1), "gemm_wgmma": (96, 160, 1), "gemm_tcgen05_pair": (320, 224, 2),
           "transpose": (40, 24, 1), "transpose16": (56, 72, 1), "softmax": (12, 1, 1),
           "rmsnorm": (1, 1, 1), "layernorm": (1, 1, 1), "swiglu": (1, 1024, 1), "rope": (8, 1, 1), "gemv_f32": (8, 1, 1)}


def write_kernels(folder):
    """An empty cubin and a header for every kernel that build_kernels.py builds."""
    for target, names in build_kernels.MATRIX.items():
        for name in names:
            key = max((h for h in HEADERS if name.startswith(h)), key=len, default="softmax")
            tile_m, tile_n, cluster = HEADERS[key]
            (folder / f"{name}.{target}.cubin").touch()
            (folder / f"{name}.{target}.mlir").write_text(
                f"// kernel={name} block=128 smem=4096 tile={tile_m}x{tile_n} cluster={cluster}\n")


class FakeDriver:
    def __init__(self, sm):
        self.sm, self.live, self.launches, self.maps, self.functions, self.stack = sm, {}, [], [], {}, []
        self.modules, self.retained, self.fail, self.calls = 0, 0, None, []

    def __getattr__(self, name):
        if not name.startswith("cu"):
            raise AttributeError(name)
        return lambda *args: self.call(name, *args)

    def call(self, name, *args):
        self.calls.append(name)
        if self.fail and self.fail[0] == name:
            self.fail = (name, self.fail[1] - 1) if self.fail[1] else None
            if not self.fail:
                return 999
        action = getattr(type(self), "on_" + name[2:].split("_")[0], None)
        return (action(self, *args) if action else 0) or 0

    def on_DeviceComputeCapability(self, major, minor, _):
        major._obj.value, minor._obj.value = divmod(self.sm, 10)

    def on_DevicePrimaryCtxRetain(self, ctx, _):
        ctx._obj.value = 77
        self.retained += 1

    def on_DevicePrimaryCtxRelease(self, _):
        self.retained -= 1

    def on_CtxGetCurrent(self, ctx):
        ctx._obj.value = self.stack[-1] if self.stack else None

    def on_CtxSetCurrent(self, ctx):
        self.stack[-1:] = [ctx.value] if ctx.value else []

    def on_CtxPushCurrent(self, ctx):
        self.stack.append(ctx.value)

    def on_CtxPopCurrent(self, _):
        self.stack.pop()

    def on_MemAlloc(self, p, size):
        block = c.create_string_buffer(size.value + 256)
        p._obj.value = (c.addressof(block) + 255) // 256 * 256
        self.live[p._obj.value] = block

    def on_MemFree(self, p):
        del self.live[p.value]  # Freeing twice is a KeyError.

    def on_PointerGetAttribute(self, _, attribute, p):
        return 0 if any(start <= p.value < start + len(block) for start, block in self.live.items()) else 1

    def on_Memcpy(self, dst, src, size):
        c.memmove(dst.value, src.value, size.value)

    def on_Memcpy2DUnaligned(self, box):
        x = box._obj
        for row in range(x.Height):
            c.memmove(x.dstDevice + row * x.dstPitch, x.srcDevice + row * x.srcPitch, x.WidthInBytes)

    def on_MemcpyHtoD(self, dst, src, size):
        c.memmove(dst.value, src.value, size.value)

    def on_ModuleLoad(self, module, _):
        self.modules += 1

    def on_ModuleUnload(self, _):
        self.modules -= 1

    def on_ModuleGetFunction(self, fn, _, name):
        fn._obj.value = len(self.functions) + 1
        self.functions[fn._obj.value] = name.decode()

    def on_TensorMapEncodeTiled(self, _, kind, rank, p, dims, strides, box, *rest):
        self.maps.append((kind, p.value, list(dims), list(strides), list(box)))

    def on_LaunchKernel(self, fn, x, y, z, *rest):
        name, params = self.functions[fn.value], rest[5]
        pointers = {"layernorm": 4, "rope": 4, "rmsnorm": 3, "swiglu": 3, "gemv_f32": 3}.get(
            name, 3 if "gemm" in name else 2)
        float_at = {"rmsnorm": 7, "layernorm": 8}.get(name)
        args = [(c.c_uint64 if i < pointers else (c.c_float if i == float_at else c.c_int)).from_address(p).value
                for i, p in enumerate(params)]
        self.launches.append((name, (x, y, z), args))


class ApiCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        write_kernels(cls.folder)

    def device(self, sm):
        lib = FakeDriver(sm)
        with mock.patch.object(gpu_test, "driver", lambda: lib):
            gpu = corpuscle.Device(kernels=self.folder)
        self.addCleanup(gpu.close)
        return gpu, lib


class Choice(ApiCase):
    def test_every_name_is_built(self):
        built = {name for names in build_kernels.MATRIX.values() for name in names}
        wanted = [n for row in api.MATMUL.values() for n in row[3]] + [
            *api.TRANSPOSE.values(), *api.SOFTMAX.values(), *api.RMSNORM.values(),
            *api.LAYERNORM.values(), *api.SWIGLU.values(), *api.ROPE.values(), *api.GEMV.values()]
        self.assertLessEqual(set(wanted), built)

    def test_generations(self):
        mma = {80: "sm_80", 86: "sm_86", 87: "sm_86", 89: "sm_89"}
        for sm in (52, 70, 75, 80, 86, 87, 89, 90, 100, 103, 120):
            portable = {75: "sm_75", 90: "sm_90", 100: "sm_100", 103: "sm_100", **mma}.get(sm)
            for dtype, (kind, *_, names) in api.MATMUL.items():
                want = portable and (names[-1], portable)
                if kind in ("f16", "bf16"):
                    want = {75: None, 90: (f"gemm_wgmma_{kind}", "sm_90a"),
                            100: (f"gemm_tcgen05_pair_{kind}", "sm_100a")}.get(sm, want)
                elif kind == "i8" and sm == 75:
                    want = None
                with self.subTest(sm=sm, kind=kind):
                    self.assertEqual(api.find_kernel(self.folder, names, sm), want)
            with self.subTest(sm=sm):
                self.assertEqual(api.find_kernel(self.folder, ["transpose16"], sm),
                                 ("transpose16", portable) if sm in (90, 100, 103) else None)

    def test_unsupported(self):
        gpu, lib = self.device(75)
        half = np.zeros((4, 4), np.float16)
        with self.assertRaisesRegex(corpuscle.UnsupportedGPU, r"matmul kernel for float16 .*\(sm_75\).*sm_80, .*sm_100a"):
            gpu.matmul(half, half)
        with self.assertRaisesRegex(corpuscle.UnsupportedGPU, "transpose kernel for float16"):
            gpu.transpose(half)
        with self.assertRaisesRegex(corpuscle.UnsupportedGPU, "softmax kernel for float32"):
            self.device(120)[0].softmax(np.zeros((4, 4), np.float32))
        self.assertFalse(lib.live)

    def test_no_driver(self):
        with mock.patch.object(gpu_test, "driver", side_effect=OSError):
            with self.assertRaisesRegex(RuntimeError, "No NVIDIA driver"):
                corpuscle.Device()


class Grids(ApiCase):
    def test_slices(self):
        kernel = SimpleNamespace(tile_m=16, tile_n=32, cluster=2)
        self.assertEqual(list(gpu_test.slices(1, 1, kernel)), [(0, 1, (2, 1))])
        self.assertEqual(list(gpu_test.slices(16, 32, kernel)), [(0, 16, (2, 1))])
        self.assertEqual(list(gpu_test.slices(17, 33, kernel)), [(0, 17, (4, 2))])
        self.assertEqual(list(gpu_test.slices(0, 33, kernel)), [])
        full = 65535 * 16
        self.assertEqual(list(gpu_test.slices(full, 1, kernel)), [(0, full, (2, 65535))])
        self.assertEqual(list(gpu_test.slices(2 * full + 1, 1, kernel)),
                         [(0, full, (2, 65535)), (full, full, (2, 65535)), (2 * full, 1, (2, 1))])

    def test_portable_matmul(self):
        for sm, dtype, name, word in ((75, np.float32, "gemm_fma", 8), (86, np.float16, "gemm_mma_f16", 8),
                                      (89, np.uint16, "gemm_mma_bf16", 8), (100, np.int8, "gemm_mma_i8", 16)):
            gpu, lib = self.device(sm)
            out = gpu.matmul(np.zeros((500, 70), dtype), np.zeros((70, 300), dtype))
            self.assertEqual((out.shape, out.dtype), ((500, 300), np.int32 if dtype == np.int8 else dtype))
            tile_m, tile_n = (48, 80) if name == "gemm_fma" else (192, 64)
            [(got, grid, args)] = lib.launches
            self.assertEqual((got, grid), (name, (-(-300 // tile_n), -(-500 // tile_m), 1)))
            self.assertEqual(args[3:], [500, 300, 70, -(-70 // word) * word, -(-300 // word) * word, 304])

    def test_tensor_map_matmul(self):
        for sm, dtype, name, kind, grid in ((90, np.float16, "gemm_wgmma_f16", 6, (2, 6, 1)),
                                            (90, np.uint16, "gemm_wgmma_bf16", 9, (2, 6, 1)),
                                            (100, np.float16, "gemm_tcgen05_pair_f16", 6, (4, 2, 1)),
                                            (100, np.uint16, "gemm_tcgen05_pair_bf16", 9, (4, 2, 1))):
            with self.subTest(name=name):
                gpu, lib = self.device(sm)
                with gpu.empty((500, 70), dtype, 128) as a, gpu.empty((70, 300), dtype) as b, gpu.empty((500, 300), dtype, 301) as out:
                    self.assertIs(gpu.matmul(a, b, out=out), out)
                    self.assertCountEqual(lib.maps, [(kind, a.ptr, [70, 500], [256], [64, 128]), (kind, b.ptr, [300, 70], [608], [64, 64])])
                    [(got, launched, args)] = lib.launches
                    self.assertEqual((got, launched), (name, grid))
                    self.assertEqual(args[2:], [out.ptr, 500, 300, 70, 301])
                    # Both maps are already freed.
                    self.assertEqual(set(lib.live), {a.ptr, b.ptr, out.ptr})

    def test_tall_matrices(self):
        gpu, lib = self.device(75)
        first = 65535 * 48
        gpu.matmul(np.zeros((first + 1, 1), np.float32), np.zeros((1, 1), np.float32))
        (_, grid, one), (_, grid2, two) = lib.launches
        self.assertEqual((grid, grid2, one[3], two[3]), ((1, 65535, 1), (1, 1, 1), first, 1))
        self.assertEqual((two[0] - one[0], two[1] - one[1], two[2] - one[2]), (first * 8 * 4, 0, first * 8 * 4))
        lib.launches.clear()
        first = 65535 * 12
        gpu.softmax(np.zeros((first + 5, 2), np.float32))
        (_, grid, one), (_, grid2, two) = lib.launches
        self.assertEqual((grid, one[2:], grid2, two[2:]), ((1, 65535, 1), [first, 2, 2, 2], (1, 1, 1), [5, 2, 2, 2]))
        self.assertEqual((two[0] - one[0], two[1] - one[1]), (first * 8, first * 8))

    def test_transpose(self):
        gpu, lib = self.device(90)
        for dtype, name, grid in ((np.int32, "transpose", (5, 2, 1)), (np.float16, "transpose16", (2, 1, 1))):
            lib.launches.clear()
            self.assertEqual(gpu.transpose(np.zeros((45, 100), dtype)).shape, (100, 45))
            [(got, launched, args)] = lib.launches
            self.assertEqual((got, launched, args[2:]), (name, grid, [45, 100]))

    def test_nn_kernels(self):
        gpu, lib = self.device(86)
        x = np.zeros((17, 64), np.float32)
        w = np.ones((64,), np.float32)
        gpu.rmsnorm(x, w, eps=1e-6)
        [(got, grid, args)] = lib.launches
        self.assertEqual((got, grid, args[3:7]), ("rmsnorm", (1, 17, 1), [17, 64, 64, 64]))
        self.assertAlmostEqual(args[7], 1e-6, places=9)
        lib.launches.clear()
        gpu.layernorm(x, w, w, eps=1e-5)
        [(got, grid, args)] = lib.launches
        self.assertEqual((got, grid, args[4:8]), ("layernorm", (1, 17, 1), [17, 64, 64, 64]))
        self.assertAlmostEqual(args[8], 1e-5, places=8)
        lib.launches.clear()
        gpu.swiglu(x, x)
        [(got, grid, args)] = lib.launches
        self.assertEqual((got, grid, args[3:]), ("swiglu", (2, 1, 1), [17 * 64]))
        lib.launches.clear()
        c_tab = np.ones((17, 32), np.float32)
        gpu.rope(x, c_tab, c_tab)
        [(got, grid, args)] = lib.launches
        self.assertEqual((got, grid, args[4:]), ("rope", (1, 3, 1), [17, 64, 64, 64, 17]))
        lib.launches.clear()
        out = gpu.gemv(x, w)
        self.assertEqual(out.shape, (17,))
        [(got, grid, args)] = lib.launches
        self.assertEqual((got, grid, args[3:]), ("gemv_f32", (1, 3, 1), [17, 64, 64]))

    def test_empty(self):
        gpu, lib = self.device(100)
        for m, n, k in ((0, 3, 4), (3, 0, 4), (0, 0, 0)):
            self.assertEqual(gpu.matmul(np.zeros((m, k), np.float16), np.zeros((k, n), np.float16)).shape, (m, n))
        self.assertEqual(gpu.transpose(np.zeros((0, 5), np.float32)).shape, (5, 0))
        self.assertEqual(gpu.softmax(np.zeros((5, 0), np.float32)).shape, (5, 0))
        self.assertFalse(lib.launches)
        # An empty sum is zero, so this one runs. A tensor map cannot be empty.
        a, b = gpu.view(0, (3, 0), np.float16), gpu.view(0, (0, 4), np.float16)
        gpu.matmul(a, b)
        self.assertEqual([m[2] for m in lib.maps], [[4, 1], [1, 3]])
        self.assertEqual(lib.launches[0][2][3:6], [3, 4, 0])


class Validation(ApiCase):
    def setUp(self):
        self.gpu, self.lib = self.device(90)

    def fails(self, error, text, call, *args, **opts):
        live = set(self.lib.live)
        with self.assertRaisesRegex(error, text):
            call(*args, **opts)
        self.assertEqual(set(self.lib.live), live)
        self.assertFalse(self.lib.launches)
        self.assertFalse(self.lib.stack)

    def test_inputs(self):
        gpu, f32 = self.gpu, np.zeros((4, 4), np.float32)
        self.fails(TypeError, "a is float64, expected float16 or uint16", gpu.matmul, f32.astype(float), f32)
        self.fails(TypeError, "a is float32 but b is float16", gpu.matmul, f32, f32.astype(np.float16))
        self.fails(TypeError, "a must be a NumPy array .* not list", gpu.matmul, [[1.0]], f32)
        self.fails(ValueError, "a has 4 columns but b has 3 rows", gpu.matmul, f32, f32[:3])
        self.fails(ValueError, r"b has shape \(4,\)", gpu.matmul, f32, f32[0])
        self.fails(ValueError, r"x has shape \(1, 4, 4\)", gpu.softmax, f32[None])
        self.fails(TypeError, "x is float16, expected float32", gpu.softmax, f32.astype(np.float16))
        self.fails(TypeError, "x is int8", gpu.transpose, f32.astype(np.int8))
        self.fails(TypeError, "array is float64", gpu.upload, f32.astype(float))
        huge = np.broadcast_to(np.float32(0), (1, 2**31 - 1))
        self.fails(ValueError, "x has shape", gpu.softmax, huge)

    def test_layouts(self):
        gpu, block = self.gpu, self.gpu.empty((64, 64), np.float32)
        for text, shape, pitch in (("pitch 3 is not between 4", (4, 4), 3), ("pitch", (4, 4), 2**31), ("shape", (4,), None),
                                   ("shape", (4, 4, 4), None), ("shape", (-1, 4), None), ("shape", (1, 2**31 - 1), None)):
            self.fails(ValueError, text, gpu.view, block.ptr, shape, np.float32, pitch)
            self.fails(ValueError, text, gpu.empty, shape, np.float32, pitch)
        self.fails(TypeError, "dtype is float64", gpu.empty, (4, 4), np.float64)
        self.fails(ValueError, "not aligned to float32", gpu.view, block.ptr + 2, (4, 4), np.float32)
        self.fails(ValueError, "not CUDA memory", gpu.view, 64, (4, 4), np.float32)
        self.fails(ValueError, "not CUDA memory", gpu.view, 0, (4, 4), np.float32)

    def test_matmul_memory(self):
        gpu, block = self.gpu, self.gpu.empty((64, 64), np.float32)
        view = lambda shape, dtype, pitch, start=0: gpu.view(block.ptr + start, shape, dtype, pitch)
        for dtype, bad, word in ((np.float32, 12, 8), (np.float16, 12, 8), (np.uint16, 12, 8), (np.int8, 24, 16)):
            x = np.zeros((4, 4), dtype)
            self.fails(ValueError, f"a has pitch {bad}, but {np.dtype(dtype)} needs a multiple of {word}", gpu.matmul, view((4, 4), dtype, bad), x)
            self.fails(ValueError, f"b has pitch {bad}", gpu.matmul, x, view((4, 4), dtype, bad))
            self.fails(ValueError, "b starts at .* not 16-byte aligned", gpu.matmul, x, view((4, 4), dtype, 16, 8))

    def test_out(self):
        gpu, x = self.gpu, np.zeros((4, 4), np.float32)
        a, other = gpu.upload(x), self.device(90)[0]
        self.fails(TypeError, "out must be a corpuscle.Matrix, not ndarray", gpu.matmul, a, a, out=x)
        self.fails(TypeError, "out is float32, expected int32", gpu.matmul, x.astype(np.int8), x.astype(np.int8), out=a)
        self.fails(ValueError, r"out has shape \(4, 4\), expected \(4, 3\)", gpu.matmul, x, x[:, :3], out=a)
        self.fails(ValueError, "out overlaps", gpu.matmul, x, a, out=a)
        self.fails(ValueError, "out overlaps", gpu.transpose, a, out=a)
        self.fails(ValueError, "out belongs to another device", gpu.softmax, x, out=other.empty((4, 4), np.float32))
        freed = gpu.empty((4, 4), np.float32)
        freed.free()
        freed.free()
        self.fails(ValueError, "x has been freed", gpu.softmax, freed)
        self.fails(ValueError, "matrix has been freed", freed.numpy)
        gpu.softmax(a, out=a)

    def test_overlap(self):
        gpu, block = self.gpu, self.gpu.empty((4, 64), np.float32, 64)
        view = lambda rows, cols, pitch, start: gpu.view(block.ptr + start * 4, (rows, cols), np.float32, pitch)
        left = view(4, 16, 64, 0)
        for other, overlaps in ((view(4, 16, 64, 16), False), (view(3, 48, 64, 16), False), (view(3, 49, 64, 16), True),
                                (view(4, 16, 64, 15), True), (view(3, 16, 64, 80), False), (view(3, 16, 64, 64), True),
                                (view(1, 16, 64, 240), False), (view(2, 16, 32, 16), True), (view(0, 16, 64, 0), False)):
            with self.subTest(other=other):
                self.assertEqual(left._overlaps(other), overlaps)
                self.assertEqual(other._overlaps(left), overlaps)


class Cleanup(ApiCase):
    def test_copies(self):
        """Padding and strides keep every element in place."""
        gpu, _ = self.device(86)
        x = np.arange(35, dtype=np.int32).reshape(5, 7)
        for array in (x, x[::-1, ::2], np.asfortranarray(x), x[:1], x[:0]):
            for pitch in (None, 7, 9):
                with gpu.upload(array, pitch) as matrix:
                    np.testing.assert_array_equal(matrix.numpy(), array)

    def test_every_failure_frees(self):
        """Fail each driver call in turn. Whatever happens, nothing may stay allocated and the caller's context returns."""
        half, single = np.zeros((9, 9), np.float16), np.zeros((9, 9), np.float32)
        cases = [(sm, lambda g: g.matmul(half, half)) for sm in (86, 90, 100)]
        cases += [(86, lambda g: g.transpose(single)), (86, lambda g: g.softmax(single)), (86, lambda g: g.upload(single))]
        quiet = {"cuGetErrorString", "cuMemFree_v2", "cuCtxPopCurrent_v2", "cuCtxSynchronize"}
        for sm, call in cases:
            gpu, lib = self.device(sm)
            lib.stack.append(5)
            lib.calls.clear()
            call(gpu)
            used = lib.calls[:]
            for name in set(used) - quiet:
                for nth in range(used.count(name)):
                    gpu, lib = self.device(sm)
                    lib.stack.append(5)
                    lib.fail = (name, nth)
                    try:
                        call(gpu)
                    except RuntimeError as e:
                        self.assertIn(name, str(e))
                    else:
                        self.fail(f"{name} failed unnoticed")
                    self.assertFalse(lib.live, (sm, name, nth))
                    self.assertEqual(lib.stack, [5], (sm, name, nth))

    def test_close(self):
        gpu, lib = self.device(100)
        with gpu:
            kept, view = gpu.empty((4, 4), np.float32), None
            view = gpu.view(kept.ptr, (2, 2), np.float32, 16)
            view.free()
            self.assertEqual(len(lib.live), 1)
            gpu.softmax(kept)
            gpu.softmax(kept)
            self.assertEqual((lib.modules, lib.retained), (1, 1))
        self.assertEqual((lib.live, lib.modules, lib.retained, lib.stack), ({}, 0, 0, []))
        gpu.close()
        kept.free()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            gpu.softmax(np.zeros((4, 4), np.float32))
        self.assertEqual(lib.retained, 0)


if __name__ == "__main__":
    unittest.main()
