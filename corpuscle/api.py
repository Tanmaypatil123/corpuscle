"""Call the prebuilt kernels on NumPy arrays or on memory that is already on the GPU.

    with corpuscle.Device() as gpu:
        c = gpu.matmul(a, b)                               # NumPy in, NumPy out

        x = gpu.view(ptr, (m, k), np.float16, pitch=4096)  # memory that something else owns
        with gpu.upload(b) as y, gpu.empty((m, n), np.float16) as z:
            gpu.matmul(x, y, out=z)                        # stays on the GPU
            c = z.numpy()

Work goes to CUDA's default stream in the device's primary context, which PyTorch uses by default too.
Every call waits for its kernel, so errors surface there and its temporary memory is already free.
"""
from contextlib import contextmanager
import ctypes as c
from operator import index
from pathlib import Path
import re
import threading

import numpy as np

from . import KERNELS, gpu_test
from .gpu_test import Gemm, Kernel, slices, up

# For each matmul input type: the launcher's name for it, the output type, the multiple that the pitch of a and b must be,
# and the kernels to try, best first. A kernel for one generation is only built for that generation, so the first one
# that fits this GPU is the right one. NumPy has no bfloat16, so uint16 holds its bits.
MATMUL = {
    np.dtype(np.float16): ("f16", np.dtype(np.float16), 8, ("gemm_tcgen05_pair_f16", "gemm_wgmma_f16", "gemm_mma_f16")),
    np.dtype(np.uint16): ("bf16", np.dtype(np.uint16), 8, ("gemm_tcgen05_pair_bf16", "gemm_wgmma_bf16", "gemm_mma_bf16")),
    np.dtype(np.float32): ("f32", np.dtype(np.float32), 8, ("gemm_fma",)),
    np.dtype(np.int8): ("i8", np.dtype(np.int32), 16, ("gemm_mma_i8",)),
}
# uint8 holds the bits of FP8 E4M3. Its kernels read b by columns, so it has a method of its own.
FP8 = {np.dtype(np.uint8): ("fp8", np.dtype(np.uint16), 16, ("gemm_tcgen05_pair_fp8", "gemm_wgmma_fp8"))}
# A transpose moves bits, so only the size of an element matters.
TRANSPOSE = {np.dtype(t): "transpose" for t in (np.float32, np.int32, np.uint32)}
TRANSPOSE |= {np.dtype(t): "transpose16" for t in (np.float16, np.int16, np.uint16)}
SOFTMAX = {np.dtype(np.float32): "softmax"}
RMSNORM = {np.dtype(np.float32): "rmsnorm"}
LAYERNORM = {np.dtype(np.float32): "layernorm"}
SWIGLU = {np.dtype(np.float32): "swiglu"}
ROPE = {np.dtype(np.float32): "rope"}
GEMV = {np.dtype(np.float32): "gemv_f32"}
TYPES = MATMUL | FP8 | TRANSPOSE
# Kernels count in signed 32 bits and round sizes up to a tile, which must not overflow.
MAX_SIZE, MAX_PITCH = 2**31 - 4096, 2**31 - 1


class UnsupportedGPU(RuntimeError):
    """No kernel was built for this GPU and element type."""


def builds(folder, name):
    """The targets a kernel was built for, as (compute capability, "a" or "")."""
    found = [re.fullmatch(r"sm_(\d+)(a?)", p.name.split(".")[1]) for p in Path(folder).glob(f"{name}.sm_*.cubin")]
    return sorted((int(f[1]), f[2]) for f in found if f)


def find_kernel(folder, names, sm):
    """The first of names with a build that runs on compute capability sm, as (name, target), or None.

    Code for sm_80 also runs on sm_86, but not on another major version. A target ending in "a" runs only on that GPU.
    """
    for name in names:
        fits = [(n, a) for n, a in builds(folder, name) if n == sm or (not a and n // 10 == sm // 10 and n < sm)]
        if fits:
            return name, "sm_{}{}".format(*fits[-1])
    return None


class Matrix:
    """A row-major matrix in GPU memory. pitch is the distance between rows, in elements.

    Device.empty, Device.upload and Device.view make one. free(), or leaving a with block, releases memory that the
    device allocated. Freeing a view leaves the memory it points to alone.
    """

    def __init__(self, device, ptr, shape, dtype, pitch):
        self.device, self.ptr, self.shape, self.dtype, self.pitch = device, ptr, shape, dtype, pitch

    def __repr__(self):
        return f"Matrix(ptr={self.ptr:#x}, shape={self.shape}, dtype={self.dtype}, pitch={self.pitch})"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.free()

    def numpy(self):
        """Copy to a new NumPy array."""
        self.device._check("matrix", self, TYPES)
        with self.device._current():
            return self.device._download(self)

    def free(self):
        self.device._free(self)

    @property
    def _arg(self):
        return c.c_void_p(self.ptr)

    def _part(self, row, col, shape):
        """The same memory from (row, col) on."""
        start = self.ptr + (row * self.pitch + col) * self.dtype.itemsize
        return Matrix(self.device, start, shape, self.dtype, self.pitch)

    def _overlaps(self, other):
        if 0 in self.shape or 0 in other.shape:
            return False
        (start, width, step, end), (start2, width2, step2, end2) = [
            (x.ptr, x.shape[1] * x.dtype.itemsize, x.pitch * x.dtype.itemsize,
             x.ptr + ((x.shape[0] - 1) * x.pitch + x.shape[1]) * x.dtype.itemsize) for x in (self, other)]
        if end <= start2 or end2 <= start:
            return False
        # Two blocks of columns of one larger matrix interleave without touching.
        gap = (start2 - start) % step
        return step != step2 or gap < width or gap + width2 > step


class _Memcpy2D(c.Structure):
    """CUDA_MEMCPY2D."""
    _fields_ = [(side + name, kind) for side in ("src", "dst") for name, kind in (
        ("XInBytes", c.c_size_t), ("Y", c.c_size_t), ("MemoryType", c.c_uint), ("Host", c.c_void_p),
        ("Device", c.c_uint64), ("Array", c.c_void_p), ("Pitch", c.c_size_t))] + [
        ("WidthInBytes", c.c_size_t), ("Height", c.c_size_t)]


class Device:
    """One GPU and the kernels that suit it. close(), or leaving a with block, frees everything it holds."""

    def __init__(self, ordinal=0, kernels=KERNELS):
        self._folder, self._kernels, self._owned, self._lock = Path(kernels), {}, {}, threading.RLock()
        try:
            lib = gpu_test.driver()
        except OSError as e:
            raise RuntimeError("No NVIDIA driver found. The kernels need an NVIDIA GPU on Linux or Windows.") from e
        # Cuda makes its context current. Put back whichever one the caller was using.
        before = c.c_void_p()
        lib.cuInit(0)
        lib.cuCtxGetCurrent(c.byref(before))
        try:
            self._cuda = gpu_test.Cuda(index(ordinal))
        finally:
            lib.cuCtxSetCurrent(before)
        self.name, self.sm = self._cuda.name, self._cuda.sm

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Free every matrix this device allocated, unload its kernels and let go of the context."""
        with self._lock:
            if not self._cuda:
                return
            with self._current() as cuda:
                # Ignore failures: after a GPU fault every call fails, and letting go of the context frees the rest.
                for matrix in self._owned.values():
                    cuda.lib.cuMemFree_v2(matrix._arg)
                    matrix.ptr = 0
                for kernel in self._kernels.values():
                    cuda.lib.cuModuleUnload(kernel.module)
                for event in cuda.events:
                    cuda.lib.cuEventDestroy_v2(event)
            self._owned, self._kernels, self._cuda = {}, {}, None
            cuda.lib.cuDevicePrimaryCtxRelease_v2(cuda.device)

    # Memory

    def empty(self, shape, dtype, pitch=None):
        """Allocate an uninitialised matrix. The default pitch is a multiple of 16 elements, which suits every kernel."""
        shape, dtype, pitch = self._layout(shape, dtype, pitch, 16)
        with self._current():
            matrix = Matrix(self, self._alloc(shape[0] * pitch * dtype.itemsize), shape, dtype, pitch)
            self._owned[matrix.ptr] = matrix
        return matrix

    def upload(self, array, pitch=None):
        """Copy a NumPy array into a new matrix."""
        if isinstance(array, Matrix):
            raise TypeError("array is already on the GPU")
        self._check("array", array, TYPES)
        matrix = self.empty(array.shape, array.dtype, pitch)
        try:
            with self._current():
                self._copy(matrix, array)
        except BaseException:
            matrix.free()
            raise
        return matrix

    def view(self, ptr, shape, dtype, pitch=None):
        """Describe GPU memory that something else owns, such as a PyTorch tensor's data_ptr(). Rows are packed by default.

        The caller keeps the memory alive and makes sure the whole matrix fits in it.
        """
        shape, dtype, pitch = self._layout(shape, dtype, pitch, 1)
        ptr = index(ptr.value or 0 if isinstance(ptr, c.c_void_p) else ptr)
        if ptr % dtype.itemsize:
            raise ValueError(f"pointer {ptr:#x} is not aligned to {dtype} elements")
        kind = c.c_uint()
        with self._current() as cuda:
            # Asking for CU_POINTER_ATTRIBUTE_MEMORY_TYPE fails for a pointer that CUDA does not know.
            if 0 not in shape and cuda.lib.cuPointerGetAttribute(c.byref(kind), 2, c.c_uint64(ptr)):
                raise ValueError(f"pointer {ptr:#x} is not CUDA memory")
        return Matrix(self, ptr, shape, dtype, pitch)

    # Kernels. Each takes NumPy arrays or matrices. Each returns out, which must be a matrix, or else a new NumPy array.

    def matmul(self, a, b, out=None):
        """a @ b for float16, bfloat16 held as uint16 bits, float32, or int8 with an exact int32 result.

        A matrix for a or b must start on a 16-byte boundary, and its pitch must be a multiple of 8, or 16 for int8.
        """
        self._check("a", a, MATMUL)
        self._check("b", b, MATMUL)
        if a.shape[1] != b.shape[0]:
            raise ValueError(f"a has {a.shape[1]} columns but b has {b.shape[0]} rows")
        return self._multiply(a, b, b.shape[1], out, MATMUL, "b")

    def matmul_fp8(self, a, bt, out=None):
        """a @ bt.T for FP8 E4M3 held as uint8 bits, on Hopper and Blackwell. The result is bfloat16 held as uint16 bits.

        The kernels read b by columns, so pass it already transposed. Pitches must be a multiple of 16.
        """
        self._check("a", a, FP8)
        self._check("bt", bt, FP8)
        if a.shape[1] != bt.shape[1]:
            raise ValueError(f"a has {a.shape[1]} columns but bt has {bt.shape[1]}")
        return self._multiply(a, bt, bt.shape[0], out, FP8, "bt")

    def _multiply(self, a, b, n, out, table, b_name):
        if a.dtype != b.dtype:
            raise TypeError(f"a is {a.dtype} but {b_name} is {b.dtype}")
        kind, result, word, names = table[a.dtype]
        m, k = a.shape
        for name, x in (("a", a), (b_name, b)):
            if not isinstance(x, Matrix) or 0 in x.shape:
                continue
            if x.pitch % word:
                raise ValueError(f"{name} has pitch {x.pitch}, but {x.dtype} needs a multiple of {word}")
            if x.ptr % 16:
                raise ValueError(f"{name} starts at {x.ptr:#x}, which is not 16-byte aligned")
        self._check_out(out, (m, n), result, a, b)
        kernel = self._kernel("matmul", a.dtype, names)
        if 0 in (m, n):
            return np.empty((m, n), result) if out is None else out
        with self._scratch() as held:
            a, b = self._place(held, a, word), self._place(held, b, word)
            product = self._temp(held, (m, n), result, 8) if out is None else out
            job = Gemm(self._cuda, kernel, kind, m, n, k, a.pitch, b.pitch, product.pitch, a._arg, b._arg, product._arg)
            held += job.owned  # Tensor maps.
            job.launch()
            return self._download(product) if out is None else out

    def transpose(self, x, out=None):
        """x.T for 32-bit elements, and for 16-bit elements from sm_90 up.

        The kernel wants packed rows. Matrices with padding, and more than 2 million rows, go through temporary copies.
        """
        self._check("x", x, TRANSPOSE)
        m, n = x.shape
        self._check_out(out, (n, m), x.dtype, x)
        kernel = self._kernel("transpose", x.dtype, (TRANSPOSE[x.dtype],))
        if 0 in (m, n):
            return np.empty((n, m), x.dtype) if out is None else out
        with self._scratch() as held:
            src = self._place(held, x, 1)
            dst = self._temp(held, (n, m), x.dtype, 1) if out is None else out
            for row, rows, grid in slices(m, n, kernel):
                part = src._part(row, 0, (rows, n))
                if part.pitch != n:
                    part = self._temp(held, part.shape, x.dtype, 1)
                    self._copy(part, src._part(row, 0, (rows, n)))
                # The kernel packs its output too, so it can only write dst directly when that is packed and complete.
                direct = rows == m == dst.pitch
                turned = dst if direct else self._temp(held, (n, rows), x.dtype, 1)
                kernel.launch(grid, part._arg, turned._arg, rows, n)
                if not direct:
                    self._copy(dst._part(0, row, (n, rows)), turned)
            return self._download(dst) if out is None else out

    def softmax(self, x, out=None):
        """Softmax of each float32 row. -inf masks an element, and a row of only -inf gives zeros. out may be x."""
        self._check("x", x, SOFTMAX)
        m, n = x.shape
        in_place = isinstance(x, Matrix) and isinstance(out, Matrix) and (x.ptr, x.pitch) == (out.ptr, out.pitch)
        self._check_out(out, (m, n), x.dtype, *[] if in_place else [x])
        kernel = self._kernel("softmax", x.dtype, (SOFTMAX[x.dtype],))
        if 0 in (m, n):
            return np.empty((m, n), x.dtype) if out is None else out
        with self._scratch() as held:
            src = self._place(held, x, 1)
            dst = self._temp(held, (m, n), x.dtype, 1) if out is None else out
            for row, rows, grid in slices(m, 1, kernel):  # A block handles whole rows.
                kernel.launch(grid, src._part(row, 0, (rows, n))._arg, dst._part(row, 0, (rows, n))._arg,
                              rows, n, src.pitch, dst.pitch)
            return self._download(dst) if out is None else out

    def rmsnorm(self, x, weight, eps=1e-5, out=None):
        """RMSNorm of each float32 row: x * rsqrt(mean(x^2) + eps) * weight. weight is 1D (n,) or 2D (1, n). out may be x."""
        self._check("x", x, RMSNORM)
        w = self._as_row("weight", weight, x.shape[1], RMSNORM)
        m, n = x.shape
        in_place = isinstance(x, Matrix) and isinstance(out, Matrix) and (x.ptr, x.pitch) == (out.ptr, out.pitch)
        self._check_out(out, (m, n), x.dtype, w, *([] if in_place else [x]))
        kernel = self._kernel("rmsnorm", x.dtype, (RMSNORM[x.dtype],))
        if 0 in (m, n):
            return np.empty((m, n), x.dtype) if out is None else out
        with self._scratch() as held:
            src = self._place(held, x, 4)
            pw = self._place(held, w, 4)
            dst = self._temp(held, (m, n), x.dtype, 4) if out is None else out
            for row, rows, grid in slices(m, 1, kernel):
                kernel.launch(grid, src._part(row, 0, (rows, n))._arg, pw._arg, dst._part(row, 0, (rows, n))._arg,
                              rows, n, src.pitch, dst.pitch, float(eps))
            return self._download(dst) if out is None else out

    def layernorm(self, x, gamma, beta, eps=1e-5, out=None):
        """LayerNorm of each float32 row: ((x - mean) * rsqrt(var + eps)) * gamma + beta. out may be x."""
        self._check("x", x, LAYERNORM)
        g = self._as_row("gamma", gamma, x.shape[1], LAYERNORM)
        b = self._as_row("beta", beta, x.shape[1], LAYERNORM)
        m, n = x.shape
        in_place = isinstance(x, Matrix) and isinstance(out, Matrix) and (x.ptr, x.pitch) == (out.ptr, out.pitch)
        self._check_out(out, (m, n), x.dtype, g, b, *([] if in_place else [x]))
        kernel = self._kernel("layernorm", x.dtype, (LAYERNORM[x.dtype],))
        if 0 in (m, n):
            return np.empty((m, n), x.dtype) if out is None else out
        with self._scratch() as held:
            src = self._place(held, x, 4)
            pg, pb = self._place(held, g, 4), self._place(held, b, 4)
            dst = self._temp(held, (m, n), x.dtype, 4) if out is None else out
            for row, rows, grid in slices(m, 1, kernel):
                kernel.launch(grid, src._part(row, 0, (rows, n))._arg, pg._arg, pb._arg,
                              dst._part(row, 0, (rows, n))._arg, rows, n, src.pitch, dst.pitch, float(eps))
            return self._download(dst) if out is None else out

    def swiglu(self, gate, up_proj, out=None):
        """Fused SwiGLU over matching 2D float32 matrices: silu(gate) * up_proj. out may equal gate or up_proj."""
        self._check("gate", gate, SWIGLU)
        self._check("up", up_proj, SWIGLU)
        if gate.shape != up_proj.shape:
            raise ValueError(f"gate has shape {gate.shape} but up has shape {up_proj.shape}")
        m, n = gate.shape
        total = m * n
        if total > MAX_SIZE:
            raise ValueError(f"swiglu element count {total} exceeds {MAX_SIZE}")
        inputs = [a for a in (gate, up_proj)
                  if not (isinstance(a, Matrix) and isinstance(out, Matrix) and (a.ptr, a.pitch) == (out.ptr, out.pitch))]
        self._check_out(out, (m, n), gate.dtype, *inputs)
        kernel = self._kernel("swiglu", gate.dtype, (SWIGLU[gate.dtype],))
        if 0 in (m, n):
            return np.empty((m, n), gate.dtype) if out is None else out
        with self._scratch() as held:
            pg = self._place_packed(held, gate)
            pu = self._place_packed(held, up_proj)
            direct = isinstance(out, Matrix) and out.pitch == n
            dst = out if direct else self._temp(held, (m, n), gate.dtype, 1)
            kernel.launch((up(total, kernel.tile_n), 1), pg._arg, pu._arg, dst._arg, total)
            if out is None:
                return self._download(dst)
            if not direct:
                self._copy(out, dst)
            return out

    def rope(self, x, cos, sin, out=None):
        """Rotary positional embedding (half-split / NeoX) on 2D float32 x (rows, dim).

        cos and sin have shape (seq_len, dim // 2); row r rotates with position r % seq_len. out may be x.
        """
        self._check("x", x, ROPE)
        self._check("cos", cos, ROPE)
        self._check("sin", sin, ROPE)
        rows, dim = x.shape
        if dim % 2:
            raise ValueError(f"rope requires an even column count, got {dim}")
        half = dim // 2
        if cos.shape != sin.shape or cos.shape[1] != half or cos.shape[0] < 1:
            raise ValueError(f"cos and sin must have matching shape (seq_len >= 1, {half}), got {cos.shape} and {sin.shape}")
        in_place = isinstance(x, Matrix) and isinstance(out, Matrix) and (x.ptr, x.pitch) == (out.ptr, out.pitch)
        self._check_out(out, (rows, dim), x.dtype, cos, sin, *([] if in_place else [x]))
        kernel = self._kernel("rope", x.dtype, (ROPE[x.dtype],))
        if 0 in (rows, dim):
            return np.empty((rows, dim), x.dtype) if out is None else out
        seq_len = cos.shape[0]
        with self._scratch() as held:
            src = self._place(held, x, 1)
            pc, ps = self._place_packed(held, cos), self._place_packed(held, sin)
            dst = self._temp(held, (rows, dim), x.dtype, 1) if out is None else out
            for row, count, grid in slices(rows, 1, kernel):
                if row % seq_len == 0:
                    kernel.launch(grid, src._part(row, 0, (count, dim))._arg, pc._arg, ps._arg,
                                  dst._part(row, 0, (count, dim))._arg, count, dim, src.pitch, dst.pitch, seq_len)
                else:
                    pos0 = row % seq_len
                    rem = min(count, seq_len - pos0)
                    kernel.launch((1, up(rem, kernel.tile_m)), src._part(row, 0, (rem, dim))._arg,
                                  pc._part(pos0, 0, (seq_len - pos0, half))._arg,
                                  ps._part(pos0, 0, (seq_len - pos0, half))._arg,
                                  dst._part(row, 0, (rem, dim))._arg, rem, dim, src.pitch, dst.pitch, seq_len - pos0)
                    if rem < count:
                        rest = count - rem
                        kernel.launch((1, up(rest, kernel.tile_m)), src._part(row + rem, 0, (rest, dim))._arg, pc._arg, ps._arg,
                                      dst._part(row + rem, 0, (rest, dim))._arg, rest, dim, src.pitch, dst.pitch, seq_len)
            return self._download(dst) if out is None else out

    def gemv(self, a, x, out=None):
        """Float32 matrix-vector product a @ x. a is (m, k); x is 1D (k,) or 2D (1, k).

        Returns a 1D (m,) NumPy array when out is None, or writes into out (Matrix of shape (1, m)).
        """
        self._check("a", a, GEMV)
        m, k = a.shape
        xv = self._as_row("x", x, k, GEMV)
        self._check_out(out, (1, m), a.dtype, a, xv)
        kernel = self._kernel("gemv", a.dtype, (GEMV[a.dtype],))
        if m == 0:
            return np.empty((0,), a.dtype) if out is None else out
        with self._scratch() as held:
            pa = self._place(held, a, 4)
            px = self._place(held, xv, 4)
            dst = self._temp(held, (1, m), a.dtype, 1) if out is None else out
            for row, rows, grid in slices(m, 1, kernel):
                kernel.launch(grid, pa._part(row, 0, (rows, k))._arg, px._arg,
                              dst._part(0, row, (1, rows))._arg, rows, k, pa.pitch)
            return self._download(dst).reshape(m) if out is None else out

    # Checks. They all run before anything is allocated.

    def _layout(self, shape, dtype, pitch, multiple):
        dtype = np.dtype(dtype)
        if dtype not in TYPES:
            raise TypeError(f"dtype is {dtype}, expected one of {', '.join(map(str, TYPES))}")
        shape = tuple(map(index, shape))
        if len(shape) != 2 or min(shape) < 0 or max(shape) > MAX_SIZE:
            raise ValueError(f"shape {shape} is not (rows, columns), each from 0 to {MAX_SIZE}")
        least = max(shape[1], 1)
        pitch = up(least, multiple) * multiple if pitch is None else index(pitch)
        if not least <= pitch <= MAX_PITCH:
            raise ValueError(f"pitch {pitch} is not between {least}, the row length, and {MAX_PITCH}")
        return shape, dtype, pitch

    def _check(self, name, x, types):
        if not isinstance(x, (np.ndarray, Matrix)):
            raise TypeError(f"{name} must be a NumPy array or a corpuscle.Matrix, not {type(x).__name__}")
        if x.dtype not in types:
            raise TypeError(f"{name} is {x.dtype}, expected {' or '.join(map(str, types))}")
        if len(x.shape) != 2 or max(x.shape) > MAX_SIZE:
            raise ValueError(f"{name} has shape {x.shape}, expected (rows, columns) up to {MAX_SIZE}")
        if isinstance(x, Matrix):
            if x.device is not self:
                raise ValueError(f"{name} belongs to another device")
            if not x.ptr and 0 not in x.shape:
                raise ValueError(f"{name} has been freed")

    def _check_out(self, out, shape, dtype, *inputs):
        if out is None:
            return
        if not isinstance(out, Matrix):
            raise TypeError(f"out must be a corpuscle.Matrix, not {type(out).__name__}")
        self._check("out", out, (dtype,))
        if out.shape != shape:
            raise ValueError(f"out has shape {out.shape}, expected {shape}")
        if any(isinstance(x, Matrix) and out._overlaps(x) for x in inputs):
            raise ValueError("out overlaps an input")

    def _kernel(self, operation, dtype, names):
        with self._current() as cuda:
            found = find_kernel(self._folder, names, self.sm)
            if not found:
                targets = sorted({b for name in names for b in builds(self._folder, name)})
                raise UnsupportedGPU(f"No {operation} kernel for {dtype} runs on {self.name} (sm_{self.sm}). "
                                     f"Built for: {', '.join(f'sm_{n}{a}' for n, a in targets) or 'nothing'}")
            if found not in self._kernels:
                self._kernels[found] = Kernel(cuda, self._folder, *found)
            return self._kernels[found]

    # Driver calls

    @contextmanager
    def _current(self):
        """Use this device's context, whichever thread this is, and then restore the caller's."""
        with self._lock:
            cuda = self._cuda
            if not cuda:
                raise RuntimeError("the device is closed")
            cuda("cuCtxPushCurrent_v2", cuda.ctx)
            try:
                yield cuda
            finally:
                cuda.lib.cuCtxPopCurrent_v2(c.byref(c.c_void_p()))

    @contextmanager
    def _scratch(self):
        """Yield a list of pointers. Wait for the GPU, then free them, also after an error."""
        with self._current() as cuda:
            held = []
            try:
                yield held
                cuda("cuEventRecord", cuda.events[1], None)
                cuda("cuEventSynchronize", cuda.events[1])
            except BaseException:
                cuda.lib.cuCtxSynchronize()
                raise
            finally:
                for p in held:  # A failure here would only hide the one that caused it.
                    cuda.lib.cuMemFree_v2(p)

    def _alloc(self, size):
        p = c.c_void_p()
        self._cuda("cuMemAlloc_v2", c.byref(p), c.c_size_t(max(size, 16)))
        return p.value

    def _free(self, matrix):
        with self._lock:
            if self._owned.get(matrix.ptr) is matrix:
                with self._current() as cuda:
                    del self._owned[matrix.ptr]
                    ptr, matrix.ptr = matrix._arg, 0
                    cuda.free(ptr)
            matrix.ptr = 0

    def _temp(self, held, shape, dtype, multiple):
        shape, dtype, pitch = self._layout(shape, dtype, None, multiple)
        ptr = self._alloc(shape[0] * pitch * dtype.itemsize)
        held.append(c.c_void_p(ptr))
        return Matrix(self, ptr, shape, dtype, pitch)

    def _as_row(self, name, x, cols, types):
        if isinstance(x, np.ndarray) and x.ndim == 1:
            if x.dtype not in types:
                raise TypeError(f"{name} is {x.dtype}, expected {' or '.join(map(str, types))}")
            if x.shape[0] != cols:
                raise ValueError(f"{name} has length {x.shape[0]}, expected {cols}")
            return x.reshape(1, cols)
        self._check(name, x, types)
        if x.shape != (1, cols):
            raise ValueError(f"{name} has shape {x.shape}, expected (1, {cols})")
        return x

    def _place_packed(self, held, x):
        if isinstance(x, Matrix) and 0 not in x.shape and x.pitch == x.shape[1]:
            return x
        matrix = self._temp(held, x.shape, x.dtype, 1)
        self._copy(matrix, x)
        return matrix

    def _place(self, held, x, multiple):
        """Put x on the GPU if it is not there. An empty view may have no address, so it gets one."""
        if isinstance(x, Matrix) and 0 not in x.shape:
            return x
        matrix = self._temp(held, x.shape, x.dtype, multiple)
        self._copy(matrix, x)
        return matrix

    def _download(self, matrix):
        out = np.empty(matrix.shape, matrix.dtype)
        self._copy(out, matrix)
        return out

    def _copy(self, dst, src):
        """Copy between matrices, NumPy arrays or both. CUDA tells host and device addresses apart by itself."""
        rows, cols = src.shape
        size = src.dtype.itemsize
        if 0 in (rows, cols):
            return
        if isinstance(src, np.ndarray):
            src = np.ascontiguousarray(src)
        (to, to_pitch), (start, pitch) = [(x.ptr, x.pitch * size) if isinstance(x, Matrix) else (x.ctypes.data, cols * size)
                                          for x in (dst, src)]
        if rows == 1 or to_pitch == pitch == cols * size:
            self._cuda("cuMemcpy", c.c_uint64(to), c.c_uint64(start), c.c_size_t(rows * cols * size))
            return
        unified = 4  # CU_MEMORYTYPE_UNIFIED
        box = _Memcpy2D(srcMemoryType=unified, srcDevice=start, srcPitch=pitch, dstMemoryType=unified, dstDevice=to,
                        dstPitch=to_pitch, WidthInBytes=cols * size, Height=rows)
        self._cuda("cuMemcpy2DUnaligned_v2", c.byref(box))
