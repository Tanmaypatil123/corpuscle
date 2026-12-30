"""CuTe DSL counterpart to kernel/main.blood."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr


@cute.kernel
def vector_add(a: cute.Pointer, b: cute.Pointer, out: cute.Pointer, n: cutlass.Int32):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    tv = cute.make_layout((128, 4), stride=(1, 128))
    x = cute.make_tensor(a, cute.make_layout(n))
    y = cute.make_tensor(b, cute.make_layout(n))
    z = cute.make_tensor(out, cute.make_layout(n))
    for v in cutlass.range_constexpr(4):
        i = bid * 512 + tv((tid, v))
        if i < n:
            z[i] = x[i] + y[i]


@cute.jit
def launch(a: cute.Pointer, b: cute.Pointer, out: cute.Pointer, n: cutlass.Int32):
    vector_add(a, b, out, n).launch(grid=[(n+511)//512, 1, 1], block=[128, 1, 1])


def compile_cute():
    ptr = make_ptr(cutlass.Float32, 0, cutlass.AddressSpace.gmem, assumed_align=4)
    return cute.compile(launch, ptr, ptr, ptr, cutlass.Int32(512),
                        options="--dump-dir=. --keep-cubin --keep-ptx")
