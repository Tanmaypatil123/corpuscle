<p align="center">
  <img src="docs/hero.png" alt="A folded protein with glowing compute tiles at its core, turning a stream of cells into an ordered grid" width="100%">
</p>

# Corpuscle

[![CI](https://github.com/Tanmaypatil123/corpuscle/actions/workflows/ci.yml/badge.svg)](https://github.com/Tanmaypatil123/corpuscle/actions/workflows/ci.yml)

**Write NVIDIA GPU kernels in [Blood](https://blood-lang.org/), from portable loads and stores to Blackwell tensor cores.**

Corpuscle is an experimental kernel DSL inspired by NVIDIA's [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute.html). You describe where tensor elements live and which threads own them. Blood specializes the kernel as it generates it, and MLIR and LLVM lower it to PTX.

- **Fast:** BF16 matrix multiplies reach 90–93% of cuBLAS on L4, A100, H100 and B200.
- **Built for each generation:** `mma.sync` on Ampere and Ada, WGMMA on Hopper, tcgen05 with two-block clusters on Blackwell.
- **Tested:** every kernel is checked against a reference on each GPU it targets, from the RTX 3060 to the B200.
- **Easy to install:** a 0.4 MB wheel runs the kernels with only an NVIDIA driver. To build them, one command fetches the whole toolchain.

[Quick start](#quick-start) · [Kernels](#kernels) · [From CuTe to Corpuscle](#from-cute-to-corpuscle) · [Limits](#limits) · [Benchmarks](docs/benchmarks.md) · [Design notes](docs/design.md)

## Results

| GPU | transpose GB/s | gemm_fma | gemm_mma | wgmma or paired tcgen05 | cuBLAS | Share of cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | 317 | 7.6 | 26 | — | — | — |
| Tesla T4 | 178 | 5.5 | — | — | — | — |
| L4 | 227 | 13.5 | 81 | — | 87 | 93% |
| A100-SXM4-40GB | 1,257 | 16.2 | 269 | — | 294 | 91% |
| H100 80GB HBM3 | 2,780 | 40 | 435 | 838 | 902 | 93% |
| B200 | 4,875 | 40 | 476 | 1,941 | 2,159 | 90% |

BF16 8192³ products in TFLOP/s, except `gemm_fma`, which is FP32 2048³. The transpose is FP32 8192². cuBLAS is `torch.matmul` on the same GPU in the same container. [Methods and more measurements](docs/benchmarks.md) · [Raw data](benchmarks/results/kernels.json)

FP8 products reach 1,647 TFLOP/s on the H100 and 3,444 on the B200, about twice the BF16 rate.

`fa4_bf16` is a FlashAttention-4 forward pass for Blackwell. On a B200 with 32,768 tokens and 8 heads it reaches 1,195 TFLOP/s, against 1,384 for the authors' own kernel and 400 for PyTorch 2.16. With a causal mask that is 1,156, 1,425 and 345. [Details](docs/benchmarks.md#flashattention-4-on-the-b200)

## What a kernel looks like

The core of a tiled transpose, from [tensor.blood](kernel/tensor.blood). Each block reads one 32 × 32 tile into shared memory and writes it back out with rows and columns swapped. The views work out every address.

```blood
let input = local_tile(mut k, src, tile, [by, bx])?
let normal = make_tensor(mut k, smem, .F32, corpuscle.layout.row_major(shape)?, corpuscle.gpu.PLAIN)?
let transposed = make_tensor(mut k, smem, .F32, corpuscle.layout.col_major(shape)?, corpuscle.gpu.PLAIN)?

let load = local_partition(mut k, input, threads, tid)?
let stage = local_partition(mut k, normal, threads, tid)?
let inside = predicates(mut k, load, [rows, cols])?
copy_if(mut k, inside, load, stage)?   // global to shared, skipping elements past the edge
k.barrier()
```

After the barrier, the same shared memory is read through `transposed`. That change of layout is the transpose.

## How it works

```mermaid
flowchart LR
    A[Kernel in Blood] --> B[MLIR<br/>LLVM and NVVM dialects] --> C[LLVM IR] --> D[PTX] --> E[cubin] --> F[CUDA Driver API]
```

## Quick start

You don't need to install LLVM, MLIR or the CUDA toolkit.

| Goal | You need |
| --- | --- |
| [Run the kernels](#run-the-kernels) | Python 3.10+, and an NVIDIA GPU with its driver |
| [Write kernels in your own Blood project](#use-it-from-blood) | Blood 0.0.26, plus the tools below to compile the output |
| [Build or change kernels](#build-or-change-kernels) | [pixi](https://pixi.sh), and a C compiler for Blood to link with. No GPU |

### Run the kernels

Install the wheel from the [latest release](https://github.com/Tanmaypatil123/corpuscle/releases). It holds compiled kernels for every GPU generation, and the same file works on Windows and Linux.

```sh
pip install https://github.com/Tanmaypatil123/corpuscle/releases/download/v0.0.6/corpuscle-0.0.6-py3-none-any.whl
corpuscle list    # every kernel and its GPU targets
corpuscle test    # check and time the ones your GPU supports
```

Launch one from Python:

```python
import numpy as np
from corpuscle import KERNELS
from corpuscle.gpu_test import Cuda, Kernel

cuda = Cuda()
transpose = Kernel(cuda, KERNELS, "transpose", f"sm_{cuda.sm}")

rows, cols = 1000, 3000
x = np.random.rand(rows, cols).astype(np.float32)
src, dst = cuda.upload(x), cuda.upload(np.empty((cols, rows), np.float32))

# One block per 32 x 32 tile.
transpose.launch(((cols + 31) // 32, (rows + 31) // 32), src, dst, rows, cols)
y = cuda.download(dst, np.empty((cols, rows), np.float32))
assert (y == x.T).all()
```

[gpu_test.py](corpuscle/gpu_test.py) shows the arguments of every other kernel. There is also a [simpler way](#call-the-kernels-from-python).

### Call the kernels from Python

`Device` picks the best kernel for your GPU, works out the grid and frees what it allocates. It is in the wheel from v0.0.4 on.

```python
import numpy as np
import corpuscle

a, b = [np.random.rand(1000, 1000).astype(np.float16) for _ in range(2)]
with corpuscle.Device() as gpu:
    c = gpu.matmul(a, b)                            # NumPy in, NumPy out
    with gpu.upload(a) as x, gpu.upload(b) as y, gpu.empty(c.shape, np.float16) as z:
        gpu.matmul(x, y, out=z)                     # stays on the GPU
```

`transpose`, `softmax`, `rmsnorm`, `layernorm`, `swiglu`, `rope`, and `gemv` work the same way, and `view` wraps memory that PyTorch or CuPy owns. `uint16` holds BF16 bits. `matmul_fp8(a, bt)` takes E4M3 bits as `uint8`, with b already transposed. [api.py](corpuscle/api.py) documents the rest.

### Use it from Blood

Add the DSL to a project made with `blood new`:

```sh
blood pkg add github:Tanmaypatil123/corpuscle@v0.0.6 --path kernel --name corpuscle --caps=.Env,.Stdio
```

This program prints a vector-add kernel as MLIR:

```blood
namespace my_kernels

pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {
    let k = corpuscle.begin(corpuscle.layout(128, 4))
    let a = corpuscle.tensor("a")
    let b = corpuscle.tensor("b")
    let out = corpuscle.tensor("out")
    for v in 0..4 {
        let lane = k.partition(v)
        let sum = k.add(k.load(a, lane), k.load(b, lane))
        k.store(out, lane, sum)
        k.end_partition(lane)
    }
    std.sys.Stdio.write_out(k.finish())?
}
```

[Use Corpuscle from a Blood project](docs/blood.md) goes from an empty folder to a kernel running on your GPU, and covers the finished kernels, versions and common errors.

### Build or change kernels

Install [pixi](https://pixi.sh), then run this in the repository:

```sh
pixi run check    # type-check and test the DSL
pixi run build    # compile every kernel into build/kernels
pixi run test     # test them on your GPU
```

The first run downloads Blood, MLIR, LLVM and `ptxas` into the repository folder, at the versions pinned in [get_blood.py](tools/get_blood.py) and [pixi.lock](pixi.lock). Nothing is installed system-wide. Delete `.pixi` and `.toolchain` to remove it all.

| Platform | Also needs |
| --- | --- |
| Linux x86-64 and arm64, glibc 2.27+ | Clang 16+ |
| Windows 10/11 x86-64 | LLVM's Clang, Visual Studio C++ Build Tools, and 6 GB of disk space |

macOS is not supported, because NVIDIA has no driver or `ptxas` for it.

`pixi run bench` builds and times the original vector-add example. Add `--compile-only` to skip the GPU. `pixi task list` shows every command, and `pixi run python <script>` runs any other script with the tools on PATH.

The [native Blood launcher](docs/benchmarks.md#native-blood-vs-python-launch-overhead) also needs `cuda.lib` from the CUDA toolkit.

<details>
<summary><b>Test on cloud GPUs with Modal</b></summary>

This needs a [Modal](https://modal.com) account and starts billed GPU containers. Build the kernels first.

```sh
pip install modal numpy
export MODAL_PROFILE=your-profile    # PowerShell: $env:MODAL_PROFILE = "your-profile"
python tools/modal_test.py --folders build/kernels --gpus T4 L4 A100 H100 B200
```

</details>

<details>
<summary><b>Tune a GEMM for a GPU</b></summary>

`tune.py` searches for a GEMM's block height, stages, launch order and copy spacing. It interleaves the candidates, drops slow ones early, checks the winner's results and prints the line for `build_kernels.py`. With `--gpu` it starts a billed Modal container and needs the `modal` package.

```sh
pixi run tune gemm_mma_f16 sm_86 --local
pixi run tune gemm_mma_f16 sm_80 --gpu A100
```

</details>

## Kernels

| Kernel | Targets | Hardware used |
| --- | --- | --- |
| `transpose` | sm_75 and later | Bank-conflict-free swizzled shared-memory tile with interior fast path |
| `gemm_fma` | sm_75 and later | FP32 multiply-add, 8 × 8 accumulators per thread, double-buffered shared memory |
| `gemm_mma_f16`, `gemm_mma_bf16` | sm_80 and later | `mma.sync`, `ldmatrix`, `cp.async` staging, XOR swizzles |
| `gemm_mma_i8` | sm_80 and later | INT8 inputs and exact INT32 results, through `mma.sync` and `prmt` |
| `gemm_wgmma_f16`, `gemm_wgmma_bf16` | sm_90a | Warpgroup MMA, TMA copies, mbarrier ring |
| `gemm_wgmma_fp8` | sm_90a | FP8 E4M3 inputs, FP32 accumulation, BF16 result |
| `gemm_tcgen05_fp8`, `gemm_tcgen05_pair_fp8` | sm_100a | The same on Blackwell, with one block or two |
| `gemm_tcgen05_f16`, `gemm_tcgen05_bf16` | sm_100a | tcgen05 MMA, tensor memory, TMA copies, mbarrier ring |
| `gemm_tcgen05_pair_f16`, `gemm_tcgen05_pair_bf16` | sm_100a | The same with two-block clusters, where one block issues MMAs for both |
| `transpose_views` | sm_75 and later | `transpose` written with swizzled `corpuscle.tensor` views, without address arithmetic |
| `softmax` | sm_75 and later | Shared-memory single-pass cache (`n ≤ 1024`), two-pass online softmax (`n > 1024`), `exp2`, warp reductions |
| `rmsnorm`, `layernorm` | sm_75 and later | Block reductions, `rsqrt`, shared-memory row caching (`n ≤ 4096`), 128-bit vector loads and stores |
| `swiglu`, `rope`, `gemv_f32` | sm_75 and later | Fused `silu(gate) * up`, NeoX rotary embeddings, warp-reduced FP32 matrix-vector product |
| `transpose16` | sm_90 and later | `ldmatrix` and `stmatrix` |
| `chain_wgmma_f16`, `chain_wgmma_bf16` | sm_90a | (q·kᵀ)·v, with the inner product fed from registers. TMA loads and stores, one feeding warpgroup |
| `chain_tcgen05_f16`, `chain_tcgen05_bf16` | sm_100a | The same through tensor memory, with separate warps to feed, multiply and round |
| `fa4_f16`, `fa4_bf16` | sm_100a | FlashAttention-4: scores, softmax and output overlap, with optional causal masking |

The chain kernels are attention without the softmax. They exist to test those pieces with exact integer inputs, and have not been tuned or timed.

## From CuTe to Corpuscle

| CuTe idea | Here |
| --- | --- |
| Layout algebra & swizzles | [corpuscle.layout](kernel/layout.blood): compose, complement, divide, product, inverse, slice, `swizzle_{32b,64b,128b,transpose_32}` |
| Tensors, `local_tile`, `local_partition`, N-D `strided` | [corpuscle.tensor](kernel/tensor.blood): `View`, with the coordinates of each element carried along |
| Register fragments, `copy`, predicates | `Fragment` (`fill`, `map`, `map2`, `reduce`, `cast`), `copy_elements`, `copy_if`, `copy_async_16`, `predicates` |
| MMA accumulator partition | `Kernel.held` in [ops.blood](kernel/ops.blood) gives the row and column of each accumulator |
| Producer and consumer barriers | `Pipe` and `Stage`: `acquire`, `ready`, `release` |
| Control flow, math, collectives, atomics, TMA stores | [gpu.blood](kernel/gpu.blood) and [ops.blood](kernel/ops.blood): `when_else`, `while_do`, 128-bit vector loads/stores, activations, warp/block reductions, atomics |

## Repository map

```text
kernel/          The DSL and every kernel, in Blood
runtime/         Native launcher, in Blood
corpuscle/       Python package: the wheel's command, launcher and GPU tests
tools/           Build, tune and test on cloud GPUs
benchmarks/      Comparisons with CuTe, FlashAttention-4 and Python, with raw results
docs/            Benchmark methods and design notes
```

| Look in | For |
| --- | --- |
| [gpu.blood](kernel/gpu.blood) | Typed kernel builder |
| [layout.blood](kernel/layout.blood), [tensor.blood](kernel/tensor.blood), [ops.blood](kernel/ops.blood) | Layouts, tensor views and hardware operations |
| [kernels.blood](kernel/kernels.blood), [parts.blood](kernel/parts.blood), [nn.blood](kernel/nn.blood) | Transpose and GEMMs, softmax and attention building blocks, RMSNorm, LayerNorm, SwiGLU, RoPE and FP32 GEMV |
| [int8.blood](kernel/int8.blood), [attention.blood](kernel/attention.blood) | INT8 operands and results, and FlashAttention-4 |
| [main.blood](kernel/main.blood), [build_kernels.py](tools/build_kernels.py) | Where a new kernel gets its name, and the GPUs it is built for |
| [gpu_test.py](corpuscle/gpu_test.py) | How each kernel is launched and checked |
| [pixi.toml](pixi.toml), [ci.yml](.github/workflows/ci.yml) | Pinned tools and commands, and the CI that builds and releases |

## Limits

- This is not all of CuTe. Layouts are static and unsigned, without negative strides, and overlapping or non-injective inputs that CuTe accepts are sometimes rejected.
- There are no multi-GPU kernels or clusters larger than two blocks, FP8 E5M2, FP8 scaling, sparse MMA or convolutions.
- `transpose_views` matches the handwritten transpose on the RTX 3060, T4, L4, A100 and H100 (within 0.5%), and is about 4% slower on B200. The GEMMs still compute their own addresses.
- GEMM needs row-major matrices with 16-byte aligned `a` and `b` and pitches that are multiples of 8. It computes c = a·b, without alpha, beta or transposes.
- INT8 and FP8 GEMMs need row pitches that are multiples of 16. FP8 reads b by columns, so pass it transposed.
- `fa4` only computes the forward pass, with head dimension 128 and scale 1/√128. Dropout, other masks, grouped heads and gradients are missing, and q·k must stay within 2²⁵. In our measurements it is 4% to 19% slower than the authors' kernel from 8,192 tokens up.
- Results whose rows are not 16-byte aligned are stored more slowly.

## Releasing

CI checks and compiles every kernel on Linux and Windows, then installs the wheel on several systems. It has no GPU, so run `pixi run test` before a release. To publish one, set the version in [package.blood](kernel/package.blood) and create a release on GitHub with a new tag such as `v0.0.6`, or push the tag. CI builds that version and attaches the wheel and `kernels.zip`. Then update the version in the install commands above and in [docs/blood.md](docs/blood.md).

## Roadmap

- [x] Layout algebra, tensor views, register fragments and guarded copies
- [x] GEMMs on Ampere, Ada, Hopper and Blackwell tensor cores, with two-block clusters
- [x] Attention building blocks: softmax math, warp reductions, TMA stores, and MMA inputs from registers and tensor memory
- [x] Autotuning
- [x] Native Blood launcher for vector addition
- [x] FlashAttention-4 forward pass
- [x] Runtime with general argument lists and streams, and a startup benchmark
- [x] Vector addition on five Modal GPUs
- [x] INT8 matrix multiplication
- [x] One-command toolchain, and a wheel that needs no compiler
- [ ] Bring the FlashAttention-4 kernel level with the authors' on long sequences.
- [x] FP8 matrix multiplication for Hopper and Blackwell
- [x] Python API

## License

[MIT](LICENSE)
