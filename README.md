<p align="center">
  <img src="docs/hero.png" alt="A folded protein with glowing compute tiles at its core, turning a stream of cells into an ordered grid" width="100%">
</p>

# Hemoglobin

**Write NVIDIA GPU kernels in [Blood](https://blood-lang.org/), from portable loads and stores to Blackwell tensor cores.**

Hemoglobin is an experimental kernel DSL inspired by NVIDIA's [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute.html). You describe where tensor elements live and which threads own them. Blood specializes the kernel as it generates it, and MLIR and LLVM lower it to PTX.

- **Fast:** BF16 matrix multiplies reach 88–93% of cuBLAS on L4, A100, H100 and B200.
- **Built for each generation:** `mma.sync` on Ampere and Ada, WGMMA on Hopper, tcgen05 with two-block clusters on Blackwell.
- **Tested:** every kernel is checked against a reference on each GPU it targets, from the RTX 3060 to the B200.

[Quick start](#quick-start) · [Kernels](#kernels) · [From CuTe to Hemoglobin](#from-cute-to-hemoglobin) · [Limits](#limits) · [Benchmarks](docs/benchmarks.md) · [Design notes](docs/design.md)

## Results

| GPU | transpose GB/s | gemm_fma | gemm_mma | wgmma or paired tcgen05 | cuBLAS | Share of cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | 300 | 1.13 | 27 | — | — | — |
| Tesla T4 | 178 | 0.87 | — | — | — | — |
| L4 | 227 | 2.16 | 79 | — | 85 | 93% |
| A100-SXM4-40GB | 807 | 4.72 | 271 | — | 296 | 91% |
| H100 80GB HBM3 | 1,778 | 8.15 | 438 | 715 | 811 | 88% |
| B200 | 1,993 | 9.10 | 479 | 1,935 | 2,161 | 90% |

BF16 8192³ products in TFLOP/s, except `gemm_fma`, which is FP32 2048³. The transpose is FP32 8192². cuBLAS is `torch.matmul` on the same GPU in the same container. [Methods and more measurements](docs/benchmarks.md) · [Raw data](benchmarks/kernels.json)

`fa4_bf16` is a FlashAttention-4 forward pass for Blackwell. On a B200 with 32,768 tokens and 8 heads it reaches 1,195 TFLOP/s, against 1,384 for the authors' own kernel and 400 for PyTorch 2.16. With a causal mask that is 1,156, 1,425 and 345. [Details](docs/benchmarks.md#flashattention-4-on-the-b200)

## What a kernel looks like

The core of a tiled transpose, from [tensor.blood](kernel/tensor.blood). Each block reads one 32 × 32 tile into shared memory and writes it back out with rows and columns swapped. The views work out every address.

```blood
let input = local_tile(mut k, src, tile, [by, bx])?
let normal = make_tensor(mut k, smem, .F32, hg.layout.row_major(shape)?, hg.gpu.PLAIN)?
let transposed = make_tensor(mut k, smem, .F32, hg.layout.col_major(shape)?, hg.gpu.PLAIN)?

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

What to install depends on what you want to do.

| Goal | You need |
| --- | --- |
| Run kernels someone else built | An NVIDIA driver, Python and NumPy |
| Build or change kernels | Also Blood 0.0.26, MLIR and LLVM 23.1.8 with NVPTX, and `ptxas` from CUDA 13.1 |
| Build the native Blood launcher | Also `cuda.lib` from the CUDA toolkit and Visual Studio C++ Build Tools |
| Test on cloud GPUs | Also the `modal` package and an account |

### Run prebuilt kernels

`python build_kernels.py --package` writes `build/kernels.zip`, about 0.4 MB, with the compiled kernels for every GPU generation and the test program. Unpack it on any machine with a supported GPU and run this in the folder.

```powershell
python gpu_test.py kernels
```

### Build them yourself

Put the tools on PATH. On the development Windows machine, this does it.

```powershell
. "$HOME\Documents\Codex\hg23\Activate.ps1"
```

Build every kernel, then test the ones your GPU supports.

```powershell
python build_kernels.py
python gpu_test.py build/kernels
```

Check the DSL itself, without a GPU.

```powershell
Push-Location kernel
blood check
blood test
Pop-Location
```

Run the original vector-add example. `--compile-only` assembles all six targets without a GPU.

```powershell
python bench.py --all-targets
```

<details>
<summary><b>Test on cloud GPUs with Modal</b></summary>

This needs the `modal` package and starts billed GPU containers.

```powershell
$env:MODAL_PROFILE = "your-profile"
python modal_test.py --folders build/kernels --gpus T4 L4 A100 H100 B200
```

</details>

<details>
<summary><b>Tune a GEMM for a GPU</b></summary>

`tune.py` searches for a GEMM's block height, stages, launch order and copy spacing. It interleaves the candidates, drops slow ones early, checks the winner's results and prints the line for `build_kernels.py`. With `--gpu` it starts a billed Modal container.

```powershell
python tune.py gemm_mma_f16 sm_86 --local
python tune.py gemm_mma_f16 sm_80 --gpu A100
```

</details>

## Kernels

| Kernel | Targets | Hardware used |
| --- | --- | --- |
| `transpose` | sm_75 and later | Shared-memory tile |
| `gemm_fma` | sm_75 and later | FP32 multiply-add, shared-memory tiles |
| `gemm_mma_f16`, `gemm_mma_bf16` | sm_80 and later | `mma.sync`, `ldmatrix`, `cp.async` staging, XOR swizzles |
| `gemm_mma_i8` | sm_80 and later | INT8 inputs and exact INT32 results, through `mma.sync` and `prmt` |
| `gemm_wgmma_f16`, `gemm_wgmma_bf16` | sm_90a | Warpgroup MMA, TMA copies, mbarrier ring |
| `gemm_tcgen05_f16`, `gemm_tcgen05_bf16` | sm_100a | tcgen05 MMA, tensor memory, TMA copies, mbarrier ring |
| `gemm_tcgen05_pair_f16`, `gemm_tcgen05_pair_bf16` | sm_100a | The same with two-block clusters, where one block issues MMAs for both |
| `transpose_views` | sm_75 and later | `transpose` written with `hg.tensor` views, without address arithmetic |
| `softmax` | sm_75 and later | `exp2`, warp-wide shuffles and reductions |
| `transpose16` | sm_90 and later | `ldmatrix` and `stmatrix` |
| `chain_wgmma_f16`, `chain_wgmma_bf16` | sm_90a | (q·kᵀ)·v, with the inner product fed from registers. TMA loads and stores, one feeding warpgroup |
| `chain_tcgen05_f16`, `chain_tcgen05_bf16` | sm_100a | The same through tensor memory, with separate warps to feed, multiply and round |
| `fa4_f16`, `fa4_bf16` | sm_100a | FlashAttention-4: scores, softmax and output overlap, with optional causal masking |

The chain kernels are attention without the softmax. They exist to test those pieces with exact integer inputs, and have not been tuned or timed.

## From CuTe to Hemoglobin

| CuTe idea | Here |
| --- | --- |
| Layout algebra | [hg.layout](kernel/layout.blood): compose, complement, divide, product, inverse, slice |
| Tensors, `local_tile`, `local_partition`, identity tensor | [hg.tensor](kernel/tensor.blood): `View`, with the coordinates of each element carried along |
| Register fragments, `copy`, predicates | `Fragment`, `copy_elements`, `copy_if`, `predicates` |
| MMA accumulator partition | `Kernel.held` in [ops.blood](kernel/ops.blood) gives the row and column of each accumulator |
| Producer and consumer barriers | `Pipe` and `Stage`: `acquire`, `ready`, `release` |
| Math, warp reductions, named barriers, TMA stores | [ops.blood](kernel/ops.blood) |

## Repository map

| Path | Contents |
| --- | --- |
| [kernel/gpu.blood](kernel/gpu.blood) | Typed kernel builder |
| [kernel/layout.blood](kernel/layout.blood), [tensor.blood](kernel/tensor.blood), [ops.blood](kernel/ops.blood) | Layouts, tensor views and hardware operations |
| [kernel/kernels.blood](kernel/kernels.blood), [parts.blood](kernel/parts.blood) | Transpose and GEMMs, then softmax and the attention building blocks |
| [kernel/int8.blood](kernel/int8.blood), [attention.blood](kernel/attention.blood) | INT8 operands and results, and FlashAttention-4 |
| [runtime/](runtime/main.blood) | Native Blood launcher with streams and general argument lists |
| [build_kernels.py](build_kernels.py), [gpu_test.py](gpu_test.py), [modal_test.py](modal_test.py), [tune.py](tune.py), [fa4_compare.py](fa4_compare.py) | Build, test, tune, and compare with the FA4 authors' kernel |
| [docs/](docs/benchmarks.md) | [Benchmarks](docs/benchmarks.md) and [design notes](docs/design.md) |

## Limits

- This is not all of CuTe. Layouts are static and unsigned, without negative strides, and overlapping or non-injective inputs that CuTe accepts are sometimes rejected.
- There are no multi-GPU kernels or clusters larger than two blocks, FP8 types, sparse MMA or convolutions.
- `transpose_views` matches the handwritten transpose on the RTX 3060, T4, L4 and A100, and is about 7% slower on H100 and 9% on B200. The GEMMs still compute their own addresses.
- GEMM needs row-major matrices with 16-byte aligned `a` and `b` and pitches that are multiples of 8. It computes c = a·b, without alpha, beta or transposes.
- INT8 GEMM needs row pitches that are multiples of 16.
- `fa4` only computes the forward pass, with head dimension 128 and scale 1/√128. Dropout, other masks, grouped heads and gradients are missing, and q·k must stay within 2²⁵. In our measurements it is 4% to 19% slower than the authors' kernel from 8,192 tokens up.
- Results whose rows are not 16-byte aligned are stored more slowly.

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
- [ ] Bring the FlashAttention-4 kernel level with the authors' on long sequences.
- [ ] Add FP8 matrix multiplication for Hopper and Blackwell.
