# Hemoglobin

Hemoglobin is an experimental [Blood](https://blood-lang.org/) DSL for writing NVIDIA GPU kernels. Inspired by [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute.html), it uses layouts to describe where tensor elements live and which threads operate on them.

**First working example** — [Vector addition in Blood](kernel/main.blood) runs on NVIDIA GPUs through a [small staged API](kernel/hg.blood). Blood emits textual MLIR in the LLVM and NVVM dialects. The [native Blood runtime](runtime/main.blood) and the [Python harness](bench.py) can both launch the compiled kernel through the CUDA Driver API.

## Run locally

Use Blood 0.0.26, MLIR and LLVM 23.1.8 with NVPTX, CUDA 13.1 including `ptxas`, and Python with NumPy. On the development Windows machine, start in the repository root and activate the local tools. Elsewhere, put the same tools on PATH and skip the first command.

```powershell
. "$HOME\Documents\Codex\hg23\Activate.ps1"
Push-Location kernel
blood check
blood test
Pop-Location
python bench.py --all-targets
```

Use `python bench.py` for only the first visible GPU or `python bench.py --compile-only` to assemble all six targets without a GPU. The harness writes MLIR, LLVM IR, PTX and cubins under `build/`. GPU runs also write `build/results.json`. Each run regenerates these files.

## Native Blood vs Python launch overhead

[Blood FFI bindings](runtime/driver.blood) call the CUDA driver directly. [The Blood launch loop](runtime/launch.blood) manages buffers, events, validation and synchronization. A [small C helper](runtime/abi.c) provides a monotonic clock and stable storage for the four kernel arguments. The native executable runs without Python once built.

On Windows x64, install Visual Studio C++ Build Tools with the Windows SDK and set `CUDA_PATH` to a toolkit containing `lib\x64\cuda.lib`. Activate the Blood and LLVM tools as above. Run from the repository root.

```powershell
python launch_bench.py --rounds 10
```

This [comparison](launch_bench.py) builds one cubin for device 0, checks its SHA-256 throughout, builds the release launcher and writes `build/launch.json`. For a standalone rerun with the generated `vector_add.mlir` header and matching `vector_add.cubin` in place, use the following commands.

```powershell
Push-Location build
.\runtime.exe
Pop-Location
```

### RTX 3060 results

Median CPU enqueue times in microseconds per launch. The percentages measure the reduction relative to Python 3.14.6 using a pre-bound ctypes function with preallocated arguments. [Raw samples and quartiles](benchmarks/rtx3060-launch.json) include all ten rounds.

| Elements | Launches per batch | Blood | Python | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 3.60 | 4.70 | 23.4% |
| 1,048,576 | 1 | 3.60 | 4.50 | 20.0% |
| 16,777,216 | 1 | 3.70 | 5.20 | 28.8% |
| 512 | 32 | 4.38 | 5.39 | 18.6% |
| 1,048,576 | 32 | 3.13 | 3.84 | 18.6% |
| 16,777,216 | 32 | 3.46 | 4.34 | 20.3% |

The host spends less time submitting work in Blood. For the largest vector in batches of 32, synchronized wall time was almost identical at 608.07 µs per launch in Blood and 607.87 µs in Python. The GPU can execute earlier launches while the CPU queues more work.

Each round ran both launchers in separate processes, alternating order. Both verified all nine lengths and a guard tile against the same deterministic inputs. Each timed size used 32 warm-up launches, then 20 samples per batch size per process. The table pools 200 samples per cell.

- CPU enqueue time spans the launch loop on an initially synchronized queue. It includes host loop and driver costs, including any blocking.
- Synchronized wall time extends that interval through the final context synchronization.
- A separate batch records CUDA-event elapsed time. It can include gaps between submissions for small kernels.
- Compilation, driver setup, allocation and transfers are outside timed loops. The setup field covers CUDA initialization through function lookup, excluding interpreter startup. Tests here used Windows with driver 610.88. Linux and Modal runs remain unverified.

## Local results

Windows, RTX 3060, driver 610.88. Each entry is the median of 11 CUDA-event batches of 50 launches after 20 warm-ups. Timing excludes compilation, allocations and host transfers. Effective throughput counts two FP32 reads and one FP32 write per element. It is a logical data rate, not a direct measurement of DRAM traffic.

| FP32 elements | [Run 1](benchmarks/rtx3060-run1.json) | [Run 2](benchmarks/rtx3060-run2.json) | Effective GB/s across runs |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 41.23 µs | 42.41 µs | 296.7–305.2 |
| 4,194,304 | 171.75 µs | 179.75 µs | 280.0–293.1 |
| 16,777,216 | 684.20 µs | 759.15 µs | 265.2–294.3 |

Both runs matched NumPy exactly for all nine input sizes and left the output guard tile intact. The zero-length case skips launch. The Blood generator build used the local compiler cache and took 238–275 ms. Emitting MLIR through assembling the sm_86 cubin took another 115–129 ms including process startup. Other GPU targets passed offline compilation only.

## CuTe DSL comparison on the RTX 3060

The [CuTe implementation](cute_vector.py) matches the Blood FP32 kernel's layout, unrolling and tail checks. [The paired harness](compare_cute.py) loads both cubins via the same CUDA Driver API. This compares the generated GPU programs. It excludes Python imports, compilation, transfers and application startup.

| Elements | Blood median (µs) | CuTe median (µs) | Median paired change in Blood time |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 41.16 | 41.13 | −0.12% |
| 4,194,304 | 160.87 | 159.18 | +0.45% |
| 16,777,216 | 641.44 | 634.32 | −0.05% |

Each median pools 90 batches across [run 1](benchmarks/cute-1.json), [run 2](benchmarks/cute-2.json) and [run 3](benchmarks/cute-3.json). Each run uses 30 warm-ups per kernel and 30 paired CUDA-event batches of 50 launches per kernel per size, alternating launch order. The last column takes the median of 100 × (Blood / CuTe − 1) within pairs, so it can differ from the ratio of the two pooled medians. The middle half of the paired differences spans zero at all sizes. Neither kernel consistently won.

Both kernels passed the same nine correctness cases. Each used 18 registers per thread. Disassembly showed eight global loads, four FP32 adds and four global stores per fully active thread in both kernels. CuTe used its bundled NVVM backend and Hemoglobin used LLVM NVPTX plus the local CUDA assembler. These numbers apply to these implementations and this device.

To repeat after activating the toolchain above, use Python 3.14 on Windows.

```powershell
python -m venv build\cute-env
build\cute-env\Scripts\python -m pip install "nvidia-cutlass-dsl[cu13]==4.9.1" "numpy==2.5.4"
build\cute-env\Scripts\python compare_cute.py
```

The latest run is saved to `build/comparison.json`. The recorded build times have different boundaries. Blood launches multiple command-line tools, while CuTe compiles in an already-running Python process.

## Kernel DSL and tensor-core GEMM

[hg.gpu](kernel/gpu.blood) is a typed kernel builder and [hg.layout](kernel/layout.blood) is a static layout algebra modelled on CuTe. A `Tensor` takes its strides from a layout, or from launch arguments for matrix pitches. [The kernels](kernel/kernels.blood) use each GPU generation's own hardware.

| CuTe idea | Here |
| --- | --- |
| Layout algebra | [hg.layout](kernel/layout.blood): compose, complement, divide, product, inverse, slice |
| Tensors, `local_tile`, `local_partition`, identity tensor | [hg.tensor](kernel/tensor.blood): `View`, with the coordinates of each element carried along |
| Register fragments, `copy`, predicates | `Fragment`, `copy_elements`, `copy_if`, `predicates` |
| MMA accumulator partition | `Kernel.held` in [ops.blood](kernel/ops.blood) gives the row and column of each accumulator |
| Producer and consumer barriers | `Pipe` and `Stage`: `acquire`, `ready`, `release` |
| Math, warp reductions, named barriers, TMA stores | [ops.blood](kernel/ops.blood) |

The chain kernels in [parts.blood](kernel/parts.blood) are attention without the softmax. They exist to test these pieces with exact integer inputs, and have not been tuned or timed.

| Kernel | Targets | Hardware used |
| --- | --- | --- |
| `transpose` | sm_75 and later | Shared-memory tile |
| `gemm_fma` | sm_75 and later | FP32 multiply-add, shared-memory tiles |
| `gemm_mma_f16`, `gemm_mma_bf16` | sm_80 and later | `mma.sync`, `ldmatrix`, `cp.async` staging, XOR swizzles |
| `gemm_wgmma_f16`, `gemm_wgmma_bf16` | sm_90a | Warpgroup MMA, TMA copies, mbarrier ring |
| `gemm_tcgen05_f16`, `gemm_tcgen05_bf16` | sm_100a | tcgen05 MMA, tensor memory, TMA copies, mbarrier ring |
| `gemm_tcgen05_pair_f16`, `gemm_tcgen05_pair_bf16` | sm_100a | The same with two-block clusters, where one block issues MMAs for both |
| `transpose_views` | sm_75 and later | `transpose` written with `hg.tensor` views, without address arithmetic |
| `softmax` | sm_75 and later | `exp2`, warp-wide shuffles and reductions |
| `transpose16` | sm_90 and later | `ldmatrix` and `stmatrix` |
| `chain_wgmma_f16`, `chain_wgmma_bf16` | sm_90a | (q·kᵀ)·v, with the inner product fed from registers. TMA loads and stores, one feeding warpgroup |
| `chain_tcgen05_f16`, `chain_tcgen05_bf16` | sm_100a | The same through tensor memory, with separate warps to feed, multiply and round |

```powershell
python build_kernels.py
python gpu_test.py build/kernels
$env:MODAL_PROFILE = "your-profile"
python modal_test.py --folders build/kernels --gpus T4 L4 A100 H100 B200
```

The Modal command needs the `modal` package and starts billed GPU containers.

`tune.py` searches for a GEMM's block height, stages, launch order and copy spacing. It interleaves the candidates, drops slow ones early, checks the winner's results and prints the line for `build_kernels.py`.

```powershell
python tune.py gemm_mma_f16 sm_80 --gpu A100
python tune.py gemm_mma_f16 sm_86 --local
```

### Results

TFLOP/s for BF16 8192³ products, FP32 2048³ for `gemm_fma`, and GB/s read plus written for an 8192² FP32 transpose. cuBLAS is `torch.matmul` in PyTorch 2.16 on the same GPU in the same container. The last column compares it with the fastest Hemoglobin kernel. [Raw results](benchmarks/kernels.json).

| GPU | transpose GB/s | gemm_fma | gemm_mma | wgmma or paired tcgen05 | cuBLAS | Share of cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | 300 | 1.13 | 27 | — | — | — |
| Tesla T4 | 178 | 0.87 | — | — | — | — |
| L4 | 227 | 2.16 | 79 | — | 85 | 93% |
| A100-SXM4-40GB | 807 | 4.72 | 271 | — | 296 | 91% |
| H100 80GB HBM3 | 1,778 | 8.15 | 438 | 715 | 811 | 88% |
| B200 | 1,993 | 9.10 | 479 | 1,935 | 2,161 | 90% |

- Each number is the median of 15 CUDA-event batches of 5 launches from one run. Modal can serve an H200 for an `H100` request, so check the recorded GPU name.
- Launching blocks in strips four tiles wide, so that neighbours share tiles in L2, raised Hopper from 442 to 648 TFLOP/s in one container. It made no difference on A100.
- On the B200 the paired kernel measured 1,935 TFLOP/s and the single-block one 1,876.
- Storing results in 16-byte words instead of 4-byte pairs mattered most for shallow products, as the table below shows. `gemm_mma` and `gemm_wgmma` first gather each block's tile in shared memory.
- Each GEMM passes 13 correctness cases. Integer products and rounding are compared bit for bit, with NaN-padded inputs and guarded outputs. They include k = 0, k = 8193, partial tiles, and aligned and unaligned output rows. Separate checks cover offsets and row strides past 2³¹ elements. The matching transpose check needs 17 GB and is skipped on the T4 and RTX 3060.

What `gemm_mma` gained from each change on an A100, for an FP16 8192³ product. Multiplying from registers with no copies, loads or barriers reached about 297 TFLOP/s in the same kernel.

| Version | TFLOP/s |
| --- | ---: |
| Three stages, fragments loaded just before use | 185 |
| Two stages, fragments loaded one step early | 231 |
| Three stages, copies spread between multiplies | 251 |
| Swizzled addresses computed once per block, and a copy every 4 multiplies instead of 8 | 271 |

Spreading copies with only two stages was slower (194), because the later ones arrived too late.

Time saved by wide stores on 8192 × 8192 FP16 results, with old and new kernels alternating in one container. These were measured before the `gemm_mma` changes above. The tcgen05 kernels changed similarly, from about 600 to 60 µs at k = 64.

| GPU and kernel | k = 64 | k = 512 | k = 2048 | k = 8192 |
| --- | ---: | ---: | ---: | ---: |
| L4 `gemm_mma` | 24% | 30% | 10% | 6% |
| A100 `gemm_mma` | 70% | 39% | 10% | 0% |
| H100 `gemm_mma` | 72% | 37% | 14% | 3% |
| H100 `gemm_wgmma` | 76% | 55% | 27% | 9% |
| B200 `gemm_mma` | 60% | 31% | 11% | 3% |

### Limits

- This is not all of CuTe. Layouts are static and unsigned, without negative strides, and overlapping or non-injective inputs that CuTe accepts are sometimes rejected.
- There are no multi-GPU kernels or clusters larger than two blocks, FP8 or INT8 types, sparse MMA or convolutions.
- `transpose_views` matches the handwritten transpose on the RTX 3060, T4, L4 and A100, and is about 7% slower on H100 and 9% on B200. The GEMMs still compute their own addresses.
- GEMM needs row-major matrices with 16-byte aligned `a` and `b` and pitches that are multiples of 8. It computes c = a·b, without alpha, beta or transposes.
- Results whose rows are not 16-byte aligned are stored more slowly.

## How a layout works

A layout maps a logical coordinate to an offset. For a matrix with shape (4, 4), changing the stride changes the view of the same 16 elements.

| View | Stride | Offset at (row, col) | Offset at (1, 2) |
| --- | --- | --- | --- |
| Row-major | (4, 1) | 4 * row + col | 6 |
| Column-major | (1, 4) | row + 4 * col | 9 |

A tensor pairs a storage reference with a layout. Tiling and partitioning create views without moving data. Explicit copies move values between global memory, shared memory and registers.

## Example — vector addition

The generator specializes four guarded operations per thread. The first draft supports a fixed three-buffer FP32 signature, a 32-bit length up to 2^31 − 1, and a compact thread-value layout.

```blood
pub fn vector_add() -> str {
    let tv = hg.layout(128, 4)
    let k = hg.begin(tv)
    let a = hg.tensor("a")
    let b = hg.tensor("b")
    let out = hg.tensor("out")
    for v in 0..tv.values {
        let lane = k.partition(v)
        let x = k.load(a, lane)
        let y = k.load(b, lane)
        let sum = k.add(x, y)
        k.store(out, lane, sum)
        k.end_partition(lane)
    }
    k.finish()
}
```

For a fixed value of `v`, consecutive threads access consecutive elements. Thread 0 gets offsets 0, 128, 256 and 384. Thread 1 gets 1, 129, 257 and 385. Launch with 128 threads per block and round the block count up to cover all elements. Skip the launch for an empty vector. The bounds check protects the final partial tile.

## Compiler design goals

1. **Stage the kernel in Blood.** Start with an explicit builder that records typed operations. Investigate function-body capture before committing to attribute syntax such as `@gpu.kernel`.
2. **Resolve layouts.** Specialize static tile sizes, compose layouts and check shape, alignment and memory-space constraints. Keep dynamic sizes as kernel arguments.
3. **Lower to MLIR.** Preserve tensor views, thread partitions, copies and matrix multiply-accumulate (MMA) operations until the compiler selects hardware instructions. Use the GPU, NVGPU and NVVM dialects where applicable.
4. **Generate PTX.** Translate to LLVM IR with GPU address spaces, kernel entry points and thread intrinsics. Use LLVM's NVPTX backend to emit PTX.
5. **Launch from Blood.** Use a C ABI bridge for the compiler and CUDA Driver API bindings for allocation, module loading, launches and synchronization.

Blood's own LLVM IR output is useful for inspecting host code. Device code needs separate lowering. Select the target per compilation. Use the CUDA device capability at runtime or an explicit target for offline builds.

## GPU testing on Modal

[Modal](https://modal.com/docs/guide/gpu) is the planned integration and benchmark environment. The local RTX 3060 is one smoke-test device. The DSL must support multiple NVIDIA GPU generations without requiring users to rewrite a kernel for each one.

| Proposed Modal GPU selector | Baseline target | Test focus |
| --- | --- | --- |
| `T4` | `sm_75` | Portable loads, stores and fallback paths |
| `A100` | `sm_80` | Ampere tensor cores and asynchronous copies |
| `L4` or `L40S` | `sm_89` | Ada layout and vectorization checks |
| `H100` | `sm_90` | Hopper baseline and optional specialized kernels |
| `B200` | `sm_100` | Blackwell baseline and optional specialized kernels |

The matrix is a test plan. See [NVIDIA compute capabilities](https://developer.nvidia.com/cuda-gpus) for the device mappings.

1. **Build once per environment.** Pin Linux builds of Blood, LLVM, MLIR and CUDA in a Modal image. Keep Windows host binaries out of the image. Python can orchestrate Modal jobs while kernel definitions stay in Blood.
2. **Request each GPU separately.** A fallback list only allocates one available GPU. Log the actual model, compute capability, driver and toolchain versions for each job.
3. **Specialize safely.** Select instructions by capability. Use explicit architecture-specific targets such as `sm_90a` for kernels that require them. Provide a portable path or a clear compile-time diagnostic. Key cached binaries by kernel, specialization parameters, target features and toolchain version.
4. **Verify before benchmarking.** Run identical seeded inputs and edge cases on each device. Compare against CPU references using dtype-specific tolerances. Record skips and failures separately. Report compile latency separately from warmed-up GPU timings.

## Toolchain

The layout library should require only Blood and CPU tests. For the compiler, use **LLVM and MLIR 23.1.8** from the [same stable release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.8). Keep the project toolchain separate from system Clang.

- Enable the MLIR project and the X86 and NVPTX targets. Include the development headers, libraries and CMake packages for both LLVM and MLIR.
- Check for `MLIRConfig.cmake`, `LLVMConfig.cmake`, `mlir-opt`, `mlir-translate` and `llc`. Confirm that `llc --version` lists NVPTX.
- Use a compatible NVIDIA driver and the CUDA toolkit for GPU tests. CUDA 13.1 is the initial local test target.

## Roadmap and acceptance tests

- [x] Launch the vector-add cubin from native Blood, verify results and compare CPU enqueue times against Python.
- [ ] Extend the runtime to arbitrary kernel signatures and explicit streams. Benchmark full process startup separately from CUDA initialization.

- [x] Implement shape, stride, coordinate and layout operations. Test composition, coalescing, logical division and products against enumerated offsets.
- [x] Add basic tensor handles and thread partitions. Verify that the example covers every offset from 0 through 511 exactly once.
- [x] Lower vector addition to PTX and compare GPU results with a CPU reference for lengths 0, 1, 511, 512 and 513.
- [x] Compare the Blood and CuTe DSL kernels with the same CUDA launcher on the RTX 3060.
- [ ] Run the same vector-add suite on multiple Modal GPU types and record per-device results.
- [x] Implement a tiled transpose with shared memory and block synchronization. Test rectangular matrices and edge tiles.
- [x] Add tiled copies, register fragments and Ampere MMA. Validate GEMM against a reference before benchmarking.
- [x] Add asynchronous pipelines, swizzles, Hopper WGMMA and Blackwell tcgen05.
- [x] Add two-block Blackwell clusters.
- [x] Add tensor views, partitions, register fragments and guarded copies. Prove them by enumeration and on every GPU.
- [x] Add the pieces of an attention kernel: softmax math, warp reductions, MMA inputs from registers and tensor memory, TMA stores and warp roles.
- [x] Add autotuning.
- [ ] Write a FlashAttention-4 kernel.
- [ ] Add more data types.

## References

[Blood compiler workflow](https://github.com/anomalyco/blood/blob/HEAD/docs/compiler-workflow.md) · [Blood FFI](https://github.com/anomalyco/blood/blob/HEAD/docs/guide/ffi.md) · [MLIR GPU dialect](https://mlir.llvm.org/docs/Dialects/GPU/) · [LLVM NVPTX guide](https://llvm.org/docs/NVPTXUsage.html)
