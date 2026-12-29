# Hemoglobin

Hemoglobin is an experimental [Blood](https://blood-lang.org/) DSL for writing NVIDIA GPU kernels. Inspired by [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute.html), it uses layouts to describe where tensor elements live and which threads operate on them.

**First working example** — [Vector addition in Blood](kernel/main.blood) runs on NVIDIA GPUs through a [small staged API](kernel/hg.blood). Blood emits textual MLIR in the LLVM and NVVM dialects. Python drives the tools, launches the compiled kernel through the CUDA Driver API and checks results against NumPy.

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

## Next milestone — native Blood CUDA runtime

Both kernels currently use the same Python launcher. The next experiment will measure whether a native Blood launcher reduces host overhead for vector addition while keeping the GPU program fixed.

- [ ] Bind the CUDA Driver API through Blood FFI. Select a device, retain its primary context, load a cubin and resolve the kernel entry point. Report driver errors and release resources on success and failure.
- [ ] Allocate device buffers, transfer FP32 inputs, launch the existing vector-add cubin and copy the result back. Read the launch geometry from the generated kernel metadata. Skip empty inputs.
- [ ] Reproduce the nine existing correctness cases, including the output guard tile, without invoking Python in the Blood execution path.
- [ ] Compare Blood and Python launching the **same cubin** on the same GPU. Reuse buffers and alternate trial order. Measure CPU enqueue time, synchronized wall time and CUDA-event kernel time separately. Record cold startup and compilation outside the warm loop.
- [ ] Publish raw samples, medians and variability alongside the toolchain and GPU versions. Repeat on multiple Modal GPU types before drawing conclusions about host performance across devices.

## Roadmap and acceptance tests

- [ ] Implement shape, stride, coordinate and layout operations. Test composition, coalescing, logical division and products against enumerated offsets.
- [x] Add basic tensor handles and thread partitions. Verify that the example covers every offset from 0 through 511 exactly once.
- [x] Lower vector addition to PTX and compare GPU results with a CPU reference for lengths 0, 1, 511, 512 and 513.
- [x] Compare the Blood and CuTe DSL kernels with the same CUDA launcher on the RTX 3060.
- [ ] Run the same vector-add suite on multiple Modal GPU types and record per-device results.
- [ ] Implement a tiled transpose with shared memory and block synchronization. Test rectangular matrices and edge tiles.
- [ ] Add tiled copies, register fragments and Ampere MMA. Validate GEMM against a reference before benchmarking.
- [ ] Explore asynchronous pipelines, swizzles, autotuning and newer GPU architectures.

## References

[Blood compiler workflow](https://github.com/anomalyco/blood/blob/HEAD/docs/compiler-workflow.md) · [Blood FFI](https://github.com/anomalyco/blood/blob/HEAD/docs/guide/ffi.md) · [MLIR GPU dialect](https://mlir.llvm.org/docs/Dialects/GPU/) · [LLVM NVPTX guide](https://llvm.org/docs/NVPTXUsage.html)
