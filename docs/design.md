# Design notes

Background for the [README](../README.md).

## How a layout works

A layout maps a logical coordinate to an offset. For a matrix with shape (4, 4), changing the stride changes the view of the same 16 elements.

| View | Stride | Offset at (row, col) | Offset at (1, 2) |
| --- | --- | --- | --- |
| Row-major | (4, 1) | 4 * row + col | 6 |
| Column-major | (1, 4) | row + 4 * col | 9 |

A tensor pairs a storage reference with a layout. Tiling and partitioning create views without moving data. Explicit copies move values between global memory, shared memory and registers.

## Vector addition example

The generator specializes four guarded operations per thread. The first draft supports a fixed three-buffer FP32 signature, a 32-bit length up to 2^31 − 1, and a compact thread-value layout.

```blood
pub fn vector_add() -> str {
    let tv = corpuscle.layout(128, 4)
    let k = corpuscle.begin(tv)
    let a = corpuscle.tensor("a")
    let b = corpuscle.tensor("b")
    let out = corpuscle.tensor("out")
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

[Modal](https://modal.com/docs/guide/gpu) is the integration and benchmark environment. The kernel suite runs there through [modal_test.py](../tools/modal_test.py). The vector-add suite does not yet. The local RTX 3060 is one smoke-test device. The DSL must support multiple NVIDIA GPU generations without requiring users to rewrite a kernel for each one.

| Modal GPU selector | Baseline target | Test focus |
| --- | --- | --- |
| `T4` | `sm_75` | Portable loads, stores and fallback paths |
| `A100` | `sm_80` | Ampere tensor cores and asynchronous copies |
| `L4` or `L40S` | `sm_89` | Ada layout and vectorization checks |
| `H100` | `sm_90` | Hopper baseline and optional specialized kernels |
| `B200` | `sm_100` | Blackwell baseline and optional specialized kernels |

The numbered points below are the original plan, not a description of the current scripts. See [NVIDIA compute capabilities](https://developer.nvidia.com/cuda-gpus) for the device mappings.

1. **Build once per environment.** Pin Linux builds of Blood, LLVM, MLIR and CUDA in a Modal image. Keep Windows host binaries out of the image. Python can orchestrate Modal jobs while kernel definitions stay in Blood.
2. **Request each GPU separately.** A fallback list only allocates one available GPU. Log the actual model, compute capability, driver and toolchain versions for each job.
3. **Specialize safely.** Select instructions by capability. Use explicit architecture-specific targets such as `sm_90a` for kernels that require them. Provide a portable path or a clear compile-time diagnostic. Key cached binaries by kernel, specialization parameters, target features and toolchain version.
4. **Verify before benchmarking.** Run identical seeded inputs and edge cases on each device. Compare against CPU references using dtype-specific tolerances. Record skips and failures separately. Report compile latency separately from warmed-up GPU timings.

## Toolchain

[pixi.toml](../pixi.toml) and [get_blood.py](../tools/get_blood.py) pin every tool, and `pixi run` puts them on PATH without touching the system.

| Tool | Source | Version |
| --- | --- | --- |
| Blood | GitHub release, checked by SHA-256 | 0.0.26 |
| `mlir-opt`, `mlir-translate`, `llc` | conda-forge | 23.1.7 |
| `ptxas` | NVIDIA's `nvidia-cuda-nvcc` wheel on PyPI | 13.1.80 |

The published benchmarks used a local build of LLVM 23.1.8. For all 63 kernel builds, 23.1.7 gives the same PTX apart from comments, and the assembled machine code is identical.

To use your own tools instead, put them on PATH and run the Python scripts directly. `llc --version` must list `nvptx64`.

## References

[Blood compiler workflow](https://github.com/anomalyco/blood/blob/HEAD/docs/compiler-workflow.md) · [Blood FFI](https://github.com/anomalyco/blood/blob/HEAD/docs/guide/ffi.md) · [MLIR GPU dialect](https://mlir.llvm.org/docs/Dialects/GPU/) · [LLVM NVPTX guide](https://llvm.org/docs/NVPTXUsage.html)
