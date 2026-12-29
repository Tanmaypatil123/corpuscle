# Benchmarks

Methods and full measurements behind the numbers in the [README](../README.md).

## Kernel results on six GPUs

TFLOP/s for BF16 8192³ products, FP32 2048³ for `gemm_fma`, and GB/s read plus written for an 8192² FP32 transpose. cuBLAS is `torch.matmul` in PyTorch 2.16 on the same GPU in the same container. The last column compares it with the fastest Hemoglobin kernel. [Raw results](../benchmarks/kernels.json).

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

## CuTe DSL comparison on the RTX 3060

The [CuTe implementation](../cute_vector.py) matches the Blood FP32 kernel's layout, unrolling and tail checks. [The paired harness](../compare_cute.py) loads both cubins via the same CUDA Driver API. This compares the generated GPU programs. It excludes Python imports, compilation, transfers and application startup.

| Elements | Blood median (µs) | CuTe median (µs) | Median paired change in Blood time |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 41.16 | 41.13 | −0.12% |
| 4,194,304 | 160.87 | 159.18 | +0.45% |
| 16,777,216 | 641.44 | 634.32 | −0.05% |

Each median pools 90 batches across [run 1](../benchmarks/cute-1.json), [run 2](../benchmarks/cute-2.json) and [run 3](../benchmarks/cute-3.json). Each run uses 30 warm-ups per kernel and 30 paired CUDA-event batches of 50 launches per kernel per size, alternating launch order. The last column takes the median of 100 × (Blood / CuTe − 1) within pairs, so it can differ from the ratio of the two pooled medians. The middle half of the paired differences spans zero at all sizes. Neither kernel consistently won.

Both kernels passed the same nine correctness cases. Each used 18 registers per thread. Disassembly showed eight global loads, four FP32 adds and four global stores per fully active thread in both kernels. CuTe used its bundled NVVM backend and Hemoglobin used LLVM NVPTX plus the local CUDA assembler. These numbers apply to these implementations and this device.

To repeat after activating the toolchain above, use Python 3.14 on Windows.

```powershell
python -m venv build\cute-env
build\cute-env\Scripts\python -m pip install "nvidia-cutlass-dsl[cu13]==4.9.1" "numpy==2.5.4"
build\cute-env\Scripts\python compare_cute.py
```

The latest run is saved to `build/comparison.json`. The recorded build times have different boundaries. Blood launches multiple command-line tools, while CuTe compiles in an already-running Python process.

## Vector addition on the RTX 3060

Windows, RTX 3060, driver 610.88. Each entry is the median of 11 CUDA-event batches of 50 launches after 20 warm-ups. Timing excludes compilation, allocations and host transfers. Effective throughput counts two FP32 reads and one FP32 write per element. It is a logical data rate, not a direct measurement of DRAM traffic.

| FP32 elements | [Run 1](../benchmarks/rtx3060-run1.json) | [Run 2](../benchmarks/rtx3060-run2.json) | Effective GB/s across runs |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 41.23 µs | 42.41 µs | 296.7–305.2 |
| 4,194,304 | 171.75 µs | 179.75 µs | 280.0–293.1 |
| 16,777,216 | 684.20 µs | 759.15 µs | 265.2–294.3 |

Both runs matched NumPy exactly for all nine input sizes and left the output guard tile intact. The zero-length case skips launch. The Blood generator build used the local compiler cache and took 238–275 ms. Emitting MLIR through assembling the sm_86 cubin took another 115–129 ms including process startup. Other GPU targets passed offline compilation only.

## Native Blood vs Python launch overhead

[Blood FFI bindings](../runtime/driver.blood) call the CUDA driver directly. [The Blood launch loop](../runtime/launch.blood) manages buffers, events, validation and synchronization. A [small C helper](../runtime/abi.c) provides a monotonic clock and stable storage for the four kernel arguments. The native executable runs without Python once built.

On Windows x64, install Visual Studio C++ Build Tools with the Windows SDK and set `CUDA_PATH` to a toolkit containing `lib\x64\cuda.lib`. Activate the Blood and LLVM tools as above. Run from the repository root.

```powershell
python launch_bench.py --rounds 10
```

This [comparison](../launch_bench.py) builds one cubin for device 0, checks its SHA-256 throughout, builds the release launcher and writes `build/launch.json`. For a standalone rerun with the generated `vector_add.mlir` header and matching `vector_add.cubin` in place, use the following commands.

```powershell
Push-Location build
.\runtime.exe
Pop-Location
```

### RTX 3060 results

Median CPU enqueue times in microseconds per launch. The percentages measure the reduction relative to Python 3.14.6 using a pre-bound ctypes function with preallocated arguments. [Raw samples and quartiles](../benchmarks/rtx3060-launch.json) include all ten rounds.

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
