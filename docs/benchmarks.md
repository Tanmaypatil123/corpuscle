# Benchmarks

Methods and full measurements behind the numbers in the [README](../README.md).

## Kernel results on six GPUs

TFLOP/s for BF16 8192³ products, FP32 2048³ for `gemm_fma`, and GB/s read plus written for an 8192² FP32 transpose. cuBLAS is `torch.matmul` in PyTorch 2.16 on the same GPU in the same container. The last column compares it with the fastest Corpuscle kernel. [Raw results](../benchmarks/results/kernels.json).

| GPU | transpose GB/s | gemm_fma | gemm_mma | wgmma or paired tcgen05 | cuBLAS | Share of cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | 317 | 7.6 | 26 | — | — | — |
| Tesla T4 | 178 | 5.5 | — | — | — | — |
| L4 | 227 | 13.5 | 81 | — | 87 | 93% |
| A100-SXM4-40GB | 1,257 | 16.2 | 269 | — | 294 | 91% |
| H100 80GB HBM3 | 2,780 | 40 | 435 | 838 | 902 | 93% |
| B200 | 4,875 | 40 | 476 | 1,941 | 2,159 | 90% |

- Each number is the median of 15 CUDA-event batches of 5 launches from one run. Modal can serve an H200 for an `H100` request, so check the recorded GPU name.
- `gemm_fma` used to hold one accumulator per thread and reached 1.1 TFLOP/s on the RTX 3060, 0.87 on T4, 2.2 on L4, 4.7 on A100, 8.2 on H100 and 9.1 on B200. Giving each thread 8 × 8 accumulators in a 64 × 128 tile, with double-buffered copies, made it 3 to 7 times faster. Tiles of 128 × 128, 128 × 64 and 64 × 64 were slower on the RTX 3060.
- `gemm_wgmma` keeps one tile's multiplies in flight while it sets up the next, and launches in strips two tiles wide instead of four. In one H100 container that raised BF16 from 705 to 824 TFLOP/s.
- cuBLAS varied more between H100 containers than Corpuscle did: 793 to 902 TFLOP/s for BF16, against 824 to 847. The table shows the least favourable of those runs.
- Timed inputs are zeros. With normally distributed inputs on an H100, `gemm_wgmma_bf16` measured 680 and 702 TFLOP/s and cuBLAS 678.
- Launching blocks in strips four tiles wide, so that neighbours share tiles in L2, raised Hopper from 442 to 648 TFLOP/s in one container. It made no difference on A100.
- On the B200 the paired kernel measured 1,941 TFLOP/s and the single-block one 1,880.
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

## Normalization, activations, RoPE and FP32 GEMV (v0.0.6)

Effective memory bandwidth in GB/s across all six GPUs for FP32 `softmax` (`4096 × 1024`), `rmsnorm` (`4096 × 4096`), `layernorm` (`4096 × 4096`), `swiglu` (`16,777,216` elements), `rope` (`32,768 × 128`), and `gemv_f32` (`4096 × 4096`).

| GPU | `softmax` | `rmsnorm` | `layernorm` | `swiglu` | `rope` | `gemv_f32` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | 313 | 319 | 318 | 307 | 219 | 332 |
| Tesla T4 | 184 | 233 | 236 | 243 | 184 | 269 |
| L4 | 1,196* | 207 | 233 | 236 | 1,517* | 258 |
| A100-SXM4-40GB | 1,024 | 1,237 | 1,232 | 1,275 | 1,187 | 1,281 |
| H100 80GB HBM3 | 2,947 | 2,727 | 2,666 | 2,887 | 3,024 | 2,580 |
| B200 | 2,889 | 5,518 | 4,834 | 6,232 | 2,799 | 6,271 |

*\*On L4, the 16 MB `softmax` and `rope` benchmark inputs fit inside the 48 MB L2 cache.*

## FP8 matrix multiplication

E4M3 inputs, FP32 accumulation and a BF16 result, for an 8192³ product of zeros, in TFLOP/s.

| Kernel | H100 | B200 |
| --- | ---: | ---: |
| `gemm_wgmma_fp8` | 1,647 | — |
| `gemm_tcgen05_fp8` | — | 3,349 |
| `gemm_tcgen05_pair_fp8` | — | 3,444 |

Each passes 16 correctness cases, including ties at the BF16 rounding, plus offsets and pitches past 2³¹. b is passed transposed, because `wgmma` reads both FP8 operands along k. There is no comparison with a vendor library.

## INT8 matrix multiplication

`gemm_mma_i8` multiplies signed 8-bit matrices into exact 32-bit integers. Figures are in 10¹² operations per second for an 8192³ product with random full-range inputs.

| RTX 3060 | L4 | A100 | H100 | B200 |
| ---: | ---: | ---: | ---: | ---: |
| 81 | 112 | 435 | 753 | 852 |

All 14 cases match NumPy bit for bit on each GPU, including -128 inputs, k = 0, and a partial sum that overflows and comes back. Only the RTX 3060 plan was tuned, over 63 variants. The others use the plan of the 16-bit GEMM. There is no comparison with a vendor library.

## FlashAttention-4 on the B200

TFLOP/s for the BF16 forward pass with head dimension 128, counting 4·heads·length²·128 operations and half that with a causal mask. The authors' kernel is `flash-attn-4` 4.0.0b45. PyTorch is 2.16 with its flash backend. All three alternate in one process on one GPU, and each number is the median of 24 batches of 4 launches. [Raw results](../benchmarks/results/fa4-b200.json).

| Heads × length | Mask | Corpuscle | Authors' FA4 | PyTorch | Share of authors' |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 × 2,048 | none | 975 | 792 | 318 | 123% |
| 32 × 2,048 | causal | 666 | 410 | 212 | 163% |
| 16 × 8,192 | none | 1,296 | 1,345 | 343 | 96% |
| 16 × 8,192 | causal | 1,125 | 1,277 | 280 | 88% |
| 8 × 32,768 | none | 1,195 | 1,384 | 400 | 86% |
| 8 × 32,768 | causal | 1,156 | 1,425 | 345 | 81% |

- Run it with `python benchmarks/fa4_compare.py`. On these inputs the two FA4 kernels' outputs differed by at most 0.0039.
- Four changes to the kernel were tried and left out: four independent maxima, simpler accumulate predicates, one barrier fewer per tile, and causal blocks spread over heads. Gains of 1 to 7% in one container did not repeat in the next.
- Compare the long sequences. At 32 × 2,048 a launch takes about 70 µs and the authors' kernel measured 775 to 1,140 TFLOP/s in different runs. Their timing includes the Python call that launches it.
- Both element types pass 20 cases against a float64 reference: partial tiles, no keys, different query and key lengths, rows whose maximum keeps rising or falling, and causal masks.
- What helped most: issuing multiplies from one elected lane of a warp, which removed a compiler-generated loop around each multiply, and starting the scores for tile t + 2 as soon as tile t's were copied out of tensor memory.

## CuTe DSL comparison on the RTX 3060

The [CuTe implementation](../benchmarks/cute_vector.py) matches the Blood FP32 kernel's layout, unrolling and tail checks. [The paired harness](../benchmarks/compare_cute.py) loads both cubins via the same CUDA Driver API. This compares the generated GPU programs. It excludes Python imports, compilation, transfers and application startup.

| Elements | Blood median (µs) | CuTe median (µs) | Median paired change in Blood time |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 41.16 | 41.13 | −0.12% |
| 4,194,304 | 160.87 | 159.18 | +0.45% |
| 16,777,216 | 641.44 | 634.32 | −0.05% |

Each median pools 90 batches across [run 1](../benchmarks/results/cute-1.json), [run 2](../benchmarks/results/cute-2.json) and [run 3](../benchmarks/results/cute-3.json). Each run uses 30 warm-ups per kernel and 30 paired CUDA-event batches of 50 launches per kernel per size, alternating launch order. The last column takes the median of 100 × (Blood / CuTe − 1) within pairs, so it can differ from the ratio of the two pooled medians. The middle half of the paired differences spans zero at all sizes. Neither kernel consistently won.

Both kernels passed the same nine correctness cases. Each used 18 registers per thread. Disassembly showed eight global loads, four FP32 adds and four global stores per fully active thread in both kernels. CuTe used its bundled NVVM backend and Corpuscle used LLVM NVPTX plus the local CUDA assembler. These numbers apply to these implementations and this device.

To repeat, open `pixi shell` for the Blood and LLVM tools and use your own Python 3.14 on Windows. CuTe needs its own environment.

```powershell
python -m venv build\cute-env
build\cute-env\Scripts\python -m pip install "nvidia-cutlass-dsl[cu13]==4.9.1" "numpy==2.5.4"
build\cute-env\Scripts\python benchmarks\compare_cute.py
```

The latest run is saved to `build/comparison.json`. The recorded build times have different boundaries. Blood launches multiple command-line tools, while CuTe compiles in an already-running Python process.

## Vector addition on the RTX 3060

Windows, RTX 3060, driver 610.88. Each entry is the median of 11 CUDA-event batches of 50 launches after 20 warm-ups. Timing excludes compilation, allocations and host transfers. Effective throughput counts two FP32 reads and one FP32 write per element. It is a logical data rate, not a direct measurement of DRAM traffic.

| FP32 elements | [Run 1](../benchmarks/results/rtx3060-run1.json) | [Run 2](../benchmarks/results/rtx3060-run2.json) | Effective GB/s across runs |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 41.23 µs | 42.41 µs | 296.7–305.2 |
| 4,194,304 | 171.75 µs | 179.75 µs | 280.0–293.1 |
| 16,777,216 | 684.20 µs | 759.15 µs | 265.2–294.3 |

Both runs matched NumPy exactly for all nine input sizes and left the output guard tile intact. The zero-length case skips launch. The Blood generator build used the local compiler cache and took 238–275 ms. Emitting MLIR through assembling the sm_86 cubin took another 115–129 ms including process startup. Other GPU targets passed offline compilation only.

### Vector addition on Modal

`python benchmarks/bench.py --modal T4 L4 A100 H100 B200` builds the six targets locally and starts one billed, ephemeral Modal worker per distinct GPU request. Set `MODAL_PROFILE` to select the workspace. Each worker selects the cubin matching device 0 and runs the same checks, warm-ups and timed batches as `python benchmarks/bench.py`. All five GPUs below passed every check at all nine sizes.

Median microseconds per launch, by number of elements. The smaller vectors fit in the L2 cache of the larger GPUs. [Raw results](../benchmarks/results/vector-add-modal.json).

| GPU | 1,048,576 | 4,194,304 | 16,777,216 |
| --- | ---: | ---: | ---: |
| Tesla T4 | 54.3 | 204.4 | 803.8 |
| L4 | 6.4 | 51.5 | 861.9 |
| A100-SXM4-40GB | 7.4 | 41.6 | 150.5 |
| H100 80GB HBM3 | 4.2 | 21.1 | 73.7 |
| B200 | 3.3 | 6.7 | 45.2 |

`build/modal_results.json` maps each request to the local report format, including the detected device, target, driver, nine tested sizes and three sets of eleven batch times. Build times are from the local machine. Failed requests have an `error` entry and cause a nonzero exit. The local `build/results.json` stays separate.

## Native Blood vs Python launch overhead

[Blood FFI bindings](../runtime/driver.blood) call the CUDA driver directly. [The Blood launch loop](../runtime/launch.blood) packs device pointers, i32 and f32 arguments and sets the grid, block size, dynamic shared memory and stream. A [small C helper](../runtime/abi.c) provides a monotonic clock and stable argument storage. The native executable runs without Python once built.

On Windows x64, install Visual Studio C++ Build Tools with the Windows SDK and set `CUDA_PATH` to a toolkit containing `lib\x64\cuda.lib`. Run from the repository root.

```powershell
pixi run python benchmarks/launch_bench.py --rounds 10
```

This [comparison](../benchmarks/launch_bench.py) builds one cubin for device 0, checks its SHA-256 throughout, builds the release launcher and writes `build/launch.json`. For a standalone rerun with the generated `vector_add.mlir` header and matching `vector_add.cubin` in place, use the following commands.

```powershell
Push-Location build
.\runtime.exe
Pop-Location
```

From the repository root, `.\build\runtime.exe kernels build\kernels` loads the transpose and softmax cubins and launch headers for device 0. It queues one kernel on each of two nonblocking streams before waiting for either, then checks edge tiles, masked rows, row padding and output guards. Hardware overlap depends on the GPU scheduler.

### Startup measurements

Each round starts a fresh process for each launcher, reversing the order on alternate rounds. `build/launch.json` stores individual runs and medians in milliseconds. The parent has already queried the device and completed both builds before the measurements.

- `first_result_ms` runs from just before process creation until the parent receives `pass 1`. It includes executable loading, imports, CUDA setup, allocation, input preparation and upload, the zero-length guard check and the first nonempty launch, readback and validation.
- `cuInit_ms` measures initialization inside the worker. `context_ms` covers retaining the primary context and making it current. `module_load_ms` covers loading the cubin.
- `driver_setup_ms` spans those three steps through function lookup. All four worker intervals fall within `first_result_ms`.

Medians of ten rounds on the RTX 3060, in milliseconds. [Raw results](../benchmarks/results/rtx3060-startup.json).

| Interval | Blood | Python |
| --- | ---: | ---: |
| `first_result_ms` | 184.6 | 432.1 |
| `driver_setup_ms` | 91.0 | 83.9 |
| `cuInit_ms` | 13.4 | 10.5 |
| `context_ms` | 76.3 | 73.0 |
| `module_load_ms` | 0.23 | 0.24 |

Blood's lead comes from the work around the driver, such as starting the interpreter and importing NumPy. Setting up CUDA takes about as long either way.

### RTX 3060 results

Median CPU enqueue times in microseconds per launch. The percentages measure the reduction relative to Python 3.14.6 using a pre-bound ctypes function with preallocated arguments. [Raw samples and quartiles](../benchmarks/results/rtx3060-launch.json) include all ten rounds.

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
