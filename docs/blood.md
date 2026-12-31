# Use Corpuscle from a Blood project

Corpuscle is a Blood package, so you can write GPU kernels in your own project with `blood pkg`. This guide adds it, writes a small kernel, compiles it and runs it.

You need [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26) on PATH, and a C compiler for it to link with: Clang 16+ on Linux, or LLVM's Clang and the Visual Studio C++ Build Tools on Windows. You need a GPU only for the last step.

## Add the package

```sh
blood new my_kernels
cd my_kernels
blood pkg add github:Tanmaypatil123/corpuscle@v0.0.6 --path kernel --name corpuscle --caps=.Env,.Stdio
```

| Part | Why |
| --- | --- |
| `@v0.0.6` | The release to use. Those before v0.0.3 do not work as packages |
| `--path kernel` | The package is in the repository's `kernel` folder |
| `--name corpuscle` | The code refers to itself by this name |
| `--caps=.Env,.Stdio` | Corpuscle's own command line reads arguments and prints. It gets no file or network access |

This adds the dependency to `package.blood`, and the exact commit and hash to `package.lock`. Commit both.

## Write a kernel

Replace `main.blood` with this. If your package has another name, change the `namespace` line to match.

```blood
namespace my_kernels

// y = 2x + y, one element per thread.
pub fn axpy() -> str {
    // Name, threads per block, and the rows and columns that one block covers.
    let k = corpuscle.gpu.kernel("axpy", 256, 1, 256)
    let x = k.param(.Global)
    let y = k.param(.Global)
    let n = k.param(.I32)
    let two = k.op(.F32, "arith.constant 2.0 : f32")

    let block = k.block_x()
    let first = k.muli(block, 256)
    let tid = k.tid()
    let i = k.add(first, tid)
    let inside = k.lt(i, n)
    k.when(inside) { mut k =>
        let from = k.offset(x, i, .F32)
        let to = k.offset(y, i, .F32)
        let a = k.load(from, .F32)
        let b = k.load(to, .F32)
        let sum = k.fma(a, two, b)
        k.store(to, sum)
    }
    k.finish()
}

pub fn main() -> u8 needs { std.sys.Env, std.sys.Stdio } fails { std.sys.IoError, corpuscle.layout.LayoutError } {
    let args = std.os.args()
    let name = if args.is_empty() { "axpy" } else { args[0].clone() }
    let code = match name {
        "axpy" => axpy(),
        "transpose" => corpuscle.kernels.transpose()?,  // One of Corpuscle's own kernels.
        _ => {
            std.sys.Stdio.eprintln("Unknown kernel $name")
            return 2
        }
    }
    std.sys.Stdio.write_out(code)?
    0
}

test "axpy checks its bounds" {
    assert axpy().contains("cmpi")
}
```

This Blood code runs on your computer and builds the kernel's instructions as MLIR. Check it and look at the output:

```sh
blood check
blood test
blood run                 # axpy
blood run -- transpose
```

`corpuscle.kernels` holds every kernel in the [README's table](../README.md#kernels), and [main.blood](../kernel/main.blood) shows how to call each one.

| Namespace | What it has |
| --- | --- |
| `corpuscle.gpu` | The kernel builder: arithmetic, memory, barriers and tensor-core instructions |
| `corpuscle.layout` | Shapes, strides, tiling and swizzles |
| `corpuscle.tensor` | Views over memory, tiles and per-thread partitions |
| `corpuscle.kernels` | The finished kernels |

## Compile and run it

Compiling needs MLIR, LLVM and `ptxas`. [pixi](https://pixi.sh) installs them for this project only. Save this as `pixi.toml`:

```toml
[workspace]
name = "my_kernels"
channels = ["conda-forge"]
platforms = ["linux-64", "win-64"]

[dependencies]
python = "3.12.*"
mlir = "23.1.7.*"
llvm-tools = "23.1.7.*"

[pypi-dependencies]
nvidia-cuda-nvcc = "==13.1.80"  # ptxas
corpuscle = { url = "https://github.com/Tanmaypatil123/corpuscle/releases/download/v0.0.6/corpuscle-0.0.6-py3-none-any.whl" }
```

The `corpuscle` wheel is here for its launcher. Save this as `run.py`:

```python
import os
from pathlib import Path
import subprocess
import sysconfig

import numpy as np
from corpuscle.gpu_test import Cuda, Kernel

PASSES = ["--canonicalize", "--cse", "--convert-scf-to-cf", "--convert-cf-to-llvm", "--convert-arith-to-llvm",
          "--convert-nvvm-to-llvm", "--mem2reg", "--reconcile-unrealized-casts", "--canonicalize", "--cse"]
OUT = Path("out")
# pip puts ptxas here.
os.environ["PATH"] += os.pathsep + str(Path(sysconfig.get_path("purelib"), "nvidia", "cu13", "bin"))


def build(name, target):
    """Blood -> MLIR -> LLVM IR -> PTX -> cubin."""
    OUT.mkdir(exist_ok=True)
    mlir, low, ll, ptx, cubin = [OUT / f"{name}.{target}.{ext}" for ext in ("mlir", "low", "ll", "ptx", "cubin")]
    mlir.write_bytes(subprocess.run(["blood", "run", "--", name], check=True, stdout=subprocess.PIPE).stdout)
    for command in (["mlir-opt", mlir, *PASSES, "-o", low],
                    ["mlir-translate", "--mlir-to-llvmir", low, "-o", ll],
                    ["llc", "-O3", "-mtriple=nvptx64-nvidia-cuda", f"-mcpu={target}", ll, "-o", ptx],
                    ["ptxas", f"-arch={target}", ptx, "-o", cubin]):
        subprocess.run(command, check=True)


cuda = Cuda()
target = f"sm_{cuda.sm}"
build("axpy", target)
axpy = Kernel(cuda, OUT, "axpy", target)

x, y = np.random.rand(2, 1000).astype(np.float32)
px, py = cuda.upload(x), cuda.upload(y)
axpy.launch(((len(x) + 255) // 256, 1), px, py, len(x))  # One block per 256 elements.
assert np.allclose(cuda.download(py, np.empty_like(y)), 2 * x + y)
print("axpy is correct on", cuda.name)
```

```sh
pixi run python run.py
```

It prints `axpy is correct on` and your GPU's name. The compiled kernel is `out/axpy.sm_XX.cubin`. Any program that uses the CUDA driver API can load it with `cuModuleLoad`.

The kernels that use Hopper's or Blackwell's own tensor-core instructions need the target `sm_90a` or `sm_100a` instead of the one `run.py` picks.

## Change the version

Run the `add` command again with another tag. To remove the package, run `blood pkg remove corpuscle`.

## If something goes wrong

| Message | Fix |
| --- | --- |
| `rejected service_wiring ... was not granted` | Add `--caps=.Env,.Stdio` to the `add` command |
| `rejected unbound_name: corpuscle...` | Run `blood` in the folder with `package.blood`, and pass kernel names after `--`, without a file name |
| `cuModuleLoad` fails | The cubin was built for another GPU generation. Build for `sm_` plus your GPU's number |
