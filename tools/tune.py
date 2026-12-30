"""Tune a square tensor-core GEMM locally or in one ephemeral Modal container.

python tools/tune.py gemm_mma_f16 sm_86 --local --stages 2 3 --gaps 0 2 4
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from statistics import median
import subprocess
import sys

import build_kernels as build

sys.path.insert(0, str(build.ROOT / "corpuscle"))  # For gpu_test.
OUT = build.ROOT / "build" / "tune"


def reject(name, target, plan):
    h, s, strip, gap = plan
    mma = name.startswith("gemm_mma_")
    heights = (128,) if "wgmma" in name else (128, 256)
    if h not in heights:
        return f"allowed heights: {heights}"
    if s < 2 or (not mma and s > 4):
        return "stages must be >= 2 for MMA, 2..4 otherwise"
    if not 0 <= strip < 2**31 or gap < 0:
        return "invalid strip or gap"
    if not mma and gap:
        return "only MMA uses gap"
    if mma and gap * (8 + 1024 // h) > 96:
        return "gap * copies exceeds 96"
    # 128 bytes per row/column. Each barrier allocation rounds up to 128 bytes.
    width = 128 if mma or "_pair_" in name else 256
    barriers = int(not mma) + 2 * int("tcgen05" in name)
    smem = s * (h + width) * 128 + barriers * 128
    limit = {"sm_80": 163, "sm_86": 99, "sm_89": 99}.get(target, 227) * 1024
    if smem > limit:
        return f"shared memory {smem} > {limit} bytes"


def compile_plans(name, target, plans):
    OUT.mkdir(parents=True, exist_ok=True)
    gen = OUT / ("generate.exe" if os.name == "nt" else "generate")
    source = build.ROOT / "kernel"
    if not gen.exists() or any(p.stat().st_mtime > gen.stat().st_mtime for p in source.glob("*.blood")):
        subprocess.run(["blood", "build", "-o", gen], cwd=source, check=True)

    def one(plan):
        if reason := reject(name, target, plan):
            print("skip", plan, reason)
            return None
        folder = OUT / "-".join(map(str, plan))
        folder.mkdir(exist_ok=True)
        try:
            build.compile_one(gen, folder, name, target, plan)
        except RuntimeError as e:
            print("skip", plan, str(e)[:300], flush=True)
            return None
        base = f"{name}.{target}"
        with (folder / (base + ".mlir")).open("rb") as f:
            return {base + ".mlir": f.readline(), base + ".cubin": (folder / (base + ".cubin")).read_bytes()}

    with ThreadPoolExecutor(6) as pool:
        return {p: files for p, files in zip(plans, pool.map(one, plans)) if files}


def benchmark(folders, name, target, n, current, gpu):
    import sys, tempfile, time
    from pathlib import Path

    if gpu:
        sys.path.insert(0, "/root")
    import gpu_test as g
    import numpy as np

    cu = g.Cuda()
    print("GPU", cu.name, name, target, n, flush=True)
    if gpu and gpu.upper().split(":")[0] not in cu.name.upper():
        print(f"WARNING: requested {gpu}, got {cu.name}", flush=True)
    if target.rstrip("a") != f"sm_{cu.sm}":
        raise RuntimeError(f"{target} does not match {cu.name} (sm_{cu.sm})")
    kind = name.split("_")[-1]
    word = 16 if kind == "i8" else 8
    pitch = g.up(n, word) * word
    if kind == "i8":
        rng = np.random.default_rng(11)
        buffers = [cu.upload(rng.integers(-128, 128, (n, pitch), dtype=np.int8)) for _ in range(2)]
        buffers.append(cu.upload(np.zeros((n, pitch), np.int32)))
    else:
        buffers = [cu.upload(np.zeros((n, pitch), np.uint16)) for _ in range(3)]
    jobs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, (plan, files) in enumerate(folders.items()):
            folder = Path(tmp) / str(i)
            folder.mkdir()
            for filename, data in files.items():
                (folder / filename).write_bytes(data)
            kernel = g.Kernel(cu, folder, name, target)
            jobs[plan] = g.Gemm(cu, kernel, kind, n, n, n, pitch, pitch, pitch, *buffers)

    samples = {p: [] for p in jobs}
    active = list(jobs)
    deadline = time.monotonic() + 55
    score = lambda p: median(samples[p])
    # Pair forward and reverse sweeps. Reserve time for extra sweeps of the leaders.
    batch = 1
    for _ in range(3 + len(active).bit_length()):
        for order in (active, reversed(active)):
            for p in order:
                job = jobs[p]
                us = job.kernel.time_us(*job.calls[0], warmup=1, trials=1, batch=batch)
                samples[p].append(us)
        ranked = sorted(active, key=score)
        keep = ranked[:max(3, (len(active) + 1) // 2)]
        cutoff = 1.02 * score(ranked[0])
        active = [p for p in active if p in keep or p == current or score(p) <= cutoff]
        sweeps = (deadline - time.monotonic()) * 1e6 / max(1, sum(map(score, active)))
        if sweeps < 4:
            break
        batch = min(20, max(1, int(sweeps / 10) - 1))
    for job in jobs.values():
        job.close()
    cu.free(*buffers)
    winner = ranked[0]
    kernel = jobs[winner].kernel
    check = g.test_i8(cu, kernel, 512) if kind == "i8" else g.test_gemm(cu, kernel, kind, 512)
    return samples, winner, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kernel")
    p.add_argument("target", choices=build.PLANS)
    where = p.add_mutually_exclusive_group()
    where.add_argument("--gpu")
    where.add_argument("--local", action="store_true")
    p.add_argument("--size", type=int, default=8192)
    for key in ("heights", "stages", "strips", "gaps"):
        p.add_argument("--" + key, nargs="+", type=int)
    opts = p.parse_args()
    name, target = opts.kernel, opts.target
    if name not in build.MATRIX[target] or not name.startswith("gemm_") or name == "gemm_fma":
        p.error("choose a tensor-core GEMM supported by the target")
    if opts.size <= 0:
        p.error("size must be positive")
    pair = "_pair_" in name
    current = build.plan_for(name, target)
    grid = product(opts.heights or ([128] if "wgmma" in name else [128, 256]),
                   opts.stages or [2, 3, 4], opts.strips or [0, 4, 8],
                   opts.gaps or ([0, 2, 4, 6] if name.startswith("gemm_mma_") else [0]))
    folders = compile_plans(name, target, dict.fromkeys([current, *grid]))
    if not folders:
        raise SystemExit("No usable plans")
    args = folders, name, target, opts.size, current, opts.gpu
    if opts.gpu:
        import modal
        app = modal.App("corpuscle-tune")
        image = modal.Image.debian_slim().pip_install("numpy==2.3.5")
        image = image.add_local_file(build.ROOT / "corpuscle" / "gpu_test.py", "/root/gpu_test.py")
        remote = app.function(image=image, gpu=opts.gpu, timeout=300, max_containers=1, serialized=True)(benchmark)
        with modal.enable_output(), app.run():
            samples, winner, check = remote.remote(*args)
    else:
        samples, winner, check = benchmark(*args)

    score = lambda plan: median(samples[plan])
    ranked = sorted(samples, key=lambda plan: (-len(samples[plan]), score(plan)))
    print("Ranked by rounds survived, then median")
    print("height/stages/strip/gap   median us      min-max us       rounds")
    for plan in ranked:
        times = samples[plan]
        print(f"{str(plan):23} {score(plan):10.2f} {min(times):10.2f}-{max(times):10.2f} {len(times):4}",
              "current" if plan == current else "")
    if len(ranked) > 1 and min(samples[ranked[1]]) <= max(samples[ranked[0]]):
        print("Leaders within noise (overlapping ranges)")
    if current in samples:
        print(f"Speedup over current {current}: {score(current) / score(winner):.3f}x")
    else:
        print("Current plan unavailable for comparison")
    print("Verified", winner, check["cases"], "cases, large", check["large"], "wide", check["wide"])
    print(f"PAIR_PLAN = {winner}" if pair else f'"{target}": {winner},')


if __name__ == "__main__":
    main()
