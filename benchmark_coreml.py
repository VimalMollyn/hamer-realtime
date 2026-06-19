"""
Verify the CoreML ViT-H runs on the Apple Neural Engine and benchmark it.

- Inspects the CoreML compute plan to report, per operation, which device
  (Neural Engine / GPU / CPU) the model is dispatched to.
- Benchmarks latency under CPU_ONLY, CPU_AND_NE, and ALL compute units.
"""
import argparse
import time
from collections import Counter

import numpy as np
import coremltools as ct

INPUT_SHAPE = (1, 3, 256, 192)


def compute_plan_summary(compiled_path):
    """Report which compute device each op is dispatched to (ANE/GPU/CPU).
    Requires a *compiled* .mlmodelc path."""
    try:
        from coremltools.models.compute_plan import MLComputePlan
    except Exception as e:
        print(f"  (compute-plan API unavailable: {e})")
        return
    try:
        plan = MLComputePlan.load_from_path(
            path=compiled_path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    except Exception as e:
        print(f"  (could not load compute plan: {e})")
        return
    program = plan.model_structure.program
    if program is None:
        print("  (no mlprogram structure found)")
        return
    counts = Counter()
    for func_name, func in program.functions.items():
        for op in func.block.operations:
            try:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            except Exception:
                usage = None
            if usage is None:
                continue
            dev = type(usage.preferred_compute_device).__name__
            counts[dev] += 1
    if not counts:
        print("  (no per-op device info returned)")
        return
    total = sum(counts.values())
    print(f"  per-op preferred device (of {total} ops):")
    for dev, n in counts.most_common():
        print(f"    {dev:24s}: {n:4d}  ({100*n/total:.1f}%)")


def bench(path, compute_units, iters=20, warmup=5):
    model = ct.models.MLModel(path, compute_units=compute_units)
    x = {"image": np.random.randn(*INPUT_SHAPE).astype(np.float32)}
    for _ in range(warmup):
        model.predict(x)
    t0 = time.time()
    for _ in range(iters):
        model.predict(x)
    dt = (time.time() - t0) / iters
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="_DATA/coreml/vit_h_hamer.mlpackage")
    args = ap.parse_args()

    print(f"[bench] model: {args.model}")

    print("[bench] latency (lower is better):")
    for name, cu in [("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
                     ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
                     ("ALL", ct.ComputeUnit.ALL)]:
        try:
            dt = bench(args.model, cu)
            print(f"  {name:12s}: {dt*1000:7.1f} ms/forward  ->  {1/dt:5.1f} fwd/s")
        except Exception as e:
            print(f"  {name:12s}: failed ({e})")

    print("\n[bench] PyTorch MPS baseline for reference: ~92 ms (fp16), ~107 ms (fp32)")

    print("\n[bench] compute-plan device assignment (compiling model)...")
    try:
        from coremltools.models.utils import compile_model
        compiled = compile_model(args.model)  # persistent .mlmodelc path
        compute_plan_summary(compiled)
    except Exception as e:
        print(f"  (compute plan failed: {e})")


if __name__ == "__main__":
    main()
