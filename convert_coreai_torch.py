"""
Convert HaMeR's ViT-H backbone with Apple's **coreai-torch** toolchain
(torch.export -> CoreAI `.aimodel`), and benchmark it against the coremltools
CoreML path.

Runs in a SEPARATE env (Python 3.11, torch>=2.8) because coreai-torch needs
3.11+ while the HaMeR env is pinned to 3.10 (chumpy). We only convert the
backbone — it's pure torch (timm/einops), so we load vit.py standalone (no
hamer package import -> no chumpy) and load weights from a tensor-only
state_dict exported from the 3.10 env.

    ~/.venvs/hamer-coreai-torch/bin/python convert_coreai_torch.py
"""
import os
import time
import importlib.util

import numpy as np
import torch

STATE = "_DATA/coreml/vit_h_backbone_state.pt"
OUT = "_DATA/coreai/vit_h_hamer.aimodel"
INPUT_SHAPE = (1, 3, 256, 192)


def load_backbone():
    spec = importlib.util.spec_from_file_location(
        "vit_standalone", "hamer/models/backbones/vit.py")
    vitmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vitmod)
    net = vitmod.vit(None)
    net.eval()
    sd = torch.load(STATE, map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    print(f"[coreai] backbone loaded (missing={len(missing)} unexpected={len(unexpected)})")
    return net


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    from coreai_torch import TorchConverter, get_decomp_table

    net = load_backbone()
    example = (torch.randn(*INPUT_SHAPE),)
    with torch.no_grad():
        ref = net(*example).numpy()
    print(f"[coreai] torch ref output: {ref.shape}")

    print("[coreai] torch.export + decompose...")
    exported = torch.export.export(net, args=example)
    exported = exported.run_decompositions(get_decomp_table())

    print("[coreai] converting to CoreAI (.aimodel)...")
    t0 = time.time()
    converter = TorchConverter()
    program = converter.add_exported_program(
        exported, input_names=["image"], output_names=["features"]).to_coreai()
    program.optimize()
    from pathlib import Path
    import shutil
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    asset = program.save_asset(Path(OUT))
    print(f"[coreai] converted + saved in {time.time()-t0:.0f}s -> {OUT}")

    # Run + benchmark via the CoreAI runtime (async), per compute unit.
    import asyncio
    from coreai.runtime import NDArray, SpecializationOptions, ComputeUnitKind

    def cos(res):
        a, b = ref.ravel().astype(np.float64), res.ravel().astype(np.float64)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    async def bench(unit, warmup=3, iters=8):
        opts = SpecializationOptions.from_preferred_compute_unit_kind(unit)
        async with asset.executable(specialization_options=opts) as ai_model:
            fn = ai_model.load_function("main")
            x = NDArray(example[0])
            for _ in range(warmup):
                await fn({"image": x})
            t = time.time()
            for _ in range(iters):
                out = await fn({"image": x})
            dt = (time.time() - t) / iters
            res = out["features"].numpy()
        return dt, res

    async def run():
        for name, unit in [("neural_engine", ComputeUnitKind.neural_engine()),
                           ("gpu", ComputeUnitKind.gpu()),
                           ("cpu", ComputeUnitKind.cpu())]:
            try:
                dt, res = await bench(unit)
                print(f"[coreai] {name:14}: {dt*1000:8.1f} ms/forward  cosine={cos(res):.5f}")
            except Exception as e:
                print(f"[coreai] {name:14}: failed ({e})")

    asyncio.run(run())
    print("[coreai] (compare: coremltools CoreML ViT-H ~38 ms cold / ~100 ms warm on ANE)")


if __name__ == "__main__":
    main()
