"""
Convert HaMeR to CoreML so it runs on the Apple Neural Engine (ANE).

Three targets (`--arch`):
  * backbone : just the ViT-H backbone   -> _DATA/coreml/vit_h_hamer.mlpackage
  * ane      : ViT-H in Apple's ANE layout (see ane_vit.py)
  * full     : backbone + MANO head + MANO mesh in ONE model (recommended)
               -> _DATA/coreml/hamer_full.mlpackage  (+ mano_faces.npy)
               Inference is then pure numpy/CoreML — no torch at runtime.

Usage:
    python convert_to_coreml.py --arch full       # whole model on the ANE
    python convert_to_coreml.py --arch backbone   # backbone only
    python convert_to_coreml.py --arch full --quantize   # + int8 weights (half size)
"""
import os
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import coremltools as ct

import realtime_demo as rt


class FullHamer(nn.Module):
    """backbone + MANO head + MANO mesh as one traceable module (no LightningModule).
    Input: image crop (1,3,256,256). Outputs: vertices, keypoints3d, cam."""

    def __init__(self, m):
        super().__init__()
        self.backbone = m.backbone
        self.mano_head = m.mano_head
        self.mano = m.mano

    def forward(self, img):
        feats = self.backbone(img[:, :, :, 32:-32])
        p, pred_cam, _ = self.mano_head(feats)
        B = img.shape[0]
        go = p["global_orient"].reshape(B, -1, 3, 3).float()
        hp = p["hand_pose"].reshape(B, -1, 3, 3).float()
        betas = p["betas"].reshape(B, -1).float()
        mo = self.mano(global_orient=go, hand_pose=hp, betas=betas, pose2rot=False)
        return mo.vertices, mo.joints, pred_cam


class LowResHamer(nn.Module):
    """Like FullHamer but runs the backbone at a lower input resolution (fewer
    tokens -> ~2.4x faster on the ANE) with the positional embedding interpolated
    to the new token grid. Input is the already-sliced+resized crop (1,3,th,tw);
    resizing is done in numpy preprocessing. ~0.999 cosine vs full-res."""

    def __init__(self, m, th=192, tw=144):
        super().__init__()
        import torch.nn.functional as Fn
        self.bb = m.backbone
        self.mano_head = m.mano_head
        self.mano = m.mano
        with torch.no_grad():
            _, (Hp, Wp) = self.bb.patch_embed(torch.zeros(1, 3, th, tw))
        self.Hp, self.Wp = Hp, Wp
        pe = self.bb.pos_embed
        grid = pe[:, 1:].reshape(1, 16, 12, -1).permute(0, 3, 1, 2)
        g = Fn.interpolate(grid, size=(Hp, Wp), mode="bicubic", align_corners=False)
        self.register_buffer("pos_main", g.permute(0, 2, 3, 1).reshape(1, Hp * Wp, -1).detach())
        self.register_buffer("pos_cls", pe[:, :1].detach())

    def forward(self, x):
        xx, _ = self.bb.patch_embed(x)
        xx = xx + self.pos_main + self.pos_cls
        for blk in self.bb.blocks:
            xx = blk(xx)
        xx = self.bb.last_norm(xx)
        feat = xx.permute(0, 2, 1).reshape(1, -1, self.Hp, self.Wp).contiguous()
        p, pred_cam, _ = self.mano_head(feat)
        go = p["global_orient"].reshape(1, -1, 3, 3).float()
        hp = p["hand_pose"].reshape(1, -1, 3, 3).float()
        betas = p["betas"].reshape(1, -1).float()
        mo = self.mano(global_orient=go, hand_pose=hp, betas=betas, pose2rot=False)
        return mo.vertices, mo.joints, pred_cam


def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=rt.DEFAULT_CHECKPOINT)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--arch", default="full-lowres",
                    choices=["backbone", "ane", "full", "full-lowres"])
    ap.add_argument("--res", default="192x144", help="low-res backbone input HxW")
    ap.add_argument("--quantize", action="store_true", help="int8 weight quantization (half size)")
    ap.add_argument("--palettize", type=int, default=0,
                    help="N-bit weight palettization (e.g. 6 -> ~1.6x faster; 0=off)")
    ap.add_argument("--palettize-threshold", type=int, default=500000,
                    help="only palettize weights with > this many elements; keeps the small MANO "
                         "mesh buffers (v_template/shapedirs/posedirs) at fp16 so vertices stay smooth")
    args = ap.parse_args()

    defaults = {"backbone": "_DATA/coreml/vit_h_hamer.mlpackage",
                "ane": "_DATA/coreml/vit_h_hamer_ane.mlpackage",
                "full": "_DATA/coreml/hamer_full.mlpackage",
                "full-lowres": "_DATA/coreml/hamer_full_lowres.mlpackage"}
    args.out = args.out or defaults[args.arch]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("[convert] loading HaMeR model (cpu, fp32)...")
    model, _ = rt.load_model(args.checkpoint)
    model.eval()

    if args.arch in ("full", "full-lowres"):
        if args.arch == "full":
            net = FullHamer(model).eval()
            in_shape = (1, 3, 256, 256)
        else:
            th, tw = (int(v) for v in args.res.lower().split("x"))
            net = LowResHamer(model, th, tw).eval()
            in_shape = (1, 3, th, tw)
            print(f"[convert] low-res {th}x{tw} -> {net.Hp*net.Wp} tokens")
        out_specs = [ct.TensorType(name="vertices"),
                     ct.TensorType(name="keypoints3d"),
                     ct.TensorType(name="cam")]
        # save MANO faces so the realtime path needs no torch model at all
        faces = np.asarray(model.mano.faces)
        np.save(os.path.join(os.path.dirname(args.out), "mano_faces.npy"), faces)
        print(f"[convert] saved MANO faces {faces.shape}")
    else:
        backbone = model.backbone.float().cpu()
        backbone.eval()  # NOTE: ViT.eval() returns None, call as a statement
        if args.arch == "ane":
            from ane_vit import build_ane_vit_from
            backbone = build_ane_vit_from(backbone)
        net = backbone
        in_shape = (1, 3, 256, 192)
        out_specs = [ct.TensorType(name="features", dtype=np.float32)]

    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"[convert] arch={args.arch}: {n_params:.0f}M params")

    example = torch.randn(*in_shape)
    print("[convert] tracing...")
    with torch.no_grad():
        ref = net(example)
        traced = torch.jit.trace(net, example)

    precision = ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32
    print(f"[convert] converting to CoreML ({args.precision}, CPU_AND_NE)...")
    t0 = time.time()
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=in_shape, dtype=np.float32)],
        outputs=out_specs,
        compute_precision=precision,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS14,
        convert_to="mlprogram",
    )
    print(f"[convert] converted in {time.time()-t0:.0f}s")

    if args.quantize:
        import coremltools.optimize.coreml as cto
        print("[convert] int8 weight quantization...")
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
        mlmodel = cto.linear_quantize_weights(mlmodel, config=cfg)
    if args.palettize:
        import coremltools.optimize.coreml as cto
        print(f"[convert] {args.palettize}-bit palettization (weight_threshold="
              f"{args.palettize_threshold}; MANO buffers stay fp16)...")
        cfg = cto.OptimizationConfig(
            global_config=cto.OpPalettizerConfig(
                mode="kmeans", nbits=args.palettize,
                weight_threshold=args.palettize_threshold))
        mlmodel = cto.palettize_weights(mlmodel, config=cfg)

    mlmodel.save(args.out)
    print(f"[convert] saved -> {args.out}")

    # Verify numerical correctness
    out = mlmodel.predict({"image": example.numpy().astype(np.float32)})
    if args.arch in ("full", "full-lowres"):
        print(f"[convert] cosine vertices={cos(ref[0].numpy(), out['vertices']):.5f} "
              f"keypoints3d={cos(ref[1].numpy(), out['keypoints3d']):.5f} "
              f"cam={cos(ref[2].numpy(), out['cam']):.5f}")
    else:
        print(f"[convert] cosine(features)={cos(ref.numpy(), out['features']):.6f}")


if __name__ == "__main__":
    main()
