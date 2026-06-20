"""
Realtime HaMeR hand tracking from a webcam, optimized for Apple Silicon (MPS).

Pipeline (lightweight: no detectron2, no ViTPose):
    webcam frame
      -> MediaPipe HandLandmarker  (fast hand detection + handedness, Tasks API)
      -> HaMeR (ViT-H)             (3D hand mesh recovery, on MPS, fp16 backbone)
      -> overlay                   (pyrender mesh overlay, or cv2 keypoint skeleton)

Examples:
    python realtime_demo.py                       # mesh overlay, mirrored view
    python realtime_demo.py --render keypoints    # fast 2D skeleton overlay
    python realtime_demo.py --render both --max-hands 1
    python realtime_demo.py --every-n 2           # run HaMeR every 2nd frame (smoother)

Press 'q' or ESC to quit.
"""
import os
import sys
import time
import argparse
import threading
import urllib.request

# NOTE: do NOT set PYOPENGL_PLATFORM on macOS (no EGL); pyrender uses pyglet.
import numpy as np
import cv2
import torch

from hamer.configs import get_config, CACHE_DIR_HAMER
from hamer.models import DEFAULT_CHECKPOINT, download_models
from hamer.models.hamer import HAMER
from hamer.utils import recursive_to
from hamer.utils.renderer import cam_crop_to_full
from hamer.datasets.vitdet_dataset import ViTDetDataset

import mediapipe as mp

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)

FULL_COREML_PATH = os.path.join(CACHE_DIR_HAMER, "coreml", "hamer_full.mlpackage")
FULL_LOWRES_PATH = os.path.join(CACHE_DIR_HAMER, "coreml", "hamer_full_lowres.mlpackage")
# 6-bit palettized low-res model: half the size, more thermally robust, ~0.9996 cosine.
FULL_LOWRES_P6_PATH = os.path.join(CACHE_DIR_HAMER, "coreml", "hamer_full_lowres_p6.mlpackage")
FACES_PATH = os.path.join(CACHE_DIR_HAMER, "coreml", "mano_faces.npy")
HAND_TASK_PATH = os.path.join(CACHE_DIR_HAMER, "hand_landmarker.task")
HAND_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/1/hand_landmarker.task")

# MANO/OpenPose-style 21-keypoint hand skeleton (HaMeR joint order)
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
]
FINGER_COLORS = [
    (255, 255, 255),  # wrist
    (0, 0, 255),      # thumb   (red)
    (0, 255, 0),      # index   (green)
    (255, 0, 0),      # middle  (blue)
    (0, 255, 255),    # ring    (yellow)
    (255, 0, 255),    # pinky   (magenta)
]


class ThreadedCamera:
    """Background-thread webcam reader that always serves the freshest frame.
    Overlaps capture latency with inference and avoids processing stale buffered
    frames (lower latency at low FPS)."""

    def __init__(self, cam_id, width, height):
        import threading
        self.cap = cv2.VideoCapture(cam_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.lock = threading.Lock()
        self.frame = None
        self.ok = self.cap.isOpened()
        self.stopped = False
        if self.ok:
            self.ok, self.frame = self.cap.read()
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def isOpened(self):
        return self.ok

    def release(self):
        self.stopped = True
        try:
            self.thread.join(timeout=0.5)
        except Exception:
            pass
        self.cap.release()


def get_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_cfg(checkpoint_path: str):
    """Load just the HaMeR model config (no 2.5GB checkpoint). Enough to drive the
    crop preprocessing for the full-CoreML numpy pipeline."""
    from pathlib import Path
    model_cfg_path = str(Path(checkpoint_path).parent.parent / "model_config.yaml")
    model_cfg = get_config(model_cfg_path, update_cachedir=True)
    if (model_cfg.MODEL.BACKBONE.TYPE == "vit") and ("BBOX_SHAPE" not in model_cfg.MODEL):
        model_cfg.defrost()
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.freeze()
    return model_cfg


def load_model(checkpoint_path: str):
    """Load HaMeR without instantiating the (pyrender) visualization renderers."""
    from pathlib import Path
    model_cfg_path = str(Path(checkpoint_path).parent.parent / "model_config.yaml")
    model_cfg = get_config(model_cfg_path, update_cachedir=True)

    # Mirror the fixups done by hamer.models.load_hamer so cropping is correct.
    if (model_cfg.MODEL.BACKBONE.TYPE == "vit") and ("BBOX_SHAPE" not in model_cfg.MODEL):
        model_cfg.defrost()
        assert model_cfg.MODEL.IMAGE_SIZE == 256, "ViT backbone expects IMAGE_SIZE=256"
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.freeze()
    if "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
        model_cfg.defrost()
        model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        model_cfg.freeze()

    # init_renderer=False avoids creating OffscreenRenderers at construction time.
    model = HAMER.load_from_checkpoint(
        checkpoint_path, strict=False, cfg=model_cfg, init_renderer=False
    )
    return model, model_cfg


class CoreMLBackbone(torch.nn.Module):
    """Drop-in replacement for HaMeR's ViT-H backbone that runs the forward pass
    on the Apple Neural Engine via CoreML. Input/output match the torch backbone
    ((B,3,256,192) -> (B,1280,16,12)); the rest of HaMeR stays on torch/MPS."""

    def __init__(self, mlpackage_path, device):
        super().__init__()
        import coremltools as ct
        self.mlmodel = ct.models.MLModel(mlpackage_path,
                                         compute_units=ct.ComputeUnit.CPU_AND_NE)
        self.device = device

    def forward(self, x):
        xnp = x.detach().cpu().float().numpy()
        outs = []
        for i in range(xnp.shape[0]):  # CoreML model is batch-1; loop hands
            o = self.mlmodel.predict({"image": xnp[i:i + 1]})["features"]
            outs.append(o)
        out = np.concatenate(outs, axis=0)
        return torch.from_numpy(out).to(self.device)


def halfify_backbone(model):
    """Run the ViT-H backbone in fp16 (fastest on MPS) while keeping the rest of
    the model — crucially the MANO layer — in fp32. forward_step already casts
    MANO inputs to .float(), so only the backbone needs care."""
    model.backbone = model.backbone.half()
    _orig = model.backbone.forward

    def _fwd(x, *a, **kw):
        return _orig(x.half(), *a, **kw).float()

    model.backbone.forward = _fwd
    return model


# ---------------------------------------------------------------------------
# Hand detection (MediaPipe Tasks API)
# ---------------------------------------------------------------------------
def ensure_hand_task(path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("[hamer-rt] downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(HAND_TASK_URL, path)
    return path


class HandDetector:
    def __init__(self, task_path, num_hands, det_conf, track_conf, video=True):
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        opts = vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=task_path),
            running_mode=mode,
            num_hands=num_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.video = video

    def detect(self, rgb, timestamp_ms, swap_hands=False):
        mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.video:
            res = self.landmarker.detect_for_video(mpimg, timestamp_ms)
        else:
            res = self.landmarker.detect(mpimg)
        H, W = rgb.shape[:2]
        boxes, is_right = [], []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            xs = np.array([lm.x for lm in lms]) * W
            ys = np.array([lm.y for lm in lms]) * H
            boxes.append(np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32))
            right = (hd[0].category_name == "Right")
            if swap_hands:
                right = not right
            is_right.append(1 if right else 0)
        return boxes, is_right


class FastHandsDetector:
    """Hand detector backed by `fasthands` — MediaPipe Hands ported to CoreML and
    run on the Neural Engine (~1-2 ms/frame, numpy I/O, no torch). Returns the
    same (boxes, is_right) as HandDetector."""

    def __init__(self, num_hands, video=True):
        import fasthands
        self.tracker = fasthands.load(num_hands=num_hands, compute_units="CPU_AND_NE")
        self.video = video

    def detect(self, rgb, timestamp_ms=0, swap_hands=False):
        hands = self.tracker.detect_video(rgb) if self.video else self.tracker(rgb)
        H, W = rgb.shape[:2]
        boxes, is_right = [], []
        for h in hands:
            lm = h["landmarks"]               # (21,3), x/y normalized to [0,1]
            xs, ys = lm[:, 0] * W, lm[:, 1] * H
            boxes.append(np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32))
            right = (h["handedness"] == "Right")
            if swap_hands:
                right = not right
            is_right.append(1 if right else 0)
        return boxes, is_right


def collate_batch(dataset):
    """Manual collate of a ViTDetDataset (avoids DataLoader worker overhead)."""
    items = [dataset[i] for i in range(len(dataset))]
    batch = {}
    for k in items[0]:
        vals = [it[k] for it in items]
        if isinstance(vals[0], np.ndarray):
            t = torch.from_numpy(np.stack(vals))
        elif isinstance(vals[0], torch.Tensor):
            t = torch.stack(vals)
        else:
            t = torch.tensor(np.array(vals))
        # MPS does not support float64
        if t.dtype == torch.float64:
            t = t.float()
        batch[k] = t
    return batch


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _raymond_light_poses():
    poses = []
    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])
    for phi, theta in zip(phis, thetas):
        z = np.array([np.sin(theta) * np.cos(phi),
                      np.sin(theta) * np.sin(phi),
                      np.cos(theta)])
        z /= np.linalg.norm(z)
        x = np.array([-z[1], z[0], 0.0])
        x = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(x) == 0 else x / np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4); m[:3, :3] = np.c_[x, y, z]
        poses.append(m)
    return poses


class MeshOverlayRenderer:
    """Reusable pyrender offscreen renderer for full-frame MANO mesh overlay."""

    def __init__(self, faces, focal_length, width, height):
        import pyrender
        import trimesh
        self.pyrender = pyrender
        self.trimesh = trimesh
        self.focal_length = focal_length
        self.width = width
        self.height = height
        faces_new = np.array([[92, 38, 234], [234, 38, 239], [38, 122, 239],
                              [239, 122, 279], [122, 118, 279], [279, 118, 215],
                              [118, 117, 215], [215, 117, 214], [117, 119, 214],
                              [214, 119, 121], [119, 120, 121], [121, 120, 78],
                              [120, 108, 78], [78, 108, 79]])
        self.faces = np.concatenate([faces, faces_new], axis=0)
        self.faces_left = self.faces[:, [0, 2, 1]]
        self.renderer = pyrender.OffscreenRenderer(
            viewport_width=width, viewport_height=height, point_size=1.0)
        self._lights = _raymond_light_poses()

    def _mesh(self, verts, cam_t, is_right):
        vc = np.array([(*LIGHT_BLUE, 1.0)] * verts.shape[0])
        faces = self.faces if is_right else self.faces_left
        m = self.trimesh.Trimesh(verts.copy() + cam_t, faces.copy(), vertex_colors=vc)
        m.apply_transform(self.trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0]))
        return self.pyrender.Mesh.from_trimesh(m)

    def render(self, frame_rgb_float, all_verts, all_cam_t, all_right):
        pyrender = self.pyrender
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=(0.3, 0.3, 0.3))
        for i, (v, t, r) in enumerate(zip(all_verts, all_cam_t, all_right)):
            scene.add(self._mesh(v, t, r), f"mesh_{i}")
        camera = pyrender.IntrinsicsCamera(
            fx=self.focal_length, fy=self.focal_length,
            cx=self.width / 2.0, cy=self.height / 2.0, zfar=1e12)
        scene.add(camera, pose=np.eye(4))
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.0), pose=np.eye(4))
        for pose in self._lights:
            scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.0), pose=pose)
        color, _ = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        alpha = color[:, :, 3:4]
        return frame_rgb_float * (1 - alpha) + color[:, :, :3] * alpha

    def delete(self):
        try:
            self.renderer.delete()
        except Exception:
            pass


def project_points(points_3d, cam_t, focal_length, cx, cy):
    p = points_3d + cam_t[None, :]
    z = np.clip(p[:, 2], 1e-5, None)
    u = focal_length * p[:, 0] / z + cx
    v = focal_length * p[:, 1] / z + cy
    return np.stack([u, v], axis=1)


def put_label(frame, text):
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)


def draw_skeleton(frame_bgr, kp2d):
    for a, b in HAND_EDGES:
        col = FINGER_COLORS[(a - 1) // 4 + 1] if a > 0 else FINGER_COLORS[0]
        cv2.line(frame_bgr, tuple(np.round(kp2d[a]).astype(int)),
                 tuple(np.round(kp2d[b]).astype(int)), col, 2, cv2.LINE_AA)
    for j in range(kp2d.shape[0]):
        col = FINGER_COLORS[(j - 1) // 4 + 1] if j > 0 else FINGER_COLORS[0]
        cv2.circle(frame_bgr, tuple(np.round(kp2d[j]).astype(int)), 3, col, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# HaMeR inference on a frame
# ---------------------------------------------------------------------------
def run_hamer(model, model_cfg, frame_bgr, boxes, is_right, device, rescale_factor):
    boxes = np.stack(boxes)
    right = np.array(is_right, dtype=np.float32)
    dataset = ViTDetDataset(model_cfg, frame_bgr, boxes, right, rescale_factor=rescale_factor)
    batch = recursive_to(collate_batch(dataset), device)
    with torch.no_grad():
        out = model(batch)

    pred_cam = out["pred_cam"].clone()
    pred_cam[:, 1] = (2 * batch["right"] - 1) * pred_cam[:, 1]
    img_size = batch["img_size"].float()
    scaled_focal = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
    cam_t_full = cam_crop_to_full(
        pred_cam, batch["box_center"].float(), batch["box_size"].float(),
        img_size, scaled_focal).detach().cpu().numpy()

    verts = out["pred_vertices"].detach().cpu().numpy()
    kp3d = out["pred_keypoints_3d"].detach().cpu().numpy()
    rights = batch["right"].detach().cpu().numpy()

    all_verts, all_cam_t, all_right, all_kp3d = [], [], [], []
    for n in range(verts.shape[0]):
        s = rights[n]
        v = verts[n].copy(); v[:, 0] = (2 * s - 1) * v[:, 0]
        k = kp3d[n].copy(); k[:, 0] = (2 * s - 1) * k[:, 0]
        all_verts.append(v); all_kp3d.append(k)
        all_cam_t.append(cam_t_full[n]); all_right.append(int(s))
    return dict(verts=all_verts, cam_t=all_cam_t, right=all_right,
                kp3d=all_kp3d, focal=float(scaled_focal))


def cam_crop_to_full_np(cam_bbox, box_center, box_size, img_size, focal):
    """Numpy version of hamer.utils.renderer.cam_crop_to_full (single hand)."""
    img_w, img_h = float(img_size[0]), float(img_size[1])
    cx, cy = float(box_center[0]), float(box_center[1])
    b = float(box_size)
    bs = b * cam_bbox[0] + 1e-9
    tz = 2.0 * focal / bs
    tx = (2.0 * (cx - img_w / 2.0) / bs) + cam_bbox[1]
    ty = (2.0 * (cy - img_h / 2.0) / bs) + cam_bbox[2]
    return np.array([tx, ty, tz], dtype=np.float64)


class FullHamerCoreML:
    """Whole-model HaMeR on the Neural Engine. Pure numpy/CoreML inference — no
    torch model is loaded. Returns the same dict as run_hamer()."""

    def __init__(self, mlpackage_path, faces_path, model_cfg):
        import coremltools as ct
        self.model = ct.models.MLModel(mlpackage_path,
                                       compute_units=ct.ComputeUnit.CPU_AND_NE)
        self.faces = np.load(faces_path)
        self.cfg = model_cfg
        self.focal_const = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE
        # Detect expected input H,W. The full model takes 256x256 (it slices
        # internally); the low-res model takes a pre-sliced+resized HxW.
        shape = self.model.get_spec().description.input[0].type.multiArrayType.shape
        self.in_h, self.in_w = int(shape[-2]), int(shape[-1])
        self.full_input = (self.in_h == 256 and self.in_w == 256)

    def _prep(self, img):
        """img: (3,256,256) numpy crop -> model input (1,3,in_h,in_w)."""
        if self.full_input:
            return img[None].astype(np.float32)
        sl = img[:, :, 32:-32]                       # (3,256,192)
        hwc = np.transpose(sl, (1, 2, 0))
        res = cv2.resize(hwc, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        return np.transpose(res, (2, 0, 1))[None].astype(np.float32)

    def run(self, frame_bgr, boxes, is_right, rescale_factor):
        boxes = np.stack(boxes)
        right = np.array(is_right, dtype=np.float32)
        ds = ViTDetDataset(self.cfg, frame_bgr, boxes, right, rescale_factor=rescale_factor)
        all_verts, all_cam_t, all_right, all_kp3d = [], [], [], []
        focal = None
        for i in range(len(ds)):
            item = ds[i]
            img = item["img"]
            img = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
            out = self.model.predict({"image": self._prep(img)})
            v = np.asarray(out["vertices"][0], dtype=np.float64)
            k = np.asarray(out["keypoints3d"][0], dtype=np.float64)
            cam = np.asarray(out["cam"][0], dtype=np.float64)
            s = float(item["right"])
            img_size = np.asarray(item["img_size"], dtype=np.float64)
            focal = self.focal_const * float(img_size.max())
            cam[1] = (2 * s - 1) * cam[1]
            ct_full = cam_crop_to_full_np(cam, item["box_center"], float(item["box_size"]),
                                          img_size, focal)
            v[:, 0] = (2 * s - 1) * v[:, 0]
            k[:, 0] = (2 * s - 1) * k[:, 0]
            all_verts.append(v); all_kp3d.append(k)
            all_cam_t.append(ct_full); all_right.append(int(s))
        return dict(verts=all_verts, cam_t=all_cam_t, right=all_right,
                    kp3d=all_kp3d, focal=float(focal))


def main():
    parser = argparse.ArgumentParser(description="Realtime HaMeR webcam demo (MPS)")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--camera-id", type=int, default=1)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-hands", type=int, default=2)
    parser.add_argument("--render", default="mesh", choices=["mesh", "keypoints", "both", "none"])
    parser.add_argument("--renderer", default="c", choices=["c", "pyrender"],
                        help="c = custom C rasterizer (CPU); pyrender = OpenGL (GPU)")
    parser.add_argument("--aa", type=int, default=2,
                        help="C renderer anti-aliasing supersample factor (1=off, 2=smooth, 3=smoother)")
    parser.add_argument("--mesh-color", default="101,168,197",
                        help="mesh color as R,G,B (0-255); default azure/steel-blue")
    parser.add_argument("--ambient", type=float, default=0.5,
                        help="C renderer ambient/softness floor (higher = softer/flatter, 0..1)")
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    parser.add_argument("--det-conf", type=float, default=0.5)
    parser.add_argument("--track-conf", type=float, default=0.5)
    parser.add_argument("--detector", default="fasthands", choices=["fasthands", "mediapipe"],
                        help="fasthands = CoreML/ANE hand tracker (~1ms); mediapipe = Tasks API")
    parser.add_argument("--precision", default="fp16", choices=["fp16", "fp32"],
                        help="Backbone precision (fp16 is fastest on Apple MPS)")
    parser.add_argument("--backbone", default="auto",
                        choices=["auto", "torch", "coreml", "coreml-full"],
                        help="auto = full CoreML on ANE if present, else ViT-H CoreML, else MPS; "
                             "coreml-full = whole model on ANE (numpy, no torch); "
                             "coreml = ViT-H on ANE + torch tail; torch = all torch on MPS")
    parser.add_argument("--coreml-model", default="_DATA/coreml/vit_h_hamer.mlpackage",
                        help="Path to the CoreML ViT-H backbone (for --backbone coreml)")
    parser.add_argument("--full-model", default=FULL_COREML_PATH,
                        help="Path to the full CoreML HaMeR model (for --backbone coreml-full)")
    parser.add_argument("--no-flip", action="store_true", help="Do not mirror the webcam frame")
    parser.add_argument("--swap-hands", action="store_true",
                        help="Swap left/right handedness (try if hands look wrong)")
    parser.add_argument("--every-n", type=int, default=1, help="Run HaMeR every N frames")
    parser.add_argument("--pipeline", action="store_true",
                        help="Threaded inference pipeline (smoother display refresh; the mesh is "
                             "still drawn on the exact frame it was computed for, so it stays aligned)")
    parser.add_argument("--no-display", action="store_true",
                        help="Headless: do not open a window (for benchmarking)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after N frames (0 = run until quit)")
    parser.add_argument("--save-frame", default=None,
                        help="Save the last rendered frame to this path")
    args = parser.parse_args()

    backbone_kind = args.backbone
    if backbone_kind == "auto":
        # Prefer palettized low-res > fp16 low-res > full. The palettized model
        # uses a weight_threshold so only the big ViT backbone weights are
        # 6-bit; the MANO mesh buffers stay fp16 (full vertex precision).
        _candidates = [FULL_LOWRES_P6_PATH, FULL_LOWRES_PATH, FULL_COREML_PATH, args.full_model]
        _best = next((p for p in _candidates if os.path.exists(p)), None)
        if os.path.exists(FACES_PATH) and _best is not None:
            backbone_kind = "coreml-full"
            args.full_model = _best
        elif os.path.exists(args.coreml_model):
            backbone_kind = "coreml"
        else:
            backbone_kind = "torch"

    # `infer(frame, boxes, is_right) -> result dict` and `faces` are set per pipeline.
    if backbone_kind == "coreml-full":
        # Whole model on the Neural Engine, pure numpy/CoreML — no torch model,
        # no checkpoint, no MANO pkl needed (mesh + faces are baked in).
        if not (os.path.exists(args.full_model) and os.path.exists(FACES_PATH)):
            print(f"[hamer-rt] ERROR: full CoreML model not found: {args.full_model}\n"
                  "  Build it first:  python convert_to_coreml.py --arch full")
            sys.exit(1)
        cfg_path = os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)),
                                "model_config.yaml")
        if not os.path.exists(cfg_path):
            print(f"[hamer-rt] ERROR: model_config.yaml not found at {cfg_path}")
            sys.exit(1)
        model_cfg = load_cfg(args.checkpoint)
        engine = FullHamerCoreML(args.full_model, FACES_PATH, model_cfg)
        faces = engine.faces
        device = torch.device("cpu")  # only for the label
        backend_str = "ANE(full)"
        print(f"[hamer-rt] full HaMeR on Apple Neural Engine (CoreML, numpy): {args.full_model}")

        def infer(frame, boxes, is_right):
            return engine.run(frame, boxes, is_right, args.rescale_factor)
    else:
        # Torch pipeline (optionally with the ViT-H backbone on the ANE).
        if backbone_kind == "coreml" and args.device == "auto":
            device = torch.device("cpu")  # run the torch tail on CPU, off the throttled GPU
        else:
            device = get_device(args.device)
        if not os.path.exists(args.checkpoint):
            download_models(CACHE_DIR_HAMER)
        if not os.path.exists(args.checkpoint):
            print(f"[hamer-rt] ERROR: checkpoint not found: {args.checkpoint}")
            sys.exit(1)
        mano_pkl = os.path.join(CACHE_DIR_HAMER, "data", "mano", "MANO_RIGHT.pkl")
        if not os.path.exists(mano_pkl):
            print(f"[hamer-rt] ERROR: MANO model missing: {mano_pkl}\n"
                  "  Register at https://mano.is.tue.mpg.de, then place MANO_RIGHT.pkl there.")
            sys.exit(1)
        print("[hamer-rt] loading HaMeR model...")
        model, model_cfg = load_model(args.checkpoint)
        model.eval()
        if backbone_kind == "coreml":
            if not os.path.exists(args.coreml_model):
                print(f"[hamer-rt] ERROR: CoreML model not found: {args.coreml_model}\n"
                      "  Build it first:  python convert_to_coreml.py --arch backbone")
                sys.exit(1)
            model.backbone = CoreMLBackbone(args.coreml_model, device)
            model = model.to(device)
            print(f"[hamer-rt] backbone on Apple Neural Engine (CoreML): {args.coreml_model}")
        else:
            model = model.to(device)
            if args.precision == "fp16" and device.type in ("mps", "cuda"):
                model = halfify_backbone(model)
                print("[hamer-rt] backbone running in fp16 (MPS)")
        faces = model.mano.faces
        backend_str = "ANE" if backbone_kind == "coreml" else f"{device.type}/{args.precision}"

        def infer(frame, boxes, is_right):
            return run_hamer(model, model_cfg, frame, boxes, is_right, device, args.rescale_factor)

    print(f"[hamer-rt] pipeline = {backbone_kind}")

    use_mesh = args.render in ("mesh", "both")
    use_kp = args.render in ("keypoints", "both")
    renderer = None  # created lazily once we know frame size

    detector = None
    if args.detector == "fasthands":
        try:
            detector = FastHandsDetector(args.max_hands, video=True)
            print("[hamer-rt] hand detector: fasthands (CoreML/ANE)")
        except Exception as e:
            print(f"[hamer-rt] fasthands unavailable ({e}); falling back to MediaPipe")
    if detector is None:
        detector = HandDetector(ensure_hand_task(HAND_TASK_PATH), args.max_hands,
                                args.det_conf, args.track_conf, video=True)
        print("[hamer-rt] hand detector: MediaPipe Tasks")

    cap = ThreadedCamera(args.camera_id, args.width, args.height)
    if not cap.isOpened():
        print("[hamer-rt] ERROR: could not open webcam. Grant camera access in "
              "System Settings > Privacy & Security > Camera.")
        sys.exit(1)

    win = "HaMeR realtime (q/ESC to quit)"
    if not args.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    t_start = time.time()
    last_ts = -1
    renderer_box = [renderer]  # mutable holder for lazy creation across helpers

    def detect_and_infer(frame):
        nonlocal last_ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = int((time.time() - t_start) * 1000)
        ts = max(ts, last_ts + 1)  # strictly increasing for VIDEO mode
        last_ts = ts
        boxes, is_right = detector.detect(rgb, ts, swap_hands=args.swap_hands)
        return infer(frame, boxes, is_right) if boxes else None

    def overlay(frame, out):
        nonlocal use_mesh, use_kp
        if out is None:
            return frame
        H, W = frame.shape[:2]
        focal = out["focal"]; cx, cy = W / 2.0, H / 2.0
        if use_mesh:
            if renderer_box[0] is None:
                if args.renderer == "c":
                    from fast_render import FastRenderer
                    mesh_color = tuple(int(v) / 255.0 for v in args.mesh_color.split(","))
                    renderer_box[0] = FastRenderer(faces, focal, W, H, ss=args.aa,
                                                   color=mesh_color, ambient=args.ambient)
                    print(f"[hamer-rt] renderer: custom C rasterizer (aa={args.aa})")
                else:
                    renderer_box[0] = MeshOverlayRenderer(faces, focal, W, H)
                    print("[hamer-rt] renderer: pyrender (OpenGL)")
            try:
                frgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                rendered = renderer_box[0].render(frgb, out["verts"], out["cam_t"], out["right"])
                frame = cv2.cvtColor((rendered * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"[hamer-rt] mesh render failed ({e}); falling back to keypoints")
                use_mesh, use_kp = False, True
        if use_kp:
            for k3d, ct in zip(out["kp3d"], out["cam_t"]):
                draw_skeleton(frame, project_points(k3d, ct, focal, cx, cy))
        return frame

    pipelined = (not args.no_display) and args.pipeline
    print(f"[hamer-rt] running ({'pipelined' if pipelined else 'sync'}). Press 'q' or ESC to quit.")
    last_frame = None

    if pipelined:
        # Worker thread does detect + inference + overlay on its OWN frame, then
        # publishes the finished annotated frame. The main thread just displays
        # the latest finished frame. This keeps the mesh perfectly aligned with
        # the frame it was computed on (no lag mismatch) while the display thread
        # stays responsive; predict() releases the GIL so the two overlap.
        state = {"frame": None, "stop": False}
        lock = threading.Lock()

        def worker():
            ema = None
            while not state["stop"]:
                ok, frame = cap.read()
                if not ok:
                    continue
                if not args.no_flip:
                    frame = cv2.flip(frame, 1)
                t = time.time()
                out = detect_and_infer(frame)
                frame = overlay(frame, out)            # render on its OWN frame
                dt = time.time() - t
                inst = 1.0 / max(dt, 1e-6)
                ema = inst if ema is None else 0.4 * inst + 0.6 * ema
                n_hands = len(out["verts"]) if out else 0
                put_label(frame, f"{ema:4.1f} infer-FPS | hands: {n_hands} | {backend_str}")
                with lock:
                    state["frame"] = frame

        wt = threading.Thread(target=worker, daemon=True)
        wt.start()
        while True:
            with lock:
                shown = state["frame"]
            if shown is not None:
                cv2.imshow(win, shown)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
        state["stop"] = True
        wt.join(timeout=1.0)
    else:
        fps_ema = None; frame_idx = 0; last_out = None; last_loop_t = None
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[hamer-rt] failed to read frame")
                break
            if not args.no_flip:
                frame = cv2.flip(frame, 1)
            t0 = time.time()
            if frame_idx % args.every_n == 0:
                last_out = detect_and_infer(frame)
            frame = overlay(frame, last_out)
            now = time.time()
            period = (now - last_loop_t) if last_loop_t is not None else (now - t0)
            last_loop_t = now
            inst_fps = 1.0 / max(period, 1e-6)
            fps_ema = inst_fps if fps_ema is None else 0.4 * inst_fps + 0.6 * fps_ema
            n_hands = len(last_out["verts"]) if last_out else 0
            label = f"{fps_ema:4.1f} FPS | hands: {n_hands} | {backend_str}"
            put_label(frame, label)
            last_frame = frame
            if not args.no_display:
                cv2.imshow(win, frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            elif frame_idx % 10 == 0:
                print(f"[hamer-rt] frame {frame_idx}: {label}")
            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
        if args.save_frame is not None and last_frame is not None:
            cv2.imwrite(args.save_frame, last_frame)
            print(f"[hamer-rt] saved last frame -> {args.save_frame}")

    cap.release()
    cv2.destroyAllWindows()
    if renderer_box[0] is not None:
        renderer_box[0].delete()


if __name__ == "__main__":
    main()
