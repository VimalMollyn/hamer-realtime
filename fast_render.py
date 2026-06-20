"""
ctypes wrapper around fast_render.c — a custom C MANO-mesh rasterizer that
replaces pyrender for the realtime overlay (~10x faster, no GPU/OpenGL, so it
doesn't compete with the ANE/ thermals).

Auto-compiles fast_render.c to fast_render.so on first import.
"""
import os
import ctypes
import subprocess

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "fast_render.c")
# NOTE: must NOT be named fast_render.so — that would shadow this module on import.
_SO = os.path.join(_DIR, "fast_render_c.so")

# Extra watertight faces (same as hamer.utils.renderer.Renderer)
_FACES_NEW = np.array([[92, 38, 234], [234, 38, 239], [38, 122, 239],
                       [239, 122, 279], [122, 118, 279], [279, 118, 215],
                       [118, 117, 215], [215, 117, 214], [117, 119, 214],
                       [214, 119, 121], [119, 120, 121], [121, 120, 78],
                       [120, 108, 78], [78, 108, 79]], dtype=np.int32)


def _compile():
    if (not os.path.exists(_SO)) or (os.path.getmtime(_SRC) > os.path.getmtime(_SO)):
        cmd = ["cc", "-O3", "-ffast-math", "-shared", "-fPIC", _SRC, "-o", _SO]
        subprocess.run(cmd, check=True)
    return ctypes.CDLL(_SO)


_LIB = _compile()
_LIB.rasterize_mesh.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_ubyte),
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float,
    ctypes.c_int,
]
_LIB.rasterize_mesh.restype = None

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)
# Soft pale sky-blue (matches the SMPL/MANO viewer look), used by default.
SOFT_BLUE = (0.72, 0.82, 0.92)


class FastRenderer:
    """Drop-in replacement for MeshOverlayRenderer using the C rasterizer.
    render() takes/returns an RGB float image like MeshOverlayRenderer."""

    def __init__(self, faces, focal_length, width, height,
                 color=SOFT_BLUE, ambient=0.5, alpha=1.0, ss=2):
        faces = np.asarray(faces, dtype=np.int32)
        self.faces = np.ascontiguousarray(np.concatenate([faces, _FACES_NEW], axis=0), dtype=np.int32)
        self.faces_left = np.ascontiguousarray(self.faces[:, [0, 2, 1]], dtype=np.int32)
        self.focal = float(focal_length)
        self.W = int(width)
        self.H = int(height)
        self.color = color
        self.ambient = float(ambient)
        self.alpha = float(alpha)
        self.ss = int(ss)  # supersample factor for anti-aliasing

    def render(self, frame_rgb_float, all_verts, all_cam_t, all_right):
        # Composite directly on a uint8 copy of the frame (C writes RGB uint8).
        img = np.ascontiguousarray((frame_rgb_float * 255.0).astype(np.uint8))
        Vs, Fs, off = [], [], 0
        for v, t, r in zip(all_verts, all_cam_t, all_right):
            Vs.append((np.asarray(v) + np.asarray(t)).astype(np.float32))
            Fs.append((self.faces if r else self.faces_left) + off)
            off += len(Vs[-1])
        V = np.ascontiguousarray(np.concatenate(Vs), dtype=np.float32)
        Fc = np.ascontiguousarray(np.concatenate(Fs), dtype=np.int32)
        _LIB.rasterize_mesh(
            V.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(V),
            Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(Fc),
            self.focal, self.focal, self.W / 2.0, self.H / 2.0,
            self.W, self.H,
            img.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
            self.color[0], self.color[1], self.color[2],
            self.ambient, self.alpha, self.ss)
        return img.astype(np.float32) / 255.0

    def delete(self):
        pass
