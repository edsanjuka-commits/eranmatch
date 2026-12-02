"""AI upscale (offline after the first model download): FSRCNN = fast, EDSR = best quality (slow)."""
import os
import sys
import urllib.request
import numpy as np
import cv2

URLS = {
    "Fast": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x%d.pb",
    "Best": "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x%d.pb",
}
_cache = {}


def _models_dir():
    import segment
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(base, "models")
    try:
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, ".w"), "w").close()
        os.remove(os.path.join(d, ".w"))
        return d
    except Exception:
        return segment.user_models_dir()  # installed in Program Files: use the user folder


def _sr(quality, scale):
    key = (quality, scale)
    if key not in _cache:
        name = ("FSRCNN" if quality == "Fast" else "EDSR") + "_x%d.pb" % scale
        path = os.path.join(_models_dir(), name)
        if not os.path.isfile(path) or os.path.getsize(path) < 1000:
            urllib.request.urlretrieve(URLS[quality] % scale, path + ".part")
            os.replace(path + ".part", path)
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(path)
        sr.setModel("fsrcnn" if quality == "Fast" else "edsr", scale)
        _cache[key] = sr
    return _cache[key]


def upscale(rgb, scale=2, quality="Fast", tile=160, pad=8, progress=None):
    """rgb float32 0..1 -> upscaled float32 (tiles with overlap, no seams)"""
    if scale <= 1:
        return rgb
    sr = _sr(quality, scale)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    out = np.zeros((h * scale, w * scale, 3), np.uint8)
    ys = list(range(0, h, tile))
    xs = list(range(0, w, tile))
    n, done = len(ys) * len(xs), 0
    for y in ys:
        for x in xs:
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            up = sr.upsample(bgr[y0:y1, x0:x1])
            ty, tx = (y - y0) * scale, (x - x0) * scale
            th, tw = min(tile, h - y) * scale, min(tile, w - x) * scale
            out[y * scale:y * scale + th, x * scale:x * scale + tw] = up[ty:ty + th, tx:tx + tw]
            done += 1
            if progress:
                progress(done, n)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
