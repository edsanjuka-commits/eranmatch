"""
Person / subject segmentation (U2-Net human seg) straight on onnxruntime.
No rembg / pooch / numba needed -> much easier to package as an .exe.
Model file is looked up next to the app (models/), in the bundle, in ~/.rembg, else downloaded once.
"""
import os
import sys
import numpy as np
import cv2

NAME = "u2net_human_seg.onnx"
URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx"
_sess = None


def _app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def user_models_dir():
    """writable place for downloaded models (the install folder in Program Files is read only)"""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "EranMatch", "models")
    os.makedirs(d, exist_ok=True)
    return d


def _find_model():
    cands = [os.path.join(user_models_dir(), NAME)]
    if os.environ.get("ERANMATCH_MODEL"):
        cands.append(os.environ["ERANMATCH_MODEL"])
    cands.append(os.path.join(_app_dir(), "models", NAME))
    if getattr(sys, "_MEIPASS", None):
        cands.append(os.path.join(sys._MEIPASS, "models", NAME))
    home = os.path.expanduser("~")
    cands += [os.path.join(home, ".rembg", "models", "u2net_human_seg", NAME),
              os.path.join(home, ".u2net", NAME)]
    for c in cands:
        if os.path.isfile(c) and os.path.getsize(c) > 1_000_000:
            return c
    return None


def _download():
    import urllib.request
    d = os.path.join(_app_dir(), "models")
    try:
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, ".w"), "w").close()
        os.remove(os.path.join(d, ".w"))
    except Exception:
        d = user_models_dir()
    dst = os.path.join(d, NAME)
    tmp = dst + ".part"
    urllib.request.urlretrieve(URL, tmp)
    os.replace(tmp, dst)
    return dst


def _session():
    global _sess
    if _sess is None:
        import onnxruntime as ort
        path = _find_model() or _download()
        _sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return _sess


def predict(rgb):
    """rgb float32 0..1 (any size) -> float32 mask 0..1 same size (subject = 1)"""
    h, w = rgb.shape[:2]
    s = _session()
    im = cv2.resize((np.clip(rgb, 0, 1) * 255).astype(np.uint8), (320, 320), interpolation=cv2.INTER_LANCZOS4)
    x = im.astype(np.float32)
    x = x / max(float(x.max()), 1e-6)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    x = ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    pred = s.run(None, {s.get_inputs()[0].name: x})[0][:, 0, :, :]
    mi, ma = float(pred.min()), float(pred.max())
    pred = np.squeeze((pred - mi) / max(ma - mi, 1e-6)).astype(np.float32)
    return np.clip(cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
