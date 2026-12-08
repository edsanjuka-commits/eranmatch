"""
Batch 4a: face reshape (landmark based liquify, small natural amounts) + clothes wrinkle smoothing.
float32 RGB 0..1 in -> out.
"""
import numpy as np
import cv2
import retouch
import face

JAW = [172, 136, 150, 149, 176, 148, 377, 400, 378, 379, 365, 397]
CHEEK_R = [234, 93, 132, 58]
CHEEK_L = [454, 323, 361, 288]
NOSE_L, NOSE_R = [358, 279], [129, 49]


def _fw(p):
    return float(np.linalg.norm(p[234] - p[454]))


def _push(D, X, Y, pt, vec, r):
    """content at pt moves by vec  (backward map offset = -vec * falloff)"""
    g = np.exp(-((X - pt[0]) ** 2 + (Y - pt[1]) ** 2) / (2 * r * r))
    D[0] -= vec[0] * g
    D[1] -= vec[1] * g


def _scale(D, X, Y, c, s, r):
    """scale about c by factor s (>1 bigger) with gaussian falloff"""
    g = np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / (2 * r * r))
    f = (1.0 / s - 1.0) * g
    D[0] += (X - c[0]) * f
    D[1] += (Y - c[1]) * f


def reshape_face(rgb, p, o):
    k = lambda n: o.get(n, 0) / 100.0
    if not any(k(n) for n in ("slim", "jaw", "chin", "eyes", "nose", "lips")):
        return rgb
    H, W = rgb.shape[:2]
    fw = _fw(p)
    x0, y0 = np.maximum(p.min(0) - fw * 0.5, 0).astype(int)
    x1, y1 = np.minimum(p.max(0) + fw * 0.5, [W, H]).astype(int)
    crop = rgb[y0:y1, x0:x1]
    q = p - np.array([x0, y0], np.float32)
    h, w = crop.shape[:2]
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    D = [np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)]
    cen = q[[10, 152, 234, 454]].mean(0)

    def inward(idx, mag, r):
        for i in idx:
            v = cen - q[i]
            n = np.linalg.norm(v) + 1e-6
            _push(D, X, Y, q[i], v / n * mag, r)

    if k("slim"):
        inward(CHEEK_R + CHEEK_L + JAW, fw * 0.035 * k("slim"), fw * 0.11)
    if k("jaw"):
        inward(JAW, fw * 0.03 * k("jaw"), fw * 0.09)
    if k("chin"):
        _push(D, X, Y, q[152], (0, -fw * 0.045 * k("chin")), fw * 0.10)
    if k("eyes"):
        for cont in ([33, 133], [362, 263]):
            c = (q[cont[0]] + q[cont[1]]) / 2
            ew = float(np.linalg.norm(q[cont[0]] - q[cont[1]]))
            _scale(D, X, Y, c, 1 + 0.18 * k("eyes"), ew * 1.0)
    if k("nose"):
        axis = q[1]
        for i in NOSE_L + NOSE_R:
            v = axis - q[i]
            n = np.linalg.norm(v) + 1e-6
            _push(D, X, Y, q[i], v / n * fw * 0.03 * k("nose"), fw * 0.06)
    if k("lips"):
        c = (q[61] + q[291]) / 2
        mw = float(np.linalg.norm(q[61] - q[291]))
        _scale(D, X, Y, c, 1 + 0.15 * k("lips"), mw * 0.9)
    out = cv2.remap(crop, X + D[0], Y + D[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    res = rgb.copy()
    res[y0:y1, x0:x1] = np.clip(out, 0, 1)
    return res


def reshape_faces(rgb, faces, o):
    for p in faces or []:
        rgb = reshape_face(rgb, p, o)
    return rgb


def smooth_clothes(rgb, pm, faces, amt):
    """soften wrinkles / creases in clothing: only low-amplitude mid-band detail inside the clothes mask"""
    if not amt or pm is None:
        return rgb
    a = amt / 100.0
    h, w = rgb.shape[:2]
    m = max(h, w)
    skin = retouch.skin_mask(rgb, pm, faces)
    hair = face.hair_mask(rgb, pm, faces) if faces else 0.0
    cm = np.clip(pm * (1 - np.clip(skin * 2, 0, 1)) * (1 - hair), 0, 1).astype(np.float32)
    cm = cv2.GaussianBlur(cm, (0, 0), max(1.0, m / 800.0))
    lo = cv2.GaussianBlur(rgb, (0, 0), max(1.5, m / 700.0))
    hi = cv2.GaussianBlur(rgb, (0, 0), max(5.0, m / 130.0))
    mid = lo - hi
    wgt = np.exp(-(np.abs(mid).mean(-1, keepdims=True) / 0.07) ** 2)  # seams / strong edges stay
    return rgb - mid * (a * 0.8) * wgt * cm[..., None]
