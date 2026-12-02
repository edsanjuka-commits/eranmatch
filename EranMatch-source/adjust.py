"""
Batch 2 engine: basic adjustments, HSL, curves, 3-way grading, auto dodge&burn,
effects (glow, mist, halation, vignette, bg blur), sharpen, crop/straighten.
All functions: float32 RGB 0..1 in -> out.
"""
import colorsys
import numpy as np
import cv2

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _luma(rgb):
    return (rgb @ LUMA).astype(np.float32)


def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def _ratio(rgb, y, y2):
    r = np.clip((y2 + 1e-4) / (y + 1e-4), 0, 4)[..., None]
    return rgb * r


def srgb2lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin2srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def _blur(x, sig):
    """gaussian blur, computed on a downscaled copy for speed (large sigmas)"""
    h, w = x.shape[:2]
    sc = min(1.0, 800.0 / max(h, w))
    xs = cv2.resize(x, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1 else x
    xb = cv2.GaussianBlur(xs, (0, 0), max(0.8, sig * sc))
    if sc < 1:
        xb = cv2.resize(xb, (w, h), interpolation=cv2.INTER_LINEAR)
    return xb


# ------------------------------------------------------------------ basic
def basic(rgb, s):
    g = lambda k: s.get(k, 0) / 100.0
    out = rgb
    if g("exposure") or g("temp") or g("tint"):
        lin = srgb2lin(out) * (2.0 ** (g("exposure") * 2.0))
        lin[..., 0] *= 1 + 0.3 * g("temp")
        lin[..., 2] *= 1 - 0.3 * g("temp")
        lin[..., 1] *= 1 - 0.15 * g("tint")
        out = lin2srgb(lin)
    if any(g(k) for k in ("contrast", "highlights", "shadows", "whites", "blacks")):
        y = np.clip(_luma(out), 0, 1)
        y2 = y.copy()
        c = g("contrast")
        if c >= 0:
            y2 = y2 + c * (y * y * (3 - 2 * y) - y)
        else:
            y2 = y2 + (-c) * ((0.5 + (y - 0.5) * 0.5) - y)
        y2 += g("highlights") * 0.3 * _ss(0.45, 1.0, y)
        y2 += g("shadows") * 0.3 * (1 - _ss(0.0, 0.55, y))
        y2 += g("whites") * 0.15 * _ss(0.7, 1.0, y)
        y2 += g("blacks") * 0.15 * (1 - _ss(0.0, 0.3, y))
        out = _ratio(out, y, np.clip(y2, 0, 1))
    sat, vib = g("saturation"), g("vibrance")
    if sat or vib:
        y = _luma(out)[..., None]
        c = out.max(-1, keepdims=True) - out.min(-1, keepdims=True)
        f = 1 + sat + vib * np.clip(1 - c * 2.0, 0, 1)
        out = y + (out - y) * np.clip(f, 0, 3)
    return np.clip(out, 0, 1).astype(np.float32)


# ------------------------------------------------------------------ HSL
HSL_BANDS = [("red", 0, 40), ("orange", 30, 35), ("yellow", 60, 45), ("green", 120, 70),
             ("aqua", 180, 70), ("blue", 240, 55), ("purple", 270, 40), ("magenta", 300, 50)]


def hsl(rgb, s):
    if not s or not any(v for b in s.values() for v in b.values()):
        return rgb
    hsv = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    dh = np.zeros_like(H)
    ds = np.zeros_like(H)
    dv = np.zeros_like(H)
    for name, center, width in HSL_BANDS:
        b = s.get(name)
        if not b or not any(b.values()):
            continue
        d = np.abs(((H - center + 180) % 360) - 180)
        w = np.clip(1 - d / width, 0, 1)
        dh += w * b.get("hue", 0) / 100.0 * 30
        ds += w * b.get("sat", 0) / 100.0
        dv += w * b.get("lum", 0) / 100.0 * 0.5
    sw = np.clip(S * 3, 0, 1)  # greys untouched
    H2 = (H + dh * sw) % 360
    S2 = np.clip(S * (1 + ds * sw), 0, 1)
    V2 = np.clip(V * (1 + dv * sw), 0, 1)
    return cv2.cvtColor(cv2.merge([H2, S2, V2]).astype(np.float32), cv2.COLOR_HSV2RGB)


# ------------------------------------------------------------------ curves
def curves(rgb, s):
    a, b, c = [s.get(k, 0) / 100.0 * 0.12 for k in ("shadows", "mids", "highlights")]
    if not (a or b or c):
        return rgb
    xs = np.array([0, .25, .5, .75, 1.0])
    ys = xs + np.array([0, a, b, c, 0])
    t = np.linspace(0, 1, 1024)
    lut = np.interp(t, xs, ys)
    k = np.hanning(61)
    k /= k.sum()
    lut = np.clip(np.convolve(np.pad(lut, 30, mode="edge"), k, mode="valid"), 0, 1)
    y = np.clip(_luma(rgb), 0, 1)
    y2 = np.interp(y, t, lut).astype(np.float32)
    return _ratio(rgb, y, y2)


# ------------------------------------------------------------------ 3-way grade
def grade3(rgb, s):
    if not s or not any(z.get("amt", 0) for z in s.values()):
        return rgb
    y = _luma(rgb)
    ws = 1 - _ss(0.0, 0.55, y)
    wh = _ss(0.45, 1.0, y)
    wm = np.clip(1 - ws - wh, 0, 1)
    out = rgb.copy()
    for k, w in (("shadows", ws), ("mids", wm), ("highlights", wh)):
        z = s.get(k)
        if not z or not z.get("amt", 0):
            continue
        col = np.array(colorsys.hsv_to_rgb((z.get("hue", 0) % 360) / 360.0, 1, 1), np.float32)
        tint = col - col.mean()
        out += w[..., None] * (z["amt"] / 100.0 * 0.12) * tint
    return np.clip(out, 0, 1)


# ------------------------------------------------------------------ auto dodge & burn
def dnb(rgb, s, mask=None):
    ev, ct = s.get("even", 0) / 100.0, s.get("contour", 0) / 100.0
    if not (ev or ct):
        return rgb
    h, w = rgb.shape[:2]
    m = max(h, w)
    y = np.clip(_luma(rgb), 0, 1)
    y2 = y.copy()
    if ev:  # dodge dark areas / burn bright areas toward the subject average
        big = _blur(y, m / 8.0)
        ref = float((big * mask).sum() / (mask.sum() + 1e-6)) if mask is not None else float(big.mean())
        y2 = y2 - ev * 0.6 * (big - ref)
    if ct:  # contour: local contrast
        y2 = y2 + ct * 0.8 * (y - _blur(y, m / 60.0))
    k = 1.0 if mask is None else np.clip(mask, 0, 1)
    return _ratio(rgb, y, np.clip(y + (y2 - y) * k, 0, 1))


# ------------------------------------------------------------------ effects
def glow(rgb, amt):
    if amt <= 0:
        return rgb
    m = max(rgb.shape[:2])
    g = _blur(np.clip(rgb - 0.55, 0, None) / 0.45, m / 45.0)
    return np.clip(1 - (1 - rgb) * (1 - np.clip(g * amt * 0.9, 0, 0.95)), 0, 1)


def mist(rgb, black, white):
    out = rgb
    m = max(rgb.shape[:2])
    if black > 0:
        out = out + (_blur(out, m / 90.0) - out) * black * 0.55
        out = 0.5 + (out - 0.5) * (1 - 0.18 * black) + 0.03 * black
    if white > 0:
        out = 1 - (1 - out) * (1 - np.clip(_blur(out, m / 70.0) * white * 0.4, 0, 0.9))
        out = out + 0.02 * white
    return np.clip(out, 0, 1)


def halation(rgb, amt):
    if amt <= 0:
        return rgb
    m = max(rgb.shape[:2])
    hl = np.clip((_luma(rgb) - 0.78) / 0.22, 0, 1)
    b = _blur(hl, m / 55.0)[..., None]
    return np.clip(rgb + b * np.array([1, 0.38, 0.14], np.float32) * amt * 0.7, 0, 1)


def vignette(rgb, amt, size=50, feather=60):
    if not amt:
        return rgb
    h, w = rgb.shape[:2]
    xs = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    ys = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    r = np.sqrt(xs * xs + ys * ys) / 1.414
    start = size / 100.0 * 0.9
    v = _ss(start, start + 0.1 + feather / 100.0 * 0.6, r)[..., None]
    a = amt / 100.0
    if a > 0:
        return np.clip(rgb * (1 - a * v * 0.8), 0, 1)
    return np.clip(rgb + (1 - rgb) * (-a) * v * 0.6, 0, 1)


def bg_blur(rgb, amt, pm):
    if amt <= 0 or pm is None:
        return rgb
    m = max(rgb.shape[:2])
    bl = _blur(rgb, m / 60.0 * amt * 2.0)
    k = np.clip(pm, 0, 1)[..., None]
    return rgb * k + bl * (1 - k)


def sharpen(rgb, amount, radius=10, skin=None):
    if amount <= 0:
        return rgb
    m = max(rgb.shape[:2])
    y = np.clip(_luma(rgb), 0, 1)
    d = y - cv2.GaussianBlur(y, (0, 0), max(0.5, m / 4000.0 * radius / 10.0))
    k = 1.0 if skin is None else (1 - 0.6 * skin)
    return _ratio(rgb, y, np.clip(y + amount * 1.2 * d * k, 0, 1))


# ------------------------------------------------------------------ crop / straighten
RATIOS = {"1:1": 1.0, "4:5": 4 / 5, "5:4": 5 / 4, "3:2": 3 / 2, "2:3": 2 / 3,
          "16:9": 16 / 9, "9:16": 9 / 16, "3:4": 3 / 4, "4:3": 4 / 3}


def geometry(img, pm, angle, aspect, center=None):
    """rotate (auto-zoom, no borders) + aspect crop; the mask follows the image"""
    h, w = img.shape[:2]
    out, m = img, pm
    if abs(angle) > 0.01:
        th = np.deg2rad(abs(angle))
        s = np.cos(th) + np.sin(th) * max(w, h) / min(w, h)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, s)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        if m is not None:
            m = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if aspect in RATIOS:
        r = RATIOS[aspect]
        cw, ch = w, h
        if w / h > r:
            cw = int(round(h * r))
        else:
            ch = int(round(w / r))
        cx = w / 2 if center is None else center[0] * w
        cy = h / 2 if center is None else center[1] * h
        x0 = int(np.clip(cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        out = out[y0:y0 + ch, x0:x0 + cw]
        if m is not None:
            m = m[y0:y0 + ch, x0:x0 + cw]
    return np.ascontiguousarray(out), (None if m is None else np.ascontiguousarray(m))


def radial_blur(rgb, amt):
    """spin blur around the centre, centre stays sharp"""
    if amt <= 0:
        return rgb
    h, w = rgb.shape[:2]
    n, maxdeg = 9, amt / 100.0 * 5.0
    acc = np.zeros_like(rgb)
    for k in range(n):
        ang = (k / (n - 1) - 0.5) * 2 * maxdeg
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        acc += cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    acc /= n
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / 1.414
    f = np.clip((r - 0.25) / 0.6, 0, 1)[..., None]
    return rgb * (1 - f) + acc * f


def zoom_blur(rgb, amt):
    """zoom burst blur from the centre, centre stays sharp"""
    if amt <= 0:
        return rgb
    h, w = rgb.shape[:2]
    n, mx = 9, 1.0 + amt / 100.0 * 0.08
    acc = np.zeros_like(rgb)
    for k in range(n):
        sc = 1.0 + (mx - 1.0) * k / (n - 1)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, sc)
        acc += cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    acc /= n
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / 1.414
    f = np.clip((r - 0.2) / 0.6, 0, 1)[..., None]
    return rgb * (1 - f) + acc * f
