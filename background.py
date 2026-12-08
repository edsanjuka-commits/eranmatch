"""
Background tools: replace (solid / gradient / photo / blurred), subject move-scale-rotate-flip,
auto removal of other people (background persons) with offline inpainting.
float32 RGB 0..1, pm = subject mask 0..1.
"""
import numpy as np
import cv2


def _hex(s, d=(1.0, 1.0, 1.0)):
    try:
        s = s.lstrip("#")
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:
        return d


def refine_alpha(rgb, pm):
    """snap the AI mask to real edges (hair) with a guided filter and tighten the fringe"""
    a = np.clip((pm - 0.15) / 0.7, 0, 1).astype(np.float32)
    h, w = rgb.shape[:2]
    r = max(4, int(max(h, w) / 350))
    try:
        guide = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        a = cv2.ximgproc.guidedFilter(guide, a, r, 1e-3)
    except Exception:
        a = cv2.GaussianBlur(a, (0, 0), max(1.0, r / 3))
    return np.clip(a, 0, 1).astype(np.float32)


def decontaminate(rgb, alpha):
    """remove the old background colour that bleeds into the edge pixels"""
    h, w = rgb.shape[:2]
    core = (alpha > 0.97).astype(np.float32)
    s = max(3.0, max(h, w) / 250.0)
    num = cv2.GaussianBlur(rgb * core[..., None], (0, 0), s)
    den = cv2.GaussianBlur(core, (0, 0), s)[..., None]
    est = num / np.maximum(den, 1e-4)
    edge = (np.clip(alpha, 0, 1) * (1 - np.clip(alpha, 0, 1)) * 4)[..., None]  # 1 on semi transparent pixels
    use = (den > 0.02).astype(np.float32)
    return rgb * (1 - edge * use * 0.85) + est * (edge * use * 0.85)


def make_plate(shape, o, rgb=None, alpha=None):
    """the new background image"""
    h, w = shape[:2]
    mode = o.get("mode", "None")
    if mode == "Solid color":
        return np.ones((h, w, 3), np.float32) * np.array(_hex(o.get("color", "#ffffff")), np.float32)
    if mode == "Gradient":
        c1, c2 = np.array(_hex(o.get("color", "#ffffff")), np.float32), np.array(_hex(o.get("color2", "#bbbbbb")), np.float32)
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        return np.broadcast_to(c1 * (1 - t) + c2 * t, (h, w, 3)).copy()
    if mode == "Photo":
        path = o.get("file", "")
        try:
            data = np.fromfile(path, dtype=np.uint8) if path else None
        except Exception:
            data = None
        im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None and data.size else None
        if im is None:
            return None
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        s = max(h / im.shape[0], w / im.shape[1])  # cover fit
        im = cv2.resize(im, (int(np.ceil(im.shape[1] * s)), int(np.ceil(im.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        y0, x0 = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
        plate = im[y0:y0 + h, x0:x0 + w].copy()
        bl = o.get("blur", 0) / 100.0
        return cv2.GaussianBlur(plate, (0, 0), bl * max(h, w) / 60.0) if bl > 0.01 else plate
    return None


def _fill_plate(rgb, alpha, blur_amt):
    """original background with the subject removed (out of focus plate), used when the subject is moved"""
    h, w = rgb.shape[:2]
    s = 320.0 / max(h, w)
    sm = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    am = cv2.resize(alpha, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA)
    hole = cv2.dilate((am > 0.15).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    u8 = (np.clip(sm, 0, 1) * 255).astype(np.uint8)
    fill = cv2.inpaint(u8, hole, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    plate = cv2.resize(fill, (w, h), interpolation=cv2.INTER_CUBIC)
    plate = cv2.GaussianBlur(plate, (0, 0), max(2.0, max(h, w) / 90.0))
    return np.clip(plate, 0, 1)


def replace_background(rgb, pm, o):
    """o: mode, color, color2, file, blur, feather, scale, dx, dy, rotate, flip.  returns rgb, alpha(transformed)"""
    mode = o.get("mode", "None")
    sc, dx, dy, rot, flip = o.get("scale", 100) / 100.0, o.get("dx", 0), o.get("dy", 0), o.get("rotate", 0), o.get("flip", False)
    moved = abs(sc - 1) > 0.005 or dx or dy or abs(rot) > 0.01 or flip
    if pm is None or (mode == "None" and not moved):
        return rgb, pm
    h, w = rgb.shape[:2]
    alpha = refine_alpha(rgb, pm)
    fg = decontaminate(rgb, alpha)
    plate = make_plate(rgb.shape, o, rgb, alpha)
    if plate is None:  # keep the original background (only the subject moved)
        plate = _fill_plate(rgb, alpha, 0) if moved else rgb
    if moved:
        ys, xs = np.nonzero(alpha > 0.5)
        if len(xs) == 0:
            return rgb, pm
        cx, cy = float(xs.mean()), float(ys.max())  # scale from the feet / bottom of subject
        M = cv2.getRotationMatrix2D((cx, cy), rot, sc)
        M[0, 2] += dx / 100.0 * w
        M[1, 2] += dy / 100.0 * h
        if flip:
            F = np.array([[-1, 0, w - 1], [0, 1, 0]], np.float32)
            M = np.vstack([M, [0, 0, 1]]) @ np.vstack([F, [0, 0, 1]])
            M = M[:2]
            # flip first, then the move
            M = (np.vstack([cv2.getRotationMatrix2D((w - 1 - cx, cy), rot, sc), [0, 0, 1]]) @ np.vstack([F, [0, 0, 1]]))[:2]
            M[0, 2] += dx / 100.0 * w
            M[1, 2] += dy / 100.0 * h
        fg = cv2.warpAffine(fg, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        alpha = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    f = o.get("feather", 20) / 100.0
    if f > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), f * max(h, w) / 800.0 + 0.3)
    out = fg * alpha[..., None] + plate * (1 - alpha[..., None])
    return np.clip(out, 0, 1).astype(np.float32), alpha


def remove_people(rgb, pm, faces, amt):
    """remove the OTHER persons (not the main subject) and fill the hole with offline inpainting"""
    if pm is None or not amt:
        return rgb
    h, w = rgb.shape[:2]
    s = min(1.0, 1000.0 / max(h, w))
    sw, sh = max(1, int(w * s)), max(1, int(h * s))
    m = (cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return rgb
    main = None
    if faces:
        big = max(faces, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        cx, cy = big.mean(0) * s
        main = lbl[int(np.clip(cy, 0, sh - 1)), int(np.clip(cx, 0, sw - 1))]
    if not main:
        main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    thr = (0.0015 + 0.004 * (1 - amt / 100.0)) * sw * sh  # strong setting also removes smaller people
    hole = np.zeros((sh, sw), np.uint8)
    for i in range(1, n):
        if i != main and st[i, cv2.CC_STAT_AREA] >= thr:
            hole[lbl == i] = 255
    if not hole.any():
        return rgb
    hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(3, int(sw / 120)) + 1,) * 2))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    u8 = (np.clip(small, 0, 1) * 255).astype(np.uint8)
    try:
        filled = np.zeros_like(u8)
        cv2.xphoto.inpaint(u8, 255 - hole, filled, cv2.xphoto.INPAINT_FSR_FAST)
    except Exception:
        filled = cv2.inpaint(u8, hole, 7, cv2.INPAINT_TELEA)
    filled = filled.astype(np.float32) / 255.0
    up = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    mk = cv2.GaussianBlur(cv2.resize(hole, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0, (0, 0), max(1.5, max(h, w) / 600.0))[..., None]
    return rgb * (1 - mk) + up * mk
