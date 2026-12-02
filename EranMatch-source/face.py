"""
Batch 3 engine: eyes, teeth, lips, makeup, hair.
Uses MediaPipe Face Mesh (478 landmarks incl. iris) - runs offline.
All functions: float32 RGB 0..1 in -> out.
"""
import numpy as np
import cv2
import retouch

# ---- landmark index sets (MediaPipe face mesh)
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
R_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
L_LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263]
R_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133]
L_UPPER = [362, 398, 384, 385, 386, 387, 388, 466, 263]
R_IRIS = [468, 469, 470, 471, 472]
L_IRIS = [473, 474, 475, 476, 477]
LIPS_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
R_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
L_BROW = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]

_fm = None


# ------------------------------------------------------------ helpers
def _mesh():
    global _fm
    if _fm is None:
        import mediapipe as mp
        _fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=10,
                                              refine_landmarks=True, min_detection_confidence=0.4)
    return _fm


def detect(rgb):
    """returns list of (478,2) float32 pixel landmarks"""
    h, w = rgb.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    u8 = (np.clip(small, 0, 1) * 255 + 0.5).astype(np.uint8)
    res = _mesh().process(u8)
    faces = []
    if res.multi_face_landmarks:
        for fl in res.multi_face_landmarks:
            faces.append(np.array([[q.x * w, q.y * h] for q in fl.landmark], np.float32))
    return faces


def hex2rgb(s, default=(1, 0, 0)):
    try:
        s = s.lstrip("#")
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:
        return default


def _lab(c):
    return cv2.cvtColor(np.clip(c, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def _rgb(lab):
    return cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)


def _col_lab(rgb3):
    return cv2.cvtColor(np.array([[rgb3]], np.float32), cv2.COLOR_RGB2LAB)[0, 0]


def _poly(shape, pts, blur=0.0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    m = m.astype(np.float32) / 255.0
    return cv2.GaussianBlur(m, (0, 0), blur) if blur > 0.3 else m


def _line(shape, pts, thick, blur=0.0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 255, max(1, int(round(thick))), cv2.LINE_AA)
    m = m.astype(np.float32) / 255.0
    return cv2.GaussianBlur(m, (0, 0), blur) if blur > 0.3 else m


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), max(0.5, float(s)))


def _fw(p):
    return float(np.linalg.norm(p[234] - p[454]))


# ------------------------------------------------------------ face features (run on a face crop)
def eyes(c, p, o):
    k = lambda n: o.get(n, 0) / 100.0
    if not any(k(n) for n in ("whiten", "brighten", "iris", "catchlight", "dark_circles", "color_amt", "redeye")):
        return c
    H, W = c.shape[:2]
    lab = _lab(c)
    L, a, b = [x.copy() for x in cv2.split(lab)]
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    sk = retouch.skin_mask(c)
    ov = _poly((H, W), p[OVAL])
    skin_ab = None
    if ov.sum() > 100:
        wgt = sk * ov
        if wgt.sum() > 50:
            skin_ab = (float((a * wgt).sum() / wgt.sum()), float((b * wgt).sum() / wgt.sum()))
    chroma = np.hypot(a, b)
    tgt = _col_lab(hex2rgb(o.get("color", "#6b4423"), (0.42, 0.27, 0.14)))
    for cont, lower, iris in ((R_EYE, R_LOWER, R_IRIS), (L_EYE, L_LOWER, L_IRIS)):
        ep = p[cont]
        ew = float(np.linalg.norm(p[cont[0]] - p[cont[8]]))
        if ew < 8:
            continue
        em = _poly((H, W), ep, ew * 0.03)
        ic = p[iris[0]]
        ir = float(np.mean(np.linalg.norm(p[iris[1:]] - ic, axis=1)))
        dist = np.hypot(xx - ic[0], yy - ic[1])
        disc = np.clip((ir * 1.05 - dist) / (ir * 0.12 + 1e-3), 0, 1) * em
        sclera = em * (1 - np.clip((ir * 1.25 - dist) / (ir * 0.2 + 1e-3), 0, 1)) \
            * np.clip((L - 35) / 20, 0, 1) * np.clip((32 - chroma) / 14, 0, 1)
        if k("redeye"):
            red = np.clip((a - 22) / 10.0, 0, 1) * np.clip((70 - L) / 30.0, 0, 1) * np.clip((ir * 1.1 - dist) / (ir * 0.2 + 1e-3), 0, 1) * em
            kk = k("redeye") * red
            a = a * (1 - kk * 0.9)
            L = L * (1 - kk * 0.45)
        if k("whiten"):
            kk = k("whiten") * sclera
            L = L + kk * (np.minimum(100, L + 14) - L)
            a = a * (1 - kk * 0.7)
            b = b * (1 - kk * 0.7)
        if k("brighten"):
            det = L - _blur(L, ew * 0.07)
            L = L + em * k("brighten") * (1.0 * det + 2.5)
        if k("iris"):
            g = 1 + disc * k("iris") * 0.6
            a, b = a * g, b * g
            L = L + disc * k("iris") * 0.6 * (L - _blur(L, ir * 0.5))
        if k("catchlight"):
            hl = np.clip((L - 55) / 35, 0, 1) * disc
            L = L + k("catchlight") * 30 * _blur(hl, ir * 0.12)
        if k("color_amt"):
            iw = disc * np.clip((dist / (ir + 1e-3) - 0.38) / 0.2, 0, 1)
            kk = k("color_amt") * iw
            a = a + (tgt[1] - a) * kk
            b = b + (tgt[2] - b) * kk
            L = L + (tgt[0] - L) * 0.3 * kk
        if k("dark_circles"):
            pts = p[lower]
            down = pts + np.array([0, ew * 0.38], np.float32)
            um = _poly((H, W), np.vstack([pts, down[::-1]]), ew * 0.16) * (1 - em)
            kk = k("dark_circles") * um
            L = L + kk * 8
            if skin_ab:
                a = a + (skin_ab[0] - a) * kk * 0.6
                b = b + (skin_ab[1] - b) * kk * 0.6
        chroma = np.hypot(a, b)
    return _rgb(cv2.merge([L, a, b]))


def teeth(c, p, o):
    kk = o.get("whiten", 0) / 100.0
    if not kk:
        return c
    H, W = c.shape[:2]
    inner = _poly((H, W), p[LIPS_IN], max(0.6, _fw(p) * 0.004))
    if inner.sum() < 30:
        return c
    lab = _lab(c)
    L, a, b = [x.copy() for x in cv2.split(lab)]
    t = inner * np.clip((L - 50) / 15, 0, 1) * np.clip((42 - np.hypot(a, b)) / 10, 0, 1) * kk
    b = b * (1 - t * 0.7)
    a = a * (1 - t * 0.4)
    L = L + t * 0.18 * (100 - L)
    return _rgb(cv2.merge([L, a, b]))


def lips(c, p, o):
    amt, br, gl = o.get("amt", 0) / 100.0, o.get("brightness", 0) / 100.0, o.get("gloss", 0) / 100.0
    if not (amt or br or gl):
        return c
    H, W = c.shape[:2]
    mw = float(np.linalg.norm(p[61] - p[291]))
    bl = max(0.6, mw * 0.012)
    outer = _poly((H, W), p[LIPS_OUT], bl)
    inner = _poly((H, W), p[LIPS_IN], bl)
    is_open = inner.sum() / (outer.sum() + 1e-3) > 0.12
    lm = outer * (1 - inner) if is_open else outer
    lab = _lab(c)
    L, a, b = [x.copy() for x in cv2.split(lab)]
    if amt:
        t = _col_lab(hex2rgb(o.get("color", "#c2185b"), (0.76, 0.09, 0.36)))
        k = amt * lm
        a = a + (t[1] - a) * k
        b = b + (t[2] - b) * k
        L = L + (t[0] - L) * 0.35 * k
    if br:
        L = L + lm * br * 12
    if gl:
        det = np.clip(L - _blur(L, mw * 0.08), 0, None)
        L = L + lm * gl * (det * 2.0 + 0.0)
        L = L + lm * gl * 14 * _blur(np.clip((L - np.percentile(L[lm > 0.5], 80)) / 15, 0, 1) if (lm > 0.5).any() else L * 0, mw * 0.03)
    return _rgb(cv2.merge([L, a, b]))


def makeup(c, p, o):
    k = lambda n: o.get(n, 0) / 100.0
    if not any(k(n) for n in ("blush", "contour", "liner", "lashes", "shadow", "brows", "foundation")):
        return c
    H, W = c.shape[:2]
    fw = _fw(p)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    ov = _poly((H, W), p[OVAL], fw * 0.01)
    sk = retouch.skin_mask(c)
    out = c
    if k("foundation"):
        m = np.clip(sk * ov, 0, 1)
        out = retouch.even_tone(out, m, k("foundation") * 0.7, k("foundation") * 0.3)
        lab = _lab(out)
        L, a, b = cv2.split(lab)
        out = _rgb(cv2.merge([L + m * k("foundation") * 3.5, a, b]))
    lab = _lab(out)
    L, a, b = [x.copy() for x in cv2.split(lab)]
    if k("blush"):
        t = _col_lab(hex2rgb(o.get("blush_color", "#e57373"), (0.9, 0.45, 0.45)))
        r = fw * 0.13
        for idx in (205, 425):
            ctr = p[idx]
            d2 = ((xx - ctr[0]) ** 2 + (yy - ctr[1]) ** 2) / (2 * r * r)
            m = np.exp(-d2) * ov * np.clip(sk * 2, 0, 1) * k("blush") * 0.55
            a = a + (t[1] - a) * m
            b = b + (t[2] - b) * m
            L = L - m * 3
    if k("contour"):
        er = cv2.erode(ov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.09) + 1,) * 2))
        band = _blur(np.clip(ov - er, 0, 1), fw * 0.05)
        top, bot = p[10][1], p[152][1]
        lowerhalf = np.clip((yy - top) / (bot - top + 1e-3) * 1.6 - 0.35, 0, 1)
        m = band * lowerhalf * np.clip(sk * 2, 0, 1) * k("contour")
        L = L - m * 7
        b = b + m * 1.5
    if k("shadow"):
        t = _col_lab(hex2rgb(o.get("shadow_color", "#8d6e63"), (0.55, 0.43, 0.39)))
        for cont, up in ((R_EYE, R_UPPER), (L_EYE, L_UPPER)):
            ew = float(np.linalg.norm(p[cont[0]] - p[cont[8]]))
            pts = p[up]
            lid = pts + np.array([0, -ew * 0.32], np.float32)
            m = _poly((H, W), np.vstack([pts, lid[::-1]]), ew * 0.1) * k("shadow") * 0.7
            a = a + (t[1] - a) * m * 0.7
            b = b + (t[2] - b) * m * 0.7
            L = L - m * 5
    if k("liner") or k("lashes"):
        for cont, up in ((R_EYE, R_UPPER), (L_EYE, L_UPPER)):
            ew = float(np.linalg.norm(p[cont[0]] - p[cont[8]]))
            if k("liner"):
                m = _line((H, W), p[up], ew * 0.035, ew * 0.012) * k("liner")
                L = L * (1 - m) + 8 * m
                a, b = a * (1 - m * 0.8), b * (1 - m * 0.8)
            if k("lashes"):
                m = _line((H, W), p[up] + np.array([0, -ew * 0.02], np.float32), ew * 0.07, ew * 0.03) * k("lashes") * 0.6
                L = L * (1 - m) + 10 * m
    if k("brows"):
        for br in (R_BROW, L_BROW):
            bw = float(np.linalg.norm(p[br[0]] - p[br[4]]))
            m = _poly((H, W), p[br], bw * 0.03) * k("brows")
            L = L - m * 12
            a, b = a * (1 - m * 0.3), b * (1 - m * 0.3)
    return _rgb(cv2.merge([L, a, b]))


def apply_face(rgb, S, faces=None):
    """S: dict(eyes=..., teeth=..., lips=..., makeup=...). returns rgb, faces"""
    secs = [("eyes", eyes), ("teeth", teeth), ("lips", lips), ("makeup", makeup)]
    active = any(any(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                     for k, v in S.get(n, {}).items()) for n, _ in secs)
    if not active:
        return rgb, faces
    if faces is None:
        faces = detect(rgb)
    out = rgb.copy()
    H, W = out.shape[:2]
    for p in faces:
        fw = _fw(p)
        x0, y0 = np.maximum(p.min(0) - fw * 0.25, 0).astype(int)
        x1, y1 = np.minimum(p.max(0) + fw * 0.25, [W, H]).astype(int)
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        crop = out[y0:y1, x0:x1].copy()
        q = p - np.array([x0, y0], np.float32)
        for n, fn in secs:
            if S.get(n):
                crop = fn(crop, q, S[n])
        out[y0:y1, x0:x1] = np.clip(crop, 0, 1)
    return out, faces


# ------------------------------------------------------------ hair (full image)
def hair_mask(rgb, pm, faces):
    """float mask 0..1 (full size) of dark hair connected to the head; needs the person mask"""
    h, w = rgb.shape[:2]
    s = min(1.0, 1200.0 / max(h, w))
    sw, sh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    pms = cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_LINEAR)
    lab_s = _lab(small)
    L = lab_s[..., 0]
    chroma = np.hypot(lab_s[..., 1], lab_s[..., 2])
    # hair = dark AND near-neutral (dress shade / skin shadow have more chroma)
    cand = ((pms > 0.5) & (L < 40) & (chroma < 15)).astype(np.uint8)
    ring = None
    if faces:
        ovs = np.zeros((sh, sw), np.uint8)
        for p in faces:
            cv2.fillPoly(ovs, [np.round(p[OVAL] * s).astype(np.int32)], 1)
        fw = max(_fw(p) for p in faces) * s
        ovd = cv2.dilate(ovs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.03) + 1,) * 2))
        ring = cv2.dilate(ovs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.12) + 1,) * 2)) - ovs
        cand = cand * (1 - ovd)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.002 * sw * sh:
            continue
        if ring is None or (ring[lbl == i] > 0).any():
            keep[i] = True
    m = keep[lbl].astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, max(sw, sh) / 500.0))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR).clip(0, 1)


def flyaway_clean(rgb, hm, amt):
    """remove thin stray hairs that stick out of the hair mass (inpaint from the background)"""
    h, w = rgb.shape[:2]
    s = min(1.0, 1400.0 / max(h, w))
    sw, sh = max(1, int(w * s)), max(1, int(h * s))
    ms = max(sw, sh)
    hs = (cv2.resize(hm, (sw, sh), interpolation=cv2.INTER_AREA) > 0.4).astype(np.uint8)
    k = max(3, int(ms * (0.004 + 0.010 * amt)) | 1)
    core = cv2.morphologyEx(hs, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    core = cv2.dilate(core, np.ones((3, 3), np.uint8))
    thin = hs & (1 - core)
    # only strands near the hair mass (not random dark things)
    near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(ms * 0.07) + 1,) * 2))
    thin = thin & near
    n, lbl, st, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    ok = st[:, cv2.CC_STAT_AREA] >= 4
    ok[0] = False
    thin = ok[lbl].astype(np.uint8)
    if thin.sum() == 0:
        return rgb
    thin = cv2.dilate(thin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    full = cv2.resize(thin, (w, h), interpolation=cv2.INTER_NEAREST)
    u8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    inp = cv2.inpaint(u8, full, 4, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(full.astype(np.float32), (0, 0), max(0.8, max(h, w) / 1500.0))[..., None]
    return rgb * (1 - soft) + inp * soft


def hair(rgb, pm, faces, o):
    k = lambda n: o.get(n, 0) / 100.0
    if not any(k(n) for n in ("color_amt", "lum", "shine", "flyaway")) and not o.get("lum", 0):
        return rgb
    if pm is None:
        return rgb
    hm = hair_mask(rgb, pm, faces)
    if hm.sum() < 200:
        return rgb
    out = rgb
    if k("flyaway"):
        out = flyaway_clean(out, hm, k("flyaway"))
    if k("color_amt") or o.get("lum", 0) or k("shine"):
        lab = _lab(out)
        L, a, b = [x.copy() for x in cv2.split(lab)]
        if k("shine"):
            L = L + hm * k("shine") * 1.2 * (L - _blur(L, max(rgb.shape[:2]) / 600.0))
        lum = o.get("lum", 0) / 100.0
        if lum:
            L = L + hm * lum * 35 * (0.35 + 0.65 * np.clip(L / 45.0, 0, 1))
        if k("color_amt"):
            t = _col_lab(hex2rgb(o.get("color", "#5d3a1a"), (0.36, 0.23, 0.10)))
            kk = k("color_amt") * hm
            vis = np.clip(L / 35.0, 0.35, 1.0)  # dark hair needs lift before color shows
            L = L + kk * np.clip(t[0] - L, 0, None) * 0.5
            a = a + (t[1] * vis - a) * kk
            b = b + (t[2] * vis - b) * kk
        out = _rgb(cv2.merge([L, a, b]))
    return np.clip(out, 0, 1)
