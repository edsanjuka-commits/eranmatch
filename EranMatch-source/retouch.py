"""
Skin retouch engine (Phase 1)
- skin mask (LAB hue/chroma gates + optional person mask)
- blemish / spot removal (DoG detection + inpaint, small blobs only)
- skin tone evening + redness reduction (normalized convolution in LAB a/b)
- frequency separation smoothing (bilateral on low band, texture kept)
All functions take / return float32 RGB 0..1.
"""
import numpy as np
import cv2


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)


def _rgb(lab):
    return cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)


def _down(img, n):
    h, w = img.shape[:2]
    s = n / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


_EX = {
    "eyes": [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
             [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]],
    "brows": [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]],
    "lips": [[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]],
}


def feature_exclusion(shape, faces):
    """0..1 mask that is 1 on eyes / brows / lips (dilated) so skin retouch never touches them"""
    h, w = shape[:2]
    ex = np.zeros((h, w), np.uint8)
    for p in faces or []:
        fw = float(np.linalg.norm(p[234] - p[454]))
        for key, grow in (("eyes", 0.035), ("brows", 0.02), ("lips", 0.02)):
            for idx in _EX[key]:
                cv2.fillPoly(ex, [np.round(p[idx]).astype(np.int32)], 255)
        k = max(3, int(fw * 0.03) | 1)
        ex = cv2.dilate(ex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = ex.astype(np.float32) / 255.0
    return cv2.GaussianBlur(m, (0, 0), max(1.0, max(h, w) / 800.0)) if m.any() else m


def skin_mask(rgb, pmask=None, faces=None):
    h, w = rgb.shape[:2]
    m = max(h, w)
    L, a, b = cv2.split(_lab(rgb))
    c = np.hypot(a, b)
    hd = np.degrees(np.arctan2(b, a)) % 360
    hue = np.clip(1 - np.abs(hd - 52) / 34.0, 0, 1)
    chroma = np.clip((c - 5) / 6.0, 0, 1) * np.clip((55 - c) / 8.0, 0, 1)  # lips/flowers out
    light = np.clip((L - 14) / 14.0, 0, 1) * np.clip((98 - L) / 8.0, 0, 1)
    mk = (hue * chroma * light).astype(np.float32)
    mk = cv2.GaussianBlur(mk, (0, 0), max(1.0, m / 600.0))
    if pmask is not None:
        mk = mk * np.clip(pmask, 0, 1)
    mk = np.clip(mk * 1.5, 0, 1).astype(np.float32)
    if faces:
        mk = mk * (1 - feature_exclusion(rgb.shape, faces))
    return mk


def remove_spots(rgb, mask, amt):
    """detect small blobs (pimples / marks), heal the colour of the LOW band only and keep
    skin texture, so no flat 'plastic' patches. amt caps how much of the skin may be touched."""
    h, w = rgb.shape[:2]
    m = max(h, w)
    small = _down(rgb, 1600)
    sh, sw = small.shape[:2]
    msm = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) if (sh, sw) != (h, w) else mask
    ms = max(sh, sw)
    sk = msm > 0.5
    if int(sk.sum()) < 500:
        return rgb
    lab = _lab(small)
    L, a = lab[..., 0], lab[..., 1]
    k2 = max(5, int(ms * 0.012) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
    dark = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, se)  # small dark blobs
    red = cv2.morphologyEx(a, cv2.MORPH_TOPHAT, se)  # small red blobs
    score = np.maximum(dark / 6.0, red / 5.0)
    cap = 0.002 + 0.02 * amt  # fraction of skin pixels that may be healed
    t = max(1.0, float(np.quantile(score[sk], 1 - cap)))
    spot = ((score > t) & sk & (L > 32)).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(spot, connectivity=8)
    if n <= 1:
        return rgb
    areas = stats[:, cv2.CC_STAT_AREA]
    ok = (areas >= 3) & (areas <= (ms * 0.010) ** 2)
    ok[0] = False
    keep = ok[lbl].astype(np.uint8)
    if int(keep.sum()) == 0:
        return rgb
    rd = max(1, int(round(ms / 700)))
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rd + 1, 2 * rd + 1)))
    full = cv2.resize(keep, (w, h), interpolation=cv2.INTER_NEAREST) if (sh, sw) != (h, w) else keep
    sig = max(1.5, m * 0.004)
    low = cv2.GaussianBlur(rgb, (0, 0), sig)
    high = rgb - low
    u8 = (np.clip(low, 0, 1) * 255 + 0.5).astype(np.uint8)
    low_h = cv2.inpaint(u8, full, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(full.astype(np.float32), (0, 0), max(1.0, m / 1200.0))[..., None]
    healed = low_h + high * 0.45  # texture stays, spot colour goes
    return rgb * (1 - soft) + healed * soft


def even_tone(rgb, mask, amt, red):
    h, w = rgb.shape[:2]
    lab = _lab(rgb)
    L, a, b = cv2.split(lab)
    sm = _down(lab, 800)
    sh, sw = sm.shape[:2]
    wk = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) if (sh, sw) != (h, w) else mask
    ms = max(sh, sw)

    def nconv(x, s):
        return cv2.GaussianBlur(x * wk, (0, 0), s) / (cv2.GaussianBlur(wk, (0, 0), s) + 1e-4)

    full_w = mask
    outs = []
    for i, ch in enumerate((a, b)):
        x = sm[..., 1 + i]
        corr = -(nconv(x, max(2.0, ms / 150.0)) - nconv(x, max(6.0, ms / 20.0))) * amt
        corr = cv2.resize(corr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) if (sh, sw) != (h, w) else corr
        outs.append(ch + corr * full_w)
    a2, b2 = outs
    if red > 0:
        a2 = a2 - red * 5.0 * np.clip((a2 - 10) / 10.0, 0, 1) * full_w
    return _rgb(cv2.merge([L, a2.astype(np.float32), b2.astype(np.float32)]))


def smooth_skin(rgb, mask, amt, texture):
    h, w = rgb.shape[:2]
    m = max(h, w)
    low = cv2.GaussianBlur(rgb, (0, 0), max(1.5, m / 350.0))
    high = rgb - low  # fine texture / pores layer
    sm = _down(low, 1200)
    ms = max(sm.shape[:2])
    for _ in range(2):
        sm = cv2.bilateralFilter(sm, 9, 0.08, max(3.0, ms / 120.0))
    low_s = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR) if sm.shape[:2] != (h, w) else sm
    res = low_s + high * texture
    k = (amt * mask)[..., None]
    return rgb + (res - rgb) * k


def soften_mid(rgb, mask, amt):
    """scars / pores / uneven bumps live in the MID band: soften only low-amplitude mid detail,
    strong edges (hair, lips, eyelids) and the finest grain are left alone"""
    h, w = rgb.shape[:2]
    m = max(h, w)
    a = cv2.GaussianBlur(rgb, (0, 0), max(1.0, m / 1100.0))
    b = cv2.GaussianBlur(rgb, (0, 0), max(3.0, m / 260.0))
    mid = a - b
    ml = np.abs(mid).mean(-1, keepdims=True)
    wgt = np.exp(-(ml / 0.05) ** 2)
    return rgb - mid * (amt * 0.85) * wgt * mask[..., None]


def retouch(rgb, o, pmask=None, faces=None):
    """o: dict(smooth, texture, blemish, even, redness) all 0..100"""
    rgb = rgb.astype(np.float32)
    mask = skin_mask(rgb, pmask, faces)
    out = rgb
    if o.get("blemish", 0) > 0:
        out = remove_spots(out, mask, o["blemish"] / 100.0)
    if o.get("even", 0) > 0 or o.get("redness", 0) > 0:
        out = even_tone(out, mask, o.get("even", 0) / 100.0, o.get("redness", 0) / 100.0)
    if o.get("pores", 0) > 0:
        out = soften_mid(out, mask, o["pores"] / 100.0)
    if o.get("smooth", 0) > 0:
        out = smooth_skin(out, mask, o["smooth"] / 100.0, o.get("texture", 70) / 100.0)
    return np.clip(out, 0, 1)
