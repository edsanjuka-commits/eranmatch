"""
EranMatch - reference based color matching (Windows / PySide6 + OpenCV)
- Works in LAB, zone aware (shadows / mids / highlights)
- Skin protect, hue clamp, high-frequency detail untouched
- Apply to: Both / Subject / Background (AI mask)
- Batch export (same size, same format, 16-bit kept for TIFF/PNG) + .cube LUT
"""
import os
import json
import numpy as np
import cv2
import retouch
import adjust
import face
import reshape
import body
import tone
import background

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


# ---------------------------------------------------------------- IO
def load(path):
    ext = os.path.splitext(path)[1].lower()
    data = np.fromfile(path, dtype=np.uint8)  # unicode-safe on Windows
    flag = cv2.IMREAD_COLOR if ext in (".jpg", ".jpeg", ".webp") else cv2.IMREAD_UNCHANGED
    img = cv2.imdecode(data, flag)  # IMREAD_COLOR applies EXIF rotation
    if img is None:
        raise IOError("Cannot read " + path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    depth = 65535.0 if img.dtype == np.uint16 else 255.0
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / depth
    return rgb, img.dtype


def save(path, rgb, dtype, fmt="Same", quality=100, long_edge=0, keep16=True):
    """fmt: Same / JPG / PNG / TIFF"""
    base, ext0 = os.path.splitext(path)
    ext = {"JPG": ".jpg", "PNG": ".png", "TIFF": ".tif"}.get(fmt, ext0.lower())
    path = base + ext
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    if long_edge and max(rgb.shape[:2]) > long_edge:
        s = long_edge / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (int(rgb.shape[1] * s), int(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if dtype == np.uint16 and keep16 and ext in (".png", ".tif", ".tiff"):
        out = (rgb * 65535 + 0.5).astype(np.uint16)
    else:
        out = (rgb * 255 + 0.5).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise IOError("Cannot encode " + path)
    buf.tofile(path)
    return path


def down(img, n):
    h, w = img.shape[:2]
    s = n / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)


# ---------------------------------------------------------------- color engine
def zone_w(L):
    ws = np.clip(1 - L / 50.0, 0, 1)
    wh = np.clip((L - 50.0) / 50.0, 0, 1)
    return ws, 1 - ws - wh, wh


def zone_stats(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    nw = 1.0 / (1.0 + (np.hypot(a, b) / 25.0) ** 2)  # saturated content colors count less
    res = []
    for w in zone_w(L):
        q = w * nw
        s = float(q.sum()) + 1e-6
        res.append((float((q * a).sum()) / s, float((q * b).sum()) / s, s / w.size))
    hist = np.histogram(np.clip(L, 0, 100), bins=101, range=(-0.5, 100.5))[0].astype(np.float64)
    return res, hist, float(np.hypot(a, b).mean())


def soft(d, lim=24.0):
    return lim * np.tanh(d / lim)  # limits shifts when lighting differs a lot


def build_params(src_lab, ref_lab):
    sz, sH, sC = zone_stats(src_lab)
    rz, rH, rC = zone_stats(ref_lab)
    shifts = []
    for (sa, sb, sf), (ra, rb, rf) in zip(sz, rz):
        fade = min(1.0, min(sf, rf) / 0.05)  # tiny zones -> weak influence
        shifts.append((soft(ra - sa) * fade, soft(rb - sb) * fade))
    cs = np.cumsum(sH) / sH.sum()
    cr = np.cumsum(rH) / rH.sum()
    tone = np.interp(cs, cr, np.arange(101))  # tone curve: src luminance -> ref luminance
    tone = np.convolve(np.pad(tone, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    return {"z": shifts, "tone": tone,
            "gain": float(np.clip(rC / (sC + 1e-6), 0.75, 1.35))}


def grade(rgb, P, o):
    lab = to_lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    ws, wm, wh = zone_w(L)
    (sa, sb), (ma, mb), (ha, hb) = P["z"]
    c0 = np.hypot(a, b)
    nw = 1.0 / (1.0 + (c0 / 25.0) ** 2)  # tint neutrals fully, protect saturated colors
    a2 = a + nw * (ws * sa + wm * ma + wh * ha)
    b2 = b + nw * (ws * sb + wm * mb + wh * hb)
    c2 = np.hypot(a2, b2) * P["gain"]
    h0 = np.arctan2(b, a)
    h2 = np.arctan2(b2, a2)
    dh = np.arctan2(np.sin(h2 - h0), np.cos(h2 - h0))
    lim = np.deg2rad(o["hue"])
    dh = np.clip(dh, -lim, lim)  # hue can never flip (black->red etc.)
    c3 = np.clip(c2, c0 * 0.4, c0 * 2 + 4)
    a3 = c3 * np.cos(h0 + dh)
    b3 = c3 * np.sin(h0 + dh)
    wn = np.clip(c0 / 8.0, 0, 1)  # near-neutral pixels: hue is unstable, allow tint
    af = a2 * (1 - wn) + a3 * wn
    bf = b2 * (1 - wn) + b3 * wn

    if o["skin"]:
        hd = np.degrees(h0) % 360
        ms = (np.clip(1 - np.abs(hd - 40) / 28.0, 0, 1)
              * np.clip((c0 - 6) / 6.0, 0, 1)
              * np.clip((L - 15) / 15.0, 0, 1))
        k = 1 - 0.5 * ms
        af = a + (af - a) * k
        bf = b + (bf - b) * k

    Lm = np.interp(L, np.arange(101), P["tone"]).astype(np.float32)
    L2 = L + 25.0 * np.tanh((Lm - L) / 25.0) * (o["tone"] / 100.0)
    out = cv2.cvtColor(cv2.merge([x.astype(np.float32) for x in (L2, af, bf)]), cv2.COLOR_LAB2RGB)
    return out


def subject_mask(rgb_small):
    import segment
    return segment.predict(rgb_small)


def get_mask(rgb, mode):
    if mode == "Both":
        return None
    h, w = rgb.shape[:2]
    m = subject_mask(down(rgb, 1024))
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), max(2.0, max(h, w) / 400.0))  # feather = no halo
    return 1 - m if mode == "Background" else m


def run_match(rgb, ref_lab, o, mask=None):
    P = build_params(to_lab(down(rgb, 800)), ref_lab)
    h, w = rgb.shape[:2]
    low = cv2.GaussianBlur(rgb, (0, 0), max(2.0, max(h, w) / 250.0))
    g = grade(low, P, o)  # only low frequency (color/tone) is graded
    m = 1.0 if mask is None else mask[..., None]
    # result = original + (graded_low - low): high-frequency detail stays untouched
    return rgb + (g - low) * (o["strength"] / 100.0) * m, P


def _active(d):
    return any(isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0 for v in d.values())


def _stage1(rgb, ref_lab, S, mode, cache=None):
    """crop -> reshape -> remove people -> retouch/face/hair/clothes -> skin tone -> background ->
    adjust/HSL/curves/grade/D&B -> reference match -> effects -> sharpen"""
    g, rt, fx, dn, sh = S["geo"], S["rt"], S["fx"], S["dnb"], S["sharp"]
    bgo, sko = S.get("bg", {}), S.get("skin", {})
    face_on = any(_active(S.get(n, {})) for n in ("eyes", "teeth", "lips", "makeup"))
    hair_on = _active(S.get("hair", {}))
    reshape_on = _active(S.get("reshape", {}))
    body_on = _active(S.get("body", {}))
    cloth_on = _active(S.get("cloth", {}))
    skin_on = _active(sko)
    bg_move = (abs(bgo.get("scale", 100) - 100) > 0.5 or bool(bgo.get("dx", 0)) or bool(bgo.get("dy", 0))
               or bool(bgo.get("rotate", 0)) or bool(bgo.get("flip", False)))
    bg_on = bgo.get("mode", "None") != "None" or bg_move
    rm_on = bgo.get("remove_people", 0) > 0
    pm = None
    required = (mode != "Both" or fx["bgblur"] > 0 or g["subject_crop"] or hair_on or cloth_on or bg_on or rm_on)
    optional = rt["on"] or dn["even"] > 0 or skin_on
    if cache is not None and "pm" in cache:
        pm = cache["pm"]
    elif required:
        pm = get_mask(rgb, "Subject")
    elif optional:
        try:
            pm = get_mask(rgb, "Subject")
        except Exception:
            pm = None
    if cache is not None and pm is not None:
        cache["pm"] = pm

    if abs(g["angle"]) > 0.01 or g["aspect"] != "Original":
        center = None
        if g["subject_crop"] and pm is not None and (pm > 0.5).any():
            ys, xs = np.where(pm > 0.5)
            center = (xs.mean() / rgb.shape[1], ys.mean() / rgb.shape[0])
        rgb, pm = adjust.geometry(rgb, pm, g["angle"], g["aspect"], center)

    if reshape_on:  # geometry first, landmarks are re-detected afterwards
        rgb = reshape.reshape_faces(rgb, face.detect(rgb), S["reshape"])
    if body_on:
        rgb = body.reshape_body(rgb, S["body"])
    if (reshape_on or body_on) and pm is not None:
        pm = get_mask(rgb, "Subject")  # the body changed shape, so the cutout must follow it
    need_faces = (rt["on"] or face_on or hair_on or cloth_on or rm_on
                  or sko.get("body_face", 0) > 0 or sko.get("fill", 0) > 0)
    faces = face.detect(rgb) if need_faces else None
    if rm_on and pm is not None:
        rgb = background.remove_people(rgb, pm, faces, bgo["remove_people"])
    if rt["on"]:
        rgb = retouch.retouch(rgb, rt, pm, faces)
    if face_on:
        rgb, faces = face.apply_face(rgb, S, faces)
    if hair_on and pm is not None:
        rgb = face.hair(rgb, pm, faces, S["hair"])
    if cloth_on and pm is not None:
        rgb = reshape.smooth_clothes(rgb, pm, faces, S["cloth"].get("wrinkles", 0))
    if skin_on:
        if sko.get("match", 0) > 0 and ref_lab is not None:
            ref_rgb = cv2.cvtColor(ref_lab.astype(np.float32), cv2.COLOR_LAB2RGB)
            rs = tone.skin_stats(ref_rgb, retouch.skin_mask(ref_rgb))
            rgb = tone.match_skin(rgb, retouch.skin_mask(rgb, pm, faces), rs, sko["match"] / 100.0)
        if sko.get("body_face", 0) > 0:
            rgb = tone.body_to_face(rgb, pm, faces, sko["body_face"] / 100.0)
        if sko.get("fill", 0) > 0:
            rgb = tone.fill_light(rgb, faces, sko["fill"] / 100.0)
    if bg_on and pm is not None:
        rgb, pm = background.replace_background(rgb, pm, bgo)
    return rgb, pm


def _stage2(rgb, pm, ref_lab, S, mode):
    """tone / colour / effects part: cheap, runs again on every slider move"""
    fx, dn, sh = S["fx"], S["dnb"], S["sharp"]
    if pm is None and (mode != "Both" or fx["bgblur"] > 0):
        pm = get_mask(rgb, "Subject")
    rgb = adjust.basic(rgb, S["basic"])
    rgb = adjust.hsl(rgb, S["hsl"])
    rgb = adjust.curves(rgb, S["curve"])
    rgb = adjust.grade3(rgb, S["grade"])
    rgb = adjust.dnb(rgb, dn, pm)

    P = None
    if ref_lab is not None:
        mask = None if mode == "Both" else (pm if mode == "Subject" else 1 - pm)
        rgb, P = run_match(rgb, ref_lab, S["match"], mask)

    rgb = adjust.bg_blur(rgb, fx["bgblur"] / 100.0, pm)
    rgb = adjust.glow(rgb, fx["glow"] / 100.0)
    rgb = adjust.mist(rgb, fx["black_mist"] / 100.0, fx["white_mist"] / 100.0)
    rgb = adjust.halation(rgb, fx["halation"] / 100.0)
    rgb = adjust.radial_blur(rgb, fx.get("radial", 0))
    rgb = adjust.zoom_blur(rgb, fx.get("zoom", 0))
    rgb = adjust.vignette(rgb, fx["vignette"], fx["vsize"], fx["vfeather"])
    if sh["amount"] > 0:
        sk = retouch.skin_mask(rgb, pm) if sh["skinsafe"] else None
        rgb = adjust.sharpen(rgb, sh["amount"] / 100.0, sh["radius"], sk)
    return np.clip(rgb, 0, 1).astype(np.float32), P




STAGE1_KEYS = ("geo", "rt", "eyes", "teeth", "lips", "makeup", "hair", "reshape", "body", "cloth", "skin", "bg")


def pipeline(rgb, ref_lab, S, mode, cache=None):
    """crop -> reshape -> remove people -> retouch/face/hair/clothes -> skin tone -> background  (stage 1, cached)
    then adjust/HSL/curves/grade/D&B -> reference match -> effects -> sharpen  (stage 2)"""
    ref_key = None if ref_lab is None else (ref_lab.shape, round(float(ref_lab.mean()), 3))
    key = json.dumps({k: S.get(k) for k in STAGE1_KEYS}, sort_keys=True, default=str) + repr(ref_key)
    if cache is not None and cache.get("s1_key") == key:
        out, pm = cache["s1"]
    else:
        out, pm = _stage1(rgb, ref_lab, S, mode, cache)
        if cache is not None:
            cache["s1_key"], cache["s1"] = key, (out, pm)
    return _stage2(out, pm, ref_lab, S, mode)


def export_cube(path, P, o, size=33):
    g = np.linspace(0, 1, size, dtype=np.float32)
    B, G, R = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([R, G, B], -1).reshape(-1, 1, 3).astype(np.float32)
    out = grid + (grade(grid, P, o) - grid) * (o["strength"] / 100.0)
    out = np.clip(out.reshape(-1, 3), 0, 1)
    with open(path, "w") as f:
        f.write('TITLE "EranMatch"\nLUT_3D_SIZE %d\n' % size)
        for r, g_, b in out:
            f.write("%.6f %.6f %.6f\n" % (r, g_, b))


