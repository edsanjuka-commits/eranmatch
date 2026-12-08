"""Skin tone tools: match skin to a reference photo, match body skin to the face, face fill light."""
import numpy as np
import cv2
import retouch

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def _lab(c):
    return cv2.cvtColor(np.clip(c, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def _rgb(l):
    return cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2RGB)


def _oval(shape, faces, grow=0.0):
    m = np.zeros(shape[:2], np.uint8)
    for p in faces or []:
        cv2.fillPoly(m, [np.round(p[OVAL]).astype(np.int32)], 255)
    if grow and m.any():
        fw = max(float(np.linalg.norm(p[234] - p[454])) for p in faces)
        k = max(3, int(fw * grow) | 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m.astype(np.float32) / 255.0


def skin_stats(rgb, mask):
    """weighted mean L,a,b of the skin"""
    if mask is None or mask.sum() < 200:
        return None
    lab = _lab(rgb)
    w = mask / mask.sum()
    return np.array([(lab[..., i] * w).sum() for i in range(3)], np.float32)


def _shift(rgb, mask, delta, limit=(12, 10, 10)):
    d = np.clip(delta, [-limit[0], -limit[1], -limit[2]], limit)
    lab = _lab(rgb)
    m = cv2.GaussianBlur(mask, (0, 0), max(1.0, max(rgb.shape[:2]) / 700.0))
    for i in range(3):
        lab[..., i] = lab[..., i] + m * d[i]
    return _rgb(lab)


def match_skin(rgb, mask, ref_stats, amt):
    """move the skin colour of this photo toward the reference skin (consistent skin tone across a set)"""
    cur = skin_stats(rgb, mask)
    if cur is None or ref_stats is None or not amt:
        return rgb
    return _shift(rgb, mask, (ref_stats - cur) * amt)


def body_to_face(rgb, pm, faces, amt):
    """make neck / arms / shoulders skin colour follow the face skin colour"""
    if not faces or not amt:
        return rgb
    sk = retouch.skin_mask(rgb, pm, faces)
    face = _oval(rgb.shape, faces)
    body = sk * (1 - _oval(rgb.shape, faces, 0.06))
    fs, bs = skin_stats(rgb, sk * face), skin_stats(rgb, body)
    if fs is None or bs is None:
        return rgb
    return _shift(rgb, body, (fs - bs) * amt, (10, 8, 8))


def fill_light(rgb, faces, amt):
    """lift facial shadows (harsh sun / uneven light) smoothly inside the face"""
    if not faces or not amt:
        return rgb
    h, w = rgb.shape[:2]
    lab = _lab(rgb)
    L = lab[..., 0]
    oval = cv2.GaussianBlur(_oval(rgb.shape, faces), (0, 0), max(2.0, max(h, w) / 300.0))
    low = cv2.GaussianBlur(L, (0, 0), max(3.0, max(h, w) / 60.0))
    gain = np.clip((np.percentile(low[oval > 0.5], 80) - low) / 40.0, 0, 1) if (oval > 0.5).any() else 0 * low
    lab[..., 0] = L + oval * gain * amt * 14
    return _rgb(lab)
