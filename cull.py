"""Photo culling: sharpness, exposure, closed eyes, near-duplicate groups -> best pick per group."""
import os
import numpy as np
import cv2

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
R_EYE = (159, 145, 33, 133)   # top, bottom, corner, corner
L_EYE = (386, 374, 362, 263)


def _load_small(path, n=1000):
    data = np.fromfile(path, dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR if path.lower().endswith((".jpg", ".jpeg", ".webp")) else cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    h, w = im.shape[:2]
    s = min(1.0, n / max(h, w))
    return cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im


def _dhash(gray):
    g = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def _ear(p, idx):
    t, b, c1, c2 = idx
    return float(np.linalg.norm(p[t] - p[b]) / (np.linalg.norm(p[c1] - p[c2]) + 1e-6))


def analyze(path, use_faces=True):
    im = _load_small(path)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    d = dict(path=path, name=os.path.basename(path), sharp=float(lap.var()),
             mean=float(gray.mean()), dark=float((gray < 25).mean()), bright=float((gray > 240).mean()),
             faces=0, ear=None, face_sharp=None, hash=_dhash(gray))
    if use_faces:
        try:
            import face
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            fs = face.detect(rgb)
            d["faces"] = len(fs)
            if fs:
                p = max(fs, key=lambda q: np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
                d["ear"] = min(_ear(p, R_EYE), _ear(p, L_EYE))
                x0, y0 = np.maximum(p.min(0), 0).astype(int)
                x1, y1 = p.max(0).astype(int)
                crop = lap[y0:y1, x0:x1]
                if crop.size > 100:
                    d["face_sharp"] = float(crop.var())
        except Exception:
            pass
    return d


def finish(items):
    """adds flags, score, duplicate groups"""
    if not items:
        return items
    med = float(np.median([i["face_sharp"] or i["sharp"] for i in items])) + 1e-6
    for i in items:
        sh = i["face_sharp"] or i["sharp"]
        flags = []
        if sh < 0.45 * med:
            flags.append("blurry")
        if i["mean"] < 45 or i["dark"] > 0.35:
            flags.append("dark")
        if i["mean"] > 215 or i["bright"] > 0.25:
            flags.append("bright")
        if i["ear"] is not None and i["ear"] < 0.14:
            flags.append("eyes closed")
        if i["faces"] == 0:
            flags.append("no face")
        i["flags"] = flags
        i["score"] = round(min(100.0, 100 * sh / (2.0 * med)) * (0.5 if "eyes closed" in flags else 1.0)
                           * (0.7 if "dark" in flags or "bright" in flags else 1.0), 1)
    gid, last = 0, None
    for i in sorted(items, key=lambda x: x["name"]):
        if last is not None and int((i["hash"] != last["hash"]).sum()) <= 12:
            i["group"] = last["group"]
        else:
            gid += 1
            i["group"] = gid
        last = i
    return items


def auto_pick(items):
    """keep the best photo of every duplicate group, never keep photos with flags blurry / eyes closed"""
    best = {}
    for i in items:
        if i["group"] not in best or i["score"] > best[i["group"]]["score"]:
            best[i["group"]] = i
    for i in items:
        i["keep"] = best[i["group"]] is i and not ({"blurry", "eyes closed"} & set(i["flags"]))
    return items


def scan_folder(folder, progress=None, use_faces=True):
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(EXTS)]
    items = []
    for n, f in enumerate(files, 1):
        try:
            items.append(analyze(f, use_faces))
        except Exception:
            pass
        if progress:
            progress(n, len(files))
    return auto_pick(finish(items))
