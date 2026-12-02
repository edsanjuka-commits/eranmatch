"""
Body reshape (MediaPipe Pose landmarks): arms, waist, hips, legs, shoulders.
Squeezes the body across its own axis with soft falloff; small amounts only look natural.
Straight lines close to the body can bend slightly - keep amounts moderate.
"""
import numpy as np
import cv2

_pose = None


def _model():
    global _pose
    if _pose is None:
        import mediapipe as mp
        _pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                       enable_segmentation=False, min_detection_confidence=0.4)
    return _pose


def detect(rgb):
    """returns (33,3) array x,y (pixels), visibility  or None"""
    h, w = rgb.shape[:2]
    s = min(1.0, 1280.0 / max(h, w))
    sm = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    res = _model().process((np.clip(sm, 0, 1) * 255 + 0.5).astype(np.uint8))
    if not res.pose_landmarks:
        return None
    return np.array([[q.x * w, q.y * h, q.visibility] for q in res.pose_landmarks.landmark], np.float32)


def _squeeze(D, X, Y, a, b, amt, radius_f=0.45, t_center=None, t_sigma=None):
    """narrow the body part around segment a->b by amt (0..1): content moves toward the axis"""
    ab = b - a
    L2 = float(ab @ ab) + 1e-6
    L = np.sqrt(L2)
    t = ((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / L2
    tc = np.clip(t, 0, 1)
    cx, cy = a[0] + tc * ab[0], a[1] + tc * ab[1]
    vx, vy = X - cx, Y - cy
    dist = np.hypot(vx, vy)
    R = radius_f * L
    fall = np.exp(-(dist ** 2) / (2 * R * R))
    if t_center is None:
        along = np.clip(np.sin(np.clip(t, 0, 1) * np.pi), 0, 1) ** 0.7  # soft ends
    else:
        along = np.exp(-((t - t_center) ** 2) / (2 * t_sigma ** 2))
    k = 1.0 - amt * 0.22 * fall * along          # width factor (<1 = narrower)
    D[0] += vx * (1.0 / k - 1.0)
    D[1] += vy * (1.0 / k - 1.0)


def reshape_body(rgb, o, pts=None):
    k = lambda n: o.get(n, 0) / 100.0
    if not any(k(n) for n in ("arms", "waist", "hips", "legs", "shoulders")):
        return rgb
    pts = detect(rgb) if pts is None else pts
    if pts is None:
        return rgb
    H, W = rgb.shape[:2]
    vis = lambda i: pts[i][2] > 0.45
    P = lambda i: pts[i][:2]
    used = []
    if vis(11) and vis(12):
        sw = np.linalg.norm(P(11) - P(12))
    else:
        sw = None
    x0, y0, x1, y1 = 0, 0, W, H
    crop = rgb
    h, w = H, W
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    D = [np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)]
    did = False
    if k("arms"):
        for s_, e_, w_ in ((11, 13, 15), (12, 14, 16)):
            if vis(s_) and vis(e_):
                _squeeze(D, X, Y, P(s_), P(e_), k("arms"), 0.55); did = True
                if vis(w_):
                    _squeeze(D, X, Y, P(e_), P(w_), k("arms") * 0.8, 0.5)
    if k("waist") and vis(11) and vis(12) and vis(23) and vis(24):
        sh_m, hip_m = (P(11) + P(12)) / 2, (P(23) + P(24)) / 2
        _squeeze(D, X, Y, sh_m, hip_m, k("waist") * 1.4, 0.75, t_center=0.62, t_sigma=0.18); did = True
    if k("hips") and vis(23) and vis(24):
        hip_m = (P(23) + P(24)) / 2
        knee_m = (P(25) + P(26)) / 2 if vis(25) and vis(26) else hip_m + np.array([0, (sw or 200) * 0.9], np.float32)
        _squeeze(D, X, Y, hip_m, knee_m, k("hips") * 1.2, 0.6, t_center=0.12, t_sigma=0.2); did = True
    if k("legs"):
        for h_, kn, an in ((23, 25, 27), (24, 26, 28)):
            if vis(h_) and vis(kn):
                _squeeze(D, X, Y, P(h_), P(kn), k("legs"), 0.5); did = True
                if vis(an):
                    _squeeze(D, X, Y, P(kn), P(an), k("legs"), 0.5)
    if k("shoulders") and sw:
        c = (P(11) + P(12)) / 2
        for i in (11, 12):
            v = c - P(i)
            n = np.linalg.norm(v) + 1e-6
            g = np.exp(-((X - P(i)[0]) ** 2 + (Y - P(i)[1]) ** 2) / (2 * (sw * 0.28) ** 2))
            D[0] -= (v[0] / n * sw * 0.05 * k("shoulders")) * g
            D[1] -= (v[1] / n * sw * 0.05 * k("shoulders")) * g
        did = True
    if not did:
        return rgb
    taper = np.clip(np.minimum(np.minimum(X, W - 1 - X), np.minimum(Y, H - 1 - Y)) / (0.05 * max(H, W)), 0, 1)
    D[0] *= taper  # no pulling of content from outside the frame
    D[1] *= taper
    return np.clip(cv2.remap(crop, X + D[0], Y + D[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)
