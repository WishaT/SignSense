"""Shared hand-landmark preparation. The SAME steps run in training (Python) and in the browser
(web/assets/js/features.js), so live input is prepared exactly like training input.

Input: 21 MediaPipe landmarks as (x, y, z) with x, y normalised to the image (0..1) and z on the
same scale as x. They are converted to pixel units, so the hand shape is not stretched by the image
aspect ratio.

Steps
1. pixel units: X = x*w, Y = y*h, Z = z*w
2. wrist to the origin
3. mirror left hands (X -> -X) so every hand looks like a right hand (see `canonical_mirror`)
4. divide by the palm size (mean of wrist-index MCP, wrist-middle MCP, wrist-pinky MCP and
   index MCP-pinky MCP distances in 2-D). Palm size does not change with finger bending,
   unlike "largest distance from the wrist".
5. features: 63 coordinates + 10 fingertip-fingertip distances + 5 fingertip-wrist distances
   + 15 finger-joint bend cosines + palm normal (3) + hand direction (2) = 98 values.
Rotation is NOT removed: in PSL the direction a finger points (up, sideways, down) changes the letter.
"""
import numpy as np

TIPS = [4, 8, 12, 16, 20]
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
N_FEATURES = 98
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def to_pixels(lm, w, h):
    """lm: (21,3) normalised MediaPipe landmarks -> (21,3) pixel units."""
    a = np.asarray(lm, np.float32).reshape(21, 3).copy()
    a[:, 0] *= w; a[:, 1] *= h; a[:, 2] *= w
    return a


def palm_size(p):
    d = lambda i, j: np.linalg.norm(p[i, :2] - p[j, :2])
    return (d(0, 5) + d(0, 9) + d(0, 17) + d(5, 17)) / 4.0


def normalise(p_px, mirror=False):
    """(21,3) pixel landmarks -> (21,3) wrist-centred, palm-scaled, optionally mirrored."""
    p = np.asarray(p_px, np.float32).reshape(21, 3) - np.asarray(p_px, np.float32).reshape(21, 3)[0]
    if mirror:
        p[:, 0] *= -1
    s = palm_size(p)
    return p / s if s > 1e-6 else None


def features(p):
    """(21,3) normalised landmarks -> (98,) feature vector."""
    f = [p.ravel()]
    tips = p[TIPS]
    f.append(np.array([np.linalg.norm(tips[i] - tips[j]) for i in range(5) for j in range(i + 1, 5)], np.float32))
    f.append(np.linalg.norm(tips, axis=1))
    cos = []
    for ch in CHAINS:
        for k in range(1, 4):
            u, v = p[ch[k]] - p[ch[k - 1]], p[ch[k + 1]] - p[ch[k]]
            cos.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)))
    f.append(np.array(cos, np.float32))
    n = np.cross(p[5] - p[0], p[17] - p[0]); f.append(n / (np.linalg.norm(n) + 1e-6))
    d = p[9, :2] - p[0, :2]; f.append(d / (np.linalg.norm(d) + 1e-6))
    return np.concatenate(f).astype(np.float32)


def canonical_mirror(handedness_label):
    """MediaPipe Tasks reports the real hand on un-mirrored images (checked on this data: 79 of 84 UAlpha40
    signers are 'Right', and a right-handed webcam test only matches the dataset WITHOUT mirroring).
    Left hands are mirrored, so every hand looks like a right hand to the classifier."""
    return handedness_label == 'Left'


def feature_matrix(lm, wh, handedness, mode='canonical'):
    """Batch version. lm (N,21,3) normalised MediaPipe coords, wh (N,2), handedness (N,) labels.
    mode: 'canonical' mirrors hands MediaPipe labels 'Left'; 'none' never mirrors; 'flip' mirrors all.
    Returns (F (N,98) float32, ok (N,) bool)."""
    F = np.zeros((len(lm), N_FEATURES), np.float32); ok = np.zeros(len(lm), bool)
    for i in range(len(lm)):
        m = canonical_mirror(handedness[i]) if mode == 'canonical' else (mode == 'flip')
        p = normalise(to_pixels(lm[i], *wh[i]), mirror=m)
        if p is not None and np.isfinite(p).all():
            F[i] = features(p); ok[i] = True
    return F, ok


def rotate2d(p, deg):
    """Rotate normalised landmarks in the image plane (training augmentation)."""
    t = np.deg2rad(deg); c, s = np.cos(t), np.sin(t)
    q = p.copy(); q[:, 0], q[:, 1] = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
    return q


def hand_box(p_px, w, h, margin=1.5):
    """Square crop around the hand in pixel units: (x0, y0, x1, y1), may extend past the image."""
    x0, y0 = p_px[:, 0].min(), p_px[:, 1].min(); x1, y1 = p_px[:, 0].max(), p_px[:, 1].max()
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * margin
    return int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)


def crop_hand(img, p_px, size=224, margin=1.5, fill=(128, 128, 128)):
    """Square hand crop resized to size x size; areas outside the image are filled with grey."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = hand_box(p_px, w, h, margin)
    side = max(1, x1 - x0, y1 - y0); x1, y1 = x0 + side, y0 + side      # exact square (rounding can differ by a pixel)
    canvas = np.empty((side, side, 3), np.uint8); canvas[:] = fill
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    import cv2
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
