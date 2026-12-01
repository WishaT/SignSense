"""Sequences for the 4 moving letters (آ ج ڑ ہ) and the motion detector that decides when a movement happened.
Mirrored in the browser by web/assets/js/motion.js.

Per frame we keep the hand SHAPE (63 normalised coordinates, see landmarks.normalise) AND the hand's
MOVEMENT: wrist and index-tip positions relative to the first frame, measured in palm sizes. The old
version normalised every frame to the wrist, which erased exactly the movement that defines these letters.
"""
import numpy as np
from .landmarks import to_pixels, normalise, palm_size

T = 16            # every movement is resampled to 16 time steps
FRAME_DIM = 63 + 4


def frame_arrays(lm_seq, wh, mirror):
    """lm_seq (n,21,3) normalised MediaPipe coords of detected frames -> (shape (n,21,3), pos (n,2,2) pixel wrist/index tip, palm (n,))."""
    shp, pos, pal = [], [], []
    for lm in lm_seq:
        p = to_pixels(lm, *wh)
        if mirror:
            p[:, 0] = wh[0] - p[:, 0]
        q = normalise(p)
        if q is None:
            continue
        shp.append(q); pos.append(p[[0, 8], :2]); pal.append(palm_size(p - p[0]))
    return np.array(shp, np.float32), np.array(pos, np.float32), np.array(pal, np.float32)


def sequence_features(shp, pos, pal, T_=T):
    """Resample a movement to T_ steps -> (T_, 67): 63 shape coords + wrist (dx,dy) + index tip (dx,dy) relative to the start, in palm sizes."""
    n = len(shp)
    idx = np.linspace(0, n - 1, T_)
    lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, n - 1); f = (idx - lo)[:, None]
    s = shp.reshape(n, -1); S = s[lo] * (1 - f) + s[hi] * f
    scale = float(np.median(pal)) or 1.0
    rel = (pos - pos[0]) / scale; R = rel.reshape(n, -1); R = R[lo] * (1 - f) + R[hi] * f
    return np.concatenate([S, R], 1).astype(np.float32)


def flat_features(seq):
    """(T,67) -> fixed vector for classic classifiers: the sequence itself plus per-feature mean/std/min/max and path length."""
    vel = np.diff(seq, axis=0)
    path = np.linalg.norm(vel[:, 63:65], axis=1).sum(), np.linalg.norm(vel[:, 65:67], axis=1).sum()
    return np.concatenate([seq.ravel(), seq.mean(0), seq.std(0), seq.min(0), seq.max(0), np.array(path, np.float32)]).astype(np.float32)


def speed(prev_pos, pos, palm):
    """Movement between two frames in palm sizes (largest of wrist and index tip)."""
    return float(np.max(np.linalg.norm(pos - prev_pos, axis=1)) / max(palm, 1e-6))
