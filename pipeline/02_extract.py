"""Step 2: hand landmarks (MediaPipe Hand Landmarker) for every kept image and every video frame,
plus a square hand crop of every image (for the image models).

Outputs (data/processed/):
  image_landmarks.npz   lm (N,21,3) normalised coords, wh (N,2), detected, handedness, hand_score, rel_path order
  image_landmarks.csv   rel_path, label, subject, generated, detected, handedness, hand_score, retry
  crops/<label>/<file>.jpg   224x224 hand crops (only where a hand was found)
  video_landmarks.npz   lm (V,T,21,3), mask (V,T), wh (V,2), fps (V,), n_frames (V,), handedness (V,T)
Run: .venv\\Scripts\\python.exe pipeline\\02_extract.py
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense.landmarks import to_pixels, crop_hand  # noqa: E402

RAWROOT = None
OUT = os.path.join(ROOT, 'data', 'processed'); CROPS = os.path.join(OUT, 'crops')
MODEL = os.path.join(ROOT, 'models', 'mediapipe', 'hand_landmarker.task')
_det = None


def raw_root():
    import pipeline_paths
    return pipeline_paths.raw_root()


def _init():
    global _det
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    _det = (mp, vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3)))


def detect(rgb):
    """Largest detected hand -> (lm (21,3) normalised, handedness label, score) or None."""
    mp, det = _det
    h, w = rgb.shape[:2]; s = 640 / max(h, w)
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    if not res.hand_landmarks:
        return None
    best, area = None, -1
    for lm, hd in zip(res.hand_landmarks, res.handedness):
        a = np.array([[p.x, p.y, p.z] for p in lm], np.float32)
        ar = np.ptp(a[:, 0]) * w * np.ptp(a[:, 1]) * h
        if ar > area:
            best, area = (a, hd[0].category_name, float(hd[0].score)), ar
    return best


def do_image(args):
    rel, path, label = args
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return rel, None
    if max(img.shape[:2]) > 1600:
        img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); retry = 0
    r = detect(rgb)
    if r is None:                                    # hand touching the border: pad and retry
        pad = int(0.25 * max(rgb.shape[:2])); rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE); retry = 1
        r = detect(rgb)
    h, w = rgb.shape[:2]
    if r is None:
        return rel, {'detected': False, 'retry': retry, 'w': w, 'h': h}
    lm, hand, score = r
    crop = crop_hand(rgb, to_pixels(lm, w, h))
    d = os.path.join(CROPS, label); os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, os.path.splitext(os.path.basename(rel))[0] + '.jpg'), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return rel, {'detected': True, 'retry': retry, 'w': w, 'h': h, 'lm': lm, 'handedness': hand, 'hand_score': score}


def do_video(args):
    rel, path = args
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    T = len(frames); lms = np.zeros((T, 21, 3), np.float32); mask = np.zeros(T, bool); hands = [''] * T
    h, w = (frames[0].shape[:2] if frames else (0, 0))
    for t, fr in enumerate(frames):
        r = detect(fr)
        if r is not None:
            lms[t], hands[t], _ = r; mask[t] = True
    return rel, {'lm': lms, 'mask': mask, 'w': w, 'h': h, 'fps': fps, 'hands': hands}


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    root = raw_root()
    meta = pd.read_csv(os.path.join(ROOT, 'data', 'interim', 'clean_metadata.csv'))
    imgs = meta[meta.media == 'image'].reset_index(drop=True); vids = meta[meta.media == 'video'].reset_index(drop=True)
    os.makedirs(CROPS, exist_ok=True)
    t0 = time.time(); res = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        for i, (rel, r) in enumerate(ex.map(do_image, [(p, os.path.join(root, p), l) for p, l in zip(imgs.rel_path, imgs.label)], chunksize=32)):
            res[rel] = r
            if i % 2000 == 0:
                print(f'images {i}/{len(imgs)}  {time.time() - t0:.0f}s', flush=True)
    N = len(imgs); lm = np.zeros((N, 21, 3), np.float32); wh = np.zeros((N, 2), np.float32)
    det = np.zeros(N, bool); hand = np.array([''] * N, dtype=object); score = np.zeros(N, np.float32); retry = np.zeros(N, int)
    for i, p in enumerate(imgs.rel_path):
        r = res.get(p)
        if not r:
            continue
        wh[i] = (r['w'], r['h']); det[i] = r['detected']; retry[i] = r['retry']
        if r['detected']:
            lm[i] = r['lm']; hand[i] = r['handedness']; score[i] = r['hand_score']
    np.savez_compressed(os.path.join(OUT, 'image_landmarks.npz'), lm=lm, wh=wh, detected=det, handedness=hand.astype(str), hand_score=score,
                        rel_path=np.array(list(imgs.rel_path), dtype='U'))
    imgs.assign(detected=det, handedness=hand, hand_score=score, retry=retry)[
        ['rel_path', 'label', 'subject', 'generated', 'detected', 'handedness', 'hand_score', 'retry']].to_csv(os.path.join(OUT, 'image_landmarks.csv'), index=False)
    print(f'images done in {time.time() - t0:.0f}s | hand found {det.mean():.1%} | needed padding retry {retry.sum()}')

    t0 = time.time(); vres = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        for rel, r in ex.map(do_video, [(p, os.path.join(root, p)) for p in vids.rel_path]):
            vres[rel] = r
    T = max(len(r['mask']) for r in vres.values()); V = len(vids)
    vl = np.zeros((V, T, 21, 3), np.float32); vm = np.zeros((V, T), bool); vwh = np.zeros((V, 2), np.float32)
    vfps = np.zeros(V, np.float32); vn = np.zeros(V, int); vh = np.full((V, T), '', dtype=object)
    for i, p in enumerate(vids.rel_path):
        r = vres[p]; n = len(r['mask'])
        vl[i, :n] = r['lm']; vm[i, :n] = r['mask']; vwh[i] = (r['w'], r['h']); vfps[i] = r['fps']; vn[i] = n; vh[i, :n] = r['hands']
    np.savez_compressed(os.path.join(OUT, 'video_landmarks.npz'), lm=vl, mask=vm, wh=vwh, fps=vfps, n_frames=vn,
                        handedness=vh.astype(str), rel_path=np.array(list(vids.rel_path), dtype='U'), label=np.array(list(vids.label), dtype='U'),
                        subject=np.array(list(vids.subject), dtype='U'))
    print(f'videos done in {time.time() - t0:.0f}s | frames with a hand {vm.sum() / vn.sum():.1%} | longest video {T} frames')


if __name__ == '__main__':
    main()
