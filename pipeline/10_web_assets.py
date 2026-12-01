"""Step 10: pictures and data for the website.
  web/assets/models/shapes.json     average hand shape (canonical, palm units) of every letter and of space/delete,
                                    used to draw hands on the site (drawn from data, not invented)
  web/assets/img/letters/NN.jpg     one representative ORIGINAL dataset photo per static letter, the WHOLE photo
                                    (resized, not cropped), chosen as the photo whose landmarks are closest to the
                                    letter's typical shape among photos the label audit agrees with. UAlpha40, CC BY 4.0.
  web/assets/img/letters/NN.webm    one real dataset video per moving letter (hand found in every frame, length close
                                    to the letter's typical length), looping in the guide; NN.jpg is its first frame
  web/letters.html                  the letter guide page
"""
import json, os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_paths import raw_root  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense import letters as L  # noqa: E402
from signsense.landmarks import normalise, to_pixels, canonical_mirror  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed'); WEB = os.path.join(ROOT, 'web'); IMG = os.path.join(WEB, 'assets', 'img', 'letters')
os.makedirs(IMG, exist_ok=True)


def fit(img, max_side):
    h, w = img.shape[:2]; s = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def guide_video(root, lab, out_base):
    """Pick the clearest dataset video of a moving letter and write it as a small looping WebM + first-frame JPG."""
    v = dict(np.load(os.path.join(P, 'video_landmarks.npz'), allow_pickle=True))
    rows = [i for i in range(len(v['rel_path'])) if v['label'][i] == lab]
    det = np.array([v['mask'][i, :int(v['n_frames'][i])].mean() for i in rows]); n = np.array([int(v['n_frames'][i]) for i in rows])
    ok = det >= det.max() - 0.02
    best = rows[int(np.argmin(np.where(ok, np.abs(n - np.median(n)), 1e9)))]
    cap = cv2.VideoCapture(os.path.join(root, str(v['rel_path'][best]))); fps = cap.get(cv2.CAP_PROP_FPS) or 30; frames = []
    while True:
        ok_, f = cap.read()
        if not ok_:
            break
        frames.append(f)
    cap.release()
    # zoom to the area the hand moves through (all detected frames), with a wide margin so the whole movement shows
    n = int(v['n_frames'][best]); m = v['mask'][best, :n]; W, H = v['wh'][best]
    pts = v['lm'][best, :n][m][:, :, :2].reshape(-1, 2) * [W, H]
    x0, y0 = pts.min(0); x1, y1 = pts.max(0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side_w, side_h = (x1 - x0) * 1.6, (y1 - y0) * 1.6
    bw = max(side_w, side_h * 0.8); bh = bw / 0.8                     # 4:5 box like the photo cards
    if bh < side_h:
        bh = side_h; bw = bh * 0.8
    fh, fw = frames[0].shape[:2]; sx, sy = fw / W, fh / H
    ax, ay = int(max(0, (cx - bw / 2) * sx)), int(max(0, (cy - bh / 2) * sy))
    bx, by = int(min(fw, (cx + bw / 2) * sx)), int(min(fh, (cy + bh / 2) * sy))
    frames = [fit(f[ay:by, ax:bx], 400) for f in frames]
    frames = [f for f in frames if f.mean() > 15]                       # drop black fade frames
    h, w = frames[0].shape[:2]; h, w = h - h % 2, w - w % 2
    vw = cv2.VideoWriter(out_base + '.webm', cv2.VideoWriter_fourcc(*'VP80'), fps, (w, h))
    for f in frames + [frames[-1]] * int(fps * 0.6):                 # short pause at the end of each loop
        vw.write(f[:h, :w])
    vw.release()
    cv2.imwrite(out_base + '.jpg', frames[0][:h, :w], [cv2.IMWRITE_JPEG_QUALITY, 82])
    return str(v['rel_path'][best]), w, h


def main():
    root = raw_root()
    d = dict(np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True)); au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    shapes, picks = {}, {}
    gen_, pred_, rel_, lab_ = au.generated.to_numpy(bool), au.knn_pred.to_numpy(str), au.rel_path.to_numpy(str), au.label.to_numpy(str)
    for lab in L.STATIC:
        idx = np.where(d['detected'] & (lab_ == lab))[0]
        S = np.array([normalise(to_pixels(d['lm'][i], *d['wh'][i]), mirror=canonical_mirror(d['handedness'][i])) for i in idx])
        med = np.median(S, 0); shapes[lab] = np.round(med[:, :2], 3).tolist()
        good = ~gen_[idx] & (pred_[idx] == lab)
        cand = np.where(good)[0] if good.any() else np.arange(len(idx))
        dist = np.linalg.norm((S[cand] - med).reshape(len(cand), -1), axis=1)
        best = idx[cand[np.argmin(dist)]]; picks[lab] = rel_[best]
        full = fit(cv2.imdecode(np.fromfile(os.path.join(root, rel_[best]), np.uint8), cv2.IMREAD_COLOR), 480)   # whole photo
        cv2.imwrite(os.path.join(IMG, f'{L.NUM[lab]:02d}.jpg'), full, [cv2.IMWRITE_JPEG_QUALITY, 82])
    c = pd.read_csv(os.path.join(ROOT, 'data', 'control_gestures.csv'))
    for g in ('space', 'delete'):
        S = np.array([normalise(r[[f'f{k}' for k in range(63)]].values.astype(np.float32).reshape(21, 3), mirror=canonical_mirror(r.hand))
                      for _, r in c[c.label == g].iterrows()])
        shapes[g] = np.round(np.median(S, 0)[:, :2], 3).tolist()
    json.dump(shapes, open(os.path.join(WEB, 'assets', 'models', 'shapes.json'), 'w'), separators=(',', ':'))

    for lab in L.DYNAMIC:
        picks[lab], _, _ = guide_video(root, lab, os.path.join(IMG, f'{L.NUM[lab]:02d}'))
    json.dump(picks, open(os.path.join(P, 'letter_guide_sources.json'), 'w'), indent=1)

    cards = []
    for n, f, ch, dyn in L.LETTERS:
        cap = (f'<figcaption class="letter__cap"><span class="letter__nm">{n:02d} · {L.display(f)}'
               + (' <span class="tag">moving</span>' if dyn else '') + f'</span><span class="letter__ch">{ch}</span></figcaption>')
        if dyn:
            cards.append(f'<figure class="letter letter--video"><div class="letter__media">'
                         f'<video src="assets/img/letters/{n:02d}.webm" poster="assets/img/letters/{n:02d}.jpg" muted loop playsinline preload="metadata" '
                         f'aria-label="Video of the moving sign for {L.display(f)} ({ch}) in Pakistan Sign Language, from the UAlpha40 dataset"></video>'
                         f'<button class="letter__play" type="button" aria-pressed="false">Play</button></div>{cap}</figure>')
        else:
            cards.append(f'<figure class="letter"><div class="letter__media"><img src="assets/img/letters/{n:02d}.jpg" loading="lazy" '
                         f'alt="Hand sign for {L.display(f)} ({ch}) in Pakistan Sign Language, photo from the UAlpha40 dataset"></div>{cap}</figure>')
    tpl = open(os.path.join(WEB, 'letters.template.html'), encoding='utf-8').read()
    open(os.path.join(WEB, 'letters.html'), 'w', encoding='utf-8').write(tpl.replace('<!--CARDS-->', '\n'.join(cards)))
    print('wrote shapes.json, 36 letter photos, 4 letter videos and letters.html')


if __name__ == '__main__':
    main()
