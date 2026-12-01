"""Step 11: real-pixel test videos for the browser end-to-end test (web/test/).

Each video spells one word with photos of ONE test person (people never used for training): every letter
photo is shown for 1.4 s (letterboxed into 640x480), moving letters are the person's real dataset video when
available (otherwise another test person's video), and a short blank gap separates double letters.
The browser test plays them through the real app (MediaPipe JS -> features -> models -> engine).
Space/delete have no photos (only landmark recordings), so words are checked without the final space.
Writes web/test/<n>.webm and web/test/manifest.json
"""
import json, os, sys
import numpy as np, pandas as pd, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signsense import letters as L  # noqa: E402
from pipeline_paths import raw_root  # noqa: E402

OUT = os.path.join(ROOT, 'web', 'test'); os.makedirs(OUT, exist_ok=True)
W, H, FPS = 640, 480, 20
FROM_CHAR = {c: f for _, f, c, _ in L.LETTERS}


def letterbox(img):
    h, w = img.shape[:2]; s = min(W / w, H / h)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    c = np.full((H, W, 3), 30, np.uint8); y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    c[y:y + r.shape[0], x:x + r.shape[1]] = r
    return c


def main(n_words=12, seed=3):
    rng = np.random.default_rng(seed); root = raw_root()
    meta = pd.read_csv(os.path.join(ROOT, 'data', 'interim', 'clean_metadata.csv'))
    sp = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'splits.csv')).set_index('subject').split.to_dict()
    meta['split'] = meta.subject.map(sp)
    au = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'label_audit.csv'))
    ok_photo = set(au[au.detected].rel_path)
    imgs = meta[(meta.media == 'image') & (meta.split == 'test') & ~meta.generated & meta.rel_path.isin(ok_photo)]
    vids = meta[(meta.media == 'video') & (meta.split == 'test')]
    people = [s for s, g in imgs.groupby('subject') if g.label.nunique() == 36]
    words = [w for w in open(os.path.join(ROOT, 'data', 'urdu_lexicon.txt'), encoding='utf-8').read().split() if all(c in FROM_CHAR for c in w)]
    names = ['احمد', 'فاطمہ', 'زینب', 'بلال', 'آمنہ', 'جمیل', 'وشا', 'فہد']
    chosen = list(rng.choice(words, n_words - len(names), replace=False)) + names
    manifest = []
    for k, word in enumerate(chosen):
        person = str(rng.choice(people)); frames = []
        blank = np.full((H, W, 3), 30, np.uint8)
        frames += [blank] * int(0.5 * FPS)
        prev = None
        for ch in word:
            lab = FROM_CHAR[ch]
            if lab == prev:
                frames += [blank] * int(0.6 * FPS)
            if lab in L.DYNAMIC:
                own = vids[(vids.label == lab) & (vids.subject == person)]
                row = own.iloc[0] if len(own) else vids[vids.label == lab].sample(1, random_state=int(rng.integers(1e9))).iloc[0]
                cap = cv2.VideoCapture(os.path.join(root, row.rel_path)); src_fps = cap.get(cv2.CAP_PROP_FPS) or 30; vf = []
                while True:
                    ok, f = cap.read()
                    if not ok:
                        break
                    vf.append(letterbox(f))
                cap.release()
                idx = np.round(np.arange(0, len(vf) / src_fps, 1 / FPS) * src_fps).astype(int); idx = idx[idx < len(vf)]
                frames += [vf[i] for i in idx] + [vf[-1]] * int(0.6 * FPS)
            else:
                r = imgs[(imgs.subject == person) & (imgs.label == lab)].iloc[0]
                im = cv2.imdecode(np.fromfile(os.path.join(root, r.rel_path), np.uint8), cv2.IMREAD_COLOR)
                frames += [letterbox(im)] * int(1.4 * FPS)
            prev = lab
        frames += [blank] * int(0.8 * FPS)
        path = os.path.join(OUT, f'{k:02d}.webm')                  # VP8 WebM: plays in every modern browser
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'VP80'), FPS, (W, H))
        assert vw.isOpened(), 'VP8 video writer not available'
        for f in frames:
            vw.write(f)
        vw.release()
        manifest.append({'file': f'test/{k:02d}.webm', 'word': word, 'person': person, 'in_lexicon': word in words,
                         'moving_letters': [FROM_CHAR[c] for c in word if FROM_CHAR[c] in L.DYNAMIC]})
    json.dump(manifest, open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(len(manifest), 'test videos in web/test')


if __name__ == '__main__':
    main()
