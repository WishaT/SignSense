"""Step 9: data for the end-to-end back-test (tools/backtest_words.mjs). `python 09_backtest_data.py val` writes the
VALIDATION people (used to tune the typing engine), the default writes the TEST people (final numbers only).

Only TEST people (never used for training or model choice) are exported:
  static   person -> letter -> list of canonical hand shapes (21x3, palm units) from that person's photos
  dynamic  person -> letter -> list of videos, each a list of frames (21x3 pixel coords, canonical mirror) + fps
  controls space / delete hand shapes from the control recordings (only 3 recorders exist, so these are not
           unseen people; noted in the report)
Writes tools/backtest_data.json
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense.landmarks import normalise, to_pixels, canonical_mirror  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed')
r = lambda a: np.round(np.asarray(a, np.float64), 4).tolist()


def main(split='test'):
    d = dict(np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True)); au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    te = d['detected'] & (au.split.values == split)
    static = {}
    for i in np.where(te)[0]:
        p = normalise(to_pixels(d['lm'][i], *d['wh'][i]), mirror=canonical_mirror(d['handedness'][i]))
        if p is None:
            continue
        static.setdefault(au.subject.values[i], {}).setdefault(au.label.values[i], []).append(r(p))
    v = dict(np.load(os.path.join(P, 'video_landmarks.npz'), allow_pickle=True))
    splits = pd.read_csv(os.path.join(P, 'splits.csv')).set_index('subject').split.to_dict()
    dynamic = {}
    for i in range(len(v['rel_path'])):
        s = str(v['subject'][i])
        if splits.get(s) != split:
            continue
        n = int(v['n_frames'][i]); m = v['mask'][i, :n]
        if m.sum() < 8:
            continue
        hand = pd.Series(v['handedness'][i, :n][m]).mode().iloc[0]; w, h = v['wh'][i]
        frames = []
        for t in range(n):
            if not m[t]:
                frames.append(None); continue
            px = to_pixels(v['lm'][i, t], w, h)
            if canonical_mirror(hand):
                px[:, 0] = w - px[:, 0]
            frames.append(r(px))
        dynamic.setdefault(s, {}).setdefault(str(v['label'][i]), []).append({'fps': float(v['fps'][i]), 'frames': frames})
    c = pd.read_csv(os.path.join(ROOT, 'data', 'control_gestures.csv')); controls = {'space': [], 'delete': []}
    for _, row in c[c.label.isin(['space', 'delete'])].iterrows():
        p = normalise(row[[f'f{k}' for k in range(63)]].values.astype(np.float32).reshape(21, 3), mirror=canonical_mirror(row.hand))
        if p is not None:
            controls[row.label].append(r(p))
    out = {'static': static, 'dynamic': dynamic, 'controls': controls}
    json.dump(out, open(os.path.join(ROOT, 'tools', 'backtest_data.json' if split == 'test' else f'backtest_data_{split}.json'), 'w'), separators=(',', ':'))
    print(split, 'people with photos:', len(static), '| with videos:', len(dynamic),
          '| static shapes:', sum(len(x) for s in static.values() for x in s.values()),
          '| videos:', sum(len(x) for s in dynamic.values() for x in s.values()), '| controls:', {k: len(x) for k, x in controls.items()})


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'test')
