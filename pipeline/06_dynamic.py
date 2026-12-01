"""Step 6: the 4 moving letters (Alifmad آ, Jeem ج, Aray ڑ, 2-Hay ہ) + a 'none' class.

Each video becomes a 16-step sequence of hand shape + hand movement (signsense.motion). A 5th class,
'none', teaches the model what is NOT a moving letter: synthetic transitions between two static letter
poses (what a hand does when moving from one letter to the next) and still holds with tracking jitter.
Compared: logistic regression, random forest, gradient boosting (on flattened sequences) and a GRU
(the proposal's sequence model). People-wise split from step 3.
Outputs: models/v2/dynamic.joblib or dynamic_gru.keras, reports/dynamic_*.json/csv, motion speed statistics
"""
import json, os, sys, time
import numpy as np, pandas as pd, joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from signsense import letters as L  # noqa: E402
from signsense.landmarks import canonical_mirror, to_pixels, normalise, palm_size  # noqa: E402
from signsense.motion import frame_arrays, sequence_features, flat_features, T  # noqa: E402
from signsense.evaluate import metrics, confusion_figure  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed'); REP = os.path.join(ROOT, 'reports'); FIG = os.path.join(REP, 'figures')
MOD = os.path.join(ROOT, 'models', 'v2'); os.makedirs(MOD, exist_ok=True)
CLASSES = L.DYNAMIC + ['none']
SEED = 0


def video_items(v):
    items = []
    for i in range(len(v['rel_path'])):
        n = int(v['n_frames'][i]); m = v['mask'][i, :n]
        if m.sum() < 8:
            continue
        hands = v['handedness'][i, :n][m]
        mirror = canonical_mirror(pd.Series(hands).mode().iloc[0])
        shp, pos, pal = frame_arrays(v['lm'][i, :n][m], v['wh'][i], mirror)
        t = np.arange(n)[m] / float(v['fps'][i] or 30)
        items.append({'rel': v['rel_path'][i], 'label': v['label'][i], 'subject': v['subject'][i], 'shp': shp, 'pos': pos, 'pal': pal, 't': t})
    return items


def augmented(it, rng, k):
    out = []
    n = len(it['shp'])
    for _ in range(k):
        a = int(rng.uniform(0, 0.15) * n); b = n - int(rng.uniform(0, 0.15) * n)
        if b - a < 6:
            a, b = 0, n
        seq = sequence_features(it['shp'][a:b], it['pos'][a:b], it['pal'][a:b])
        seq = seq + rng.normal(0, 0.015, seq.shape).astype(np.float32)
        out.append(seq)
    return out


def synthetic_none(static_lm, static_wh, static_hand, rng, n, hard_shapes=()):
    """What a hand does that is NOT a moving letter, as the live motion detector will cut it out:
    hold pose A (with tracking jitter) -> transition to pose B (shape blend + wrist shift) -> hold pose B.
    Half of the pairs use 'hard' poses: the real first/last poses of moving-letter videos, because a
    transition into e.g. the Alif pose looks a lot like Alif madd (آ) to a naive model. A third are still holds."""
    statics = []
    for i in range(len(static_lm)):
        q = normalise(to_pixels(static_lm[i], *static_wh[i]), mirror=canonical_mirror(static_hand[i]))
        if q is not None:
            statics.append(q)
    out = []
    for k in range(n):
        pick = lambda: hard_shapes[rng.integers(len(hard_shapes))] if len(hard_shapes) and rng.random() < 0.5 else statics[rng.integers(len(statics))]
        pa, pb = pick(), pick()
        still = k % 3 == 0
        if still:
            pb = pa
        h1, m, h2 = int(rng.integers(2, 9)), int(rng.integers(4, 9)), int(rng.integers(3, 8))
        w = np.concatenate([np.zeros(h1), np.linspace(0, 1, m), np.ones(h2)])[:, None, None]
        ease = 0.5 - 0.5 * np.cos(np.pi * w)
        shp = pa[None] * (1 - ease) + pb[None] * ease + rng.normal(0, 0.015, (len(w), 21, 3))
        shift = np.zeros(2) if still else rng.normal(0, 0.7, 2)
        pos = (ease * shift[None, None, :] + rng.normal(0, 0.02, (len(w), 2, 2))) * 100.0
        out.append(sequence_features(shp.astype(np.float32), pos.astype(np.float32), np.full(len(w), 100.0, np.float32)))
    return out


def gru_model(n_cls):
    import keras
    from keras import layers
    inp = keras.Input((T, 67)); x = layers.Masking()(inp)
    x = layers.GRU(48, dropout=0.2)(x); x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_cls, activation='softmax')(x)
    m = keras.Model(inp, out); m.compile('adam', 'sparse_categorical_crossentropy', metrics=['accuracy'])
    return m


def main():
    v = dict(np.load(os.path.join(P, 'video_landmarks.npz'), allow_pickle=True))
    splits = pd.read_csv(os.path.join(P, 'splits.csv')).set_index('subject').split.to_dict()
    items = video_items(v)
    for it in items:
        it['split'] = splits.get(it['subject'], 'train')
    print('videos usable:', len(items), pd.Series([it['split'] for it in items]).value_counts().to_dict())

    # motion speed statistics (palm sizes per second) for the live motion detector
    sp = []
    for it in items:
        d = np.linalg.norm(np.diff(it['pos'], axis=0), axis=2).max(1) / np.median(it['pal']) / np.maximum(np.diff(it['t']), 1e-3)
        sp.append({'label': it['label'], 'median_speed': float(np.median(d)), 'p90_speed': float(np.percentile(d, 90)),
                   'duration_s': float(it['t'][-1] - it['t'][0]), 'frames': len(it['t'])})
    sp = pd.DataFrame(sp); sp.to_csv(os.path.join(REP, 'dynamic_motion_stats.csv'), index=False)
    print('movement speed in palm sizes per second (median per video):'); print(sp.groupby('label')[['median_speed', 'p90_speed', 'duration_s']].median().round(2).to_string())

    # static poses for synthetic 'none'
    d = dict(np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True)); au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    rng = np.random.default_rng(SEED)
    def statics(s):
        m = d['detected'] & (au.split.values == s) & ~au.generated.values
        return d['lm'][m], d['wh'][m], d['handedness'][m]

    data = {}
    for s in ('train', 'val', 'test'):
        its = [it for it in items if it['split'] == s]
        X = [sequence_features(it['shp'], it['pos'], it['pal']) for it in its]; Y = [it['label'] for it in its]
        if s == 'train':
            for it in its:
                X += augmented(it, rng, 6); Y += [it['label']] * 6
        hard = [x for it in its for x in (it['shp'][0], it['shp'][-1])] if s == 'train' else                [x for it in items if it['split'] == s for x in (it['shp'][0], it['shp'][-1])]
        neg = synthetic_none(*statics(s), rng, {'train': 3000, 'val': 300, 'test': 300}[s], hard)
        X += neg; Y += ['none'] * len(neg)
        data[s] = (np.array(X, np.float32), np.array(Y))
        print(s, 'sequences', len(X), pd.Series(Y).value_counts().to_dict())

    Xtr, Ytr = data['train']; Xva, Yva = data['val']; Xte, Yte = data['test']
    flat = lambda X: np.array([flat_features(x) for x in X])
    cands = {'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=4000)),
             'RandomForest': RandomForestClassifier(500, n_jobs=-1, random_state=SEED),
             'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=300, random_state=SEED)}
    rows, fitted = [], {}
    for name, m in cands.items():
        m.fit(flat(Xtr), Ytr); pv = m.predict(flat(Xva))
        real = Yva != 'none'
        r = {'model': name, **{f'val_{k}': v for k, v in metrics(Yva, pv).items()}, 'val_real_videos_acc': float((pv == Yva)[real].mean()),
             'val_none_rejected': float((pv == 'none')[~real].mean())}
        rows.append(r); fitted[name] = m; print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
    import keras
    keras.utils.set_random_seed(SEED)
    ci = {c: i for i, c in enumerate(CLASSES)}
    g = gru_model(len(CLASSES))
    g.fit(Xtr, np.array([ci[c] for c in Ytr]), validation_data=(Xva, np.array([ci[c] for c in Yva])), epochs=60, batch_size=32, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss')])
    pv = np.array(CLASSES)[g.predict(Xva, verbose=0).argmax(1)]; real = Yva != 'none'
    r = {'model': 'GRU (48)', **{f'val_{k}': v for k, v in metrics(Yva, pv).items()}, 'val_real_videos_acc': float((pv == Yva)[real].mean()),
         'val_none_rejected': float((pv == 'none')[~real].mean())}
    rows.append(r); print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})
    res = pd.DataFrame(rows); res.to_csv(os.path.join(REP, 'dynamic_model_selection.csv'), index=False)
    best = res.sort_values(['val_macro_f1', 'model'], ascending=[False, True]).iloc[0].model
    print('chosen:', best)

    # final: train+val -> test
    Xtv = np.vstack([Xtr, Xva]); Ytv = np.concatenate([Ytr, Yva])
    if best.startswith('GRU'):
        keras.utils.set_random_seed(SEED); fm = gru_model(len(CLASSES)); n_ep = 40
        fm.fit(Xtv, np.array([ci[c] for c in Ytv]), epochs=n_ep, batch_size=32, verbose=0)
        prob = fm.predict(Xte, verbose=0); pt = np.array(CLASSES)[prob.argmax(1)]
        fm.save(os.path.join(MOD, 'dynamic_gru.keras'))
    else:
        from sklearn.base import clone
        fm = clone(fitted[best])
        fm.fit(flat(Xtv), Ytv); prob = fm.predict_proba(flat(Xte)); pt = fm.classes_[prob.argmax(1)]
        joblib.dump({'model': fm, 'name': best, 'classes': list(fm.classes_)}, os.path.join(MOD, 'dynamic.joblib'), compress=3)
    real = Yte != 'none'
    out = {'model': best, **{f'test_{k}': round(v, 4) for k, v in metrics(Yte, pt).items()},
           'test_real_videos': int(real.sum()), 'test_real_videos_acc': round(float((pt == Yte)[real].mean()), 4),
           'test_real_videos_wrongly_none': int((pt == 'none')[real].sum()),
           'test_none_rejected': round(float((pt == 'none')[~real].mean()), 4),
           'per_letter_recall': {c: round(float((pt == Yte)[Yte == c].mean()), 4) for c in CLASSES}}
    json.dump(out, open(os.path.join(REP, 'dynamic_test.json'), 'w'), indent=1); print(json.dumps(out, indent=1))
    confusion_figure(Yte, pt, CLASSES, f'Moving letters + none ({best}), test people', os.path.join(FIG, '06_dynamic_confusion.png'))


if __name__ == '__main__':
    main()
