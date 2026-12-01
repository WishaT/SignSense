"""Step 5: static letters from hand-crop IMAGES with transfer learning (as in the proposal), on CPU.

The 224x224 hand crops from step 2 are passed once through ImageNet MobileNetV2 and EfficientNet-B0
(frozen) to get feature vectors; a small classifier head is trained on them. Training-time image
augmentation is replaced by feature extraction of flipped/brightness-jittered copies for the training people.
Then the image model is compared with, and fused with, the landmark model on the same test people.
Outputs: reports/static_images_*.csv/json, data/processed/cnn_features_*.npz
"""
import json, os, sys, time
import numpy as np, pandas as pd, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from signsense import letters as L  # noqa: E402
from signsense.evaluate import metrics, person_bootstrap  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed'); REP = os.path.join(ROOT, 'reports')


def backbone(name):
    import keras
    if name == 'mobilenetv2':
        base = keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
        pre = keras.applications.mobilenet_v2.preprocess_input
    else:
        base = keras.applications.EfficientNetB0(include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
        pre = keras.applications.efficientnet.preprocess_input
    return base, pre


def load_crops(paths, jitter=None, rng=None):
    X = np.zeros((len(paths), 224, 224, 3), np.float32)
    for i, p in enumerate(paths):
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32)
        if jitter == 'flip':
            im = im[:, ::-1]
        elif jitter == 'color':
            im = np.clip(im * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25), 0, 255)
        X[i] = im
    return X


def extract(name, paths, jitter=None, batch=64):
    cache = os.path.join(P, f'cnn_features_{name}_{jitter or "plain"}.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if len(z['paths']) == len(paths) and (z['paths'] == np.array(paths)).all():
            return z['F']
    base, pre = backbone(name); rng = np.random.default_rng(1); out = []; t0 = time.time()
    for i in range(0, len(paths), batch):
        out.append(base.predict_on_batch(pre(load_crops(paths[i:i + batch], jitter, rng))))
        if i % (batch * 40) == 0:
            print(f'  {name} {jitter or "plain"} {i}/{len(paths)} {time.time() - t0:.0f}s', flush=True)
    F = np.concatenate(out).astype(np.float32)
    np.savez_compressed(cache, F=F, paths=np.array(paths))
    return F


def main():
    au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    au['crop'] = [os.path.join(P, 'crops', l, os.path.splitext(os.path.basename(r))[0] + '.jpg') for l, r in zip(au.label, au.rel_path)]
    # original photos only (the 'generated' copies are colour/noise variants of the same photo), as in step 4
    use = au.detected.values & ~au.generated.values & np.array([os.path.exists(c) for c in au.crop])
    a = au[use].reset_index(drop=True); paths = list(a.crop)
    y, split, subj, gen = a.label.values, a.split.values, a.subject.values, a.generated.values
    tr, va, te = split == 'train', split == 'val', split == 'test'
    rows, probs = [], {}
    for name in ('mobilenetv2', 'efficientnetb0'):
        F = extract(name, paths)
        Ftr_aug = extract(name, [p for p, t in zip(paths, tr) if t], 'color')
        Xtr = np.vstack([F[tr], Ftr_aug]); Ytr = np.concatenate([y[tr], y[tr]])
        for C in (0.1, 0.5):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            clf.fit(Xtr, Ytr); pv = clf.predict(F[va])
            r = {'backbone': name, 'C': C, **{f'val_{k}': v for k, v in metrics(y[va], pv).items()}}
            rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            probs[(name, C)] = clf
    res = pd.DataFrame(rows); res.to_csv(os.path.join(REP, 'static_images_model_selection.csv'), index=False)
    b = res.sort_values('val_macro_f1', ascending=False).iloc[0]; name, C = b.backbone, b.C
    print('chosen image model:', name, C)
    F = extract(name, paths)
    # fusion weight chosen on VALIDATION people (image head trained on train people only)
    lv = np.load(os.path.join(P, 'static_landmarks_val_probs.npz'), allow_pickle=True)
    clf_tr = probs[(name, C)]; cls_tr = list(clf_tr.classes_)
    vmap = dict(zip(lv['rel_path'], range(len(lv['rel_path']))))
    vidx = np.array([vmap.get(r, -1) for r in a.rel_path.values[va]]); vh = vidx >= 0
    PLv = lv['prob'][vidx[vh]][:, [list(lv['classes']).index(c) for c in cls_tr]]; PIv = clf_tr.predict_proba(F[va][vh]); yv = y[va][vh]
    wacc = {w: float((np.array(cls_tr)[(w * PLv + (1 - w) * PIv).argmax(1)] == yv).mean()) for w in np.linspace(0, 1, 11)}
    W = max(wacc, key=wacc.get)
    print('validation accuracy by landmark weight:', {round(k, 1): round(v, 4) for k, v in wacc.items()}, '-> chosen', round(W, 1))
    trv = tr | va
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(F[trv], y[trv])
    pi = clf.predict_proba(F[te]); classes = list(clf.classes_); pt = np.array(classes)[pi.argmax(1)]
    mt = metrics(y[te], pt, pi, classes); lo, hi = person_bootstrap(y[te], pt, subj[te])
    out = {'image_model': f'{name} frozen + logistic regression (C={C})', **{f'test_{k}': round(v, 4) for k, v in mt.items()},
           'test_acc_95ci': [round(lo, 4), round(hi, 4)], 'scored_on': 'original photos of test people'}

    # ---- fusion with the landmark model on the same test images ----
    lp = np.load(os.path.join(P, 'static_landmarks_test_probs.npz'), allow_pickle=True)
    lmap = dict(zip(lp['rel_path'], range(len(lp['rel_path']))))
    idx = [lmap.get(r, -1) for r in a.rel_path.values[te]]; has = np.array(idx) >= 0
    order = [list(lp['classes']).index(c) for c in classes]
    PL = lp['prob'][np.array(idx)[has]][:, order]; PI = pi[has]; yt = y[te][has]
    out['fusion_weight_landmarks_chosen_on_val'] = round(float(W), 2)
    out['val_acc_by_weight'] = {str(round(k, 1)): round(v, 4) for k, v in wacc.items()}
    for w, tag in ((1.0, 'landmarks_only'), (0.0, 'images_only'), (W, 'fusion_chosen')):
        pf = np.array(classes)[(w * PL + (1 - w) * PI).argmax(1)]
        out[f'test_acc_{tag}_same_images'] = round(float((pf == yt).mean()), 4)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(REP, 'static_images_test.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
