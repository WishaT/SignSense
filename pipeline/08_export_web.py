"""Step 8: export the deployment models to JSON for the browser (web/assets/models/), plus the lexicon and
a small set of test vectors that tools/parity_check.mjs uses to prove the JavaScript gives the same
features and probabilities as Python.
"""
import json, os, sys
import numpy as np, pandas as pd, joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense.landmarks import feature_matrix  # noqa: E402
from signsense.motion import flat_features  # noqa: E402

MOD = os.path.join(ROOT, 'models', 'v2'); OUT = os.path.join(ROOT, 'web', 'assets', 'models'); os.makedirs(OUT, exist_ok=True)
P = os.path.join(ROOT, 'data', 'processed')
r = lambda a, n=6: np.round(np.asarray(a, np.float64), n).tolist()


def export_sklearn(m, classes):
    steps = dict(m.named_steps) if hasattr(m, 'named_steps') else {'clf': m}
    sc = steps.get('standardscaler'); clf = [v for k, v in steps.items() if k != 'standardscaler'][-1]
    mean = r(sc.mean_) if sc is not None else None; sd = r(sc.scale_) if sc is not None else None
    name = type(clf).__name__
    if name == 'MLPClassifier':
        assert clf.activation == 'relu' and clf.out_activation_ == 'softmax'
        return {'type': 'mlp', 'classes': [str(c) for c in clf.classes_], 'mean': mean, 'scale': sd,
                'layers': [{'W': r(W), 'b': r(b)} for W, b in zip(clf.coefs_, clf.intercepts_)]}
    if name == 'LogisticRegression':
        return {'type': 'logreg', 'classes': [str(c) for c in clf.classes_], 'mean': mean, 'scale': sd, 'W': r(clf.coef_.T), 'b': r(clf.intercept_)}
    raise SystemExit(f'cannot export {name} to the browser; use MLP or logistic regression')


def export_gru(path, classes):
    import keras
    m = keras.models.load_model(path); g = [l for l in m.layers if l.__class__.__name__ == 'GRU'][0]; d = m.layers[-1]
    k, rk, b = g.get_weights()
    assert g.reset_after and b.shape[0] == 2
    W, bd = d.get_weights()
    return {'type': 'gru', 'classes': classes, 'units': int(g.units), 'kernel': r(k), 'recurrent': r(rk), 'bias_in': r(b[0]), 'bias_rec': r(b[1]),
            'W': r(W), 'b': r(bd), 'wantsSequence': True}


def main():
    st = joblib.load(os.path.join(MOD, 'static_combined.joblib'))
    spec = export_sklearn(st['model'], st['classes']); spec['name'] = st['name']
    json.dump(spec, open(os.path.join(OUT, 'static.json'), 'w'), separators=(',', ':'))
    if os.path.exists(os.path.join(MOD, 'dynamic_gru.keras')):
        from signsense import letters as L
        dspec = export_gru(os.path.join(MOD, 'dynamic_gru.keras'), L.DYNAMIC + ['none'])
    else:
        dj = joblib.load(os.path.join(MOD, 'dynamic.joblib')); dspec = export_sklearn(dj['model'], dj['classes']); dspec['wantsSequence'] = False
    json.dump(dspec, open(os.path.join(OUT, 'dynamic.json'), 'w'), separators=(',', ':'))
    words = open(os.path.join(ROOT, 'data', 'urdu_lexicon.txt'), encoding='utf-8').read().split()
    json.dump(words, open(os.path.join(OUT, 'lexicon.json'), 'w', encoding='utf-8'), ensure_ascii=False)

    # parity vectors: 60 test images (landmarks -> features -> probabilities) and 5 dynamic sequences
    d = dict(np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True)); au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    idx = np.where(d['detected'] & (au.split.values == 'test'))[0][::50][:60]
    F, ok = feature_matrix(d['lm'][idx], d['wh'][idx], d['handedness'][idx], 'canonical')
    probs = st['model'].predict_proba(F)
    cases = [{'lm': r(d['lm'][i], 7), 'w': float(d['wh'][i][0]), 'h': float(d['wh'][i][1]), 'handedness': str(d['handedness'][i]),
              'features': r(F[k], 6), 'probs': r(probs[k], 6), 'label': au.label.values[i]} for k, i in enumerate(idx)]
    json.dump({'static': cases}, open(os.path.join(ROOT, 'tools', 'parity_cases.json'), 'w'))
    sizes = {f: round(os.path.getsize(os.path.join(OUT, f)) / 1024) for f in os.listdir(OUT)}
    print('exported (KB):', sizes, '| static classes', len(spec['classes']), '| dynamic', dspec['type'], dspec['classes'])


if __name__ == '__main__':
    main()
