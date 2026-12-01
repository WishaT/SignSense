"""Step 7: space and delete gestures, and the final combined static model (36 letters + space + delete).

Design question: which hand shapes can safely mean SPACE and DELETE without ever being confused with
one of the 40 letters? Candidates recorded by the team (data/control_gestures.csv, 3 people):
  space  = open palm, fingers spread
  delete = thumbs down
This step measures, with real data:
  1. separation: distance from every control sample to the nearest letter sample (in the model's feature space)
  2. leave-one-person-out: train on 2 recorders, test recall on the 3rd
  3. false alarms: how often letters (test people + live webcam frames) are taken for space/delete
Letters and controls go into ONE classifier (38 classes), so a frame is either a letter or a control,
never both, instead of a separate control model that overrides the letter model.
Outputs: models/v2/static_combined.joblib, reports/space_delete.json
"""
import json, os, sys
import numpy as np, pandas as pd, joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense import letters as L  # noqa: E402
from signsense.landmarks import feature_matrix, features, normalise, rotate2d, canonical_mirror  # noqa: E402
from signsense.evaluate import load_live_tests  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed'); REP = os.path.join(ROOT, 'reports'); MOD = os.path.join(ROOT, 'models', 'v2')
CTRL = ['space', 'delete']
THRESH = 0.8


def control_features(rng=None, n_aug=0):
    c = pd.read_csv(os.path.join(ROOT, 'data', 'control_gestures.csv'))
    rows = []
    for _, r in c.iterrows():
        p = r[[f'f{i}' for i in range(63)]].values.astype(np.float32).reshape(21, 3)
        q = normalise(p, mirror=canonical_mirror(r.hand))
        if q is None:
            continue
        rows.append((features(q), r.label, r.person))
        for _ in range(n_aug):
            rows.append((features(rotate2d(q, rng.uniform(-12, 12)) + rng.normal(0, 0.01, q.shape).astype(np.float32)), r.label, r.person))
    F = np.array([x[0] for x in rows]); y = np.array([x[1] for x in rows]); who = np.array([x[2] for x in rows])
    return F, y, who


def main():
    d = np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True); au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    F, ok = feature_matrix(d['lm'], d['wh'], d['handedness'], 'canonical'); use = au.detected.values & ok
    y, split = au.label.values, au.split.values
    base = joblib.load(os.path.join(MOD, 'static_landmarks.joblib'))
    proto = base['model']; print('letter model type:', base['name'])
    rng = np.random.default_rng(0)
    Fc, yc, who = control_features(rng, n_aug=0)
    Fca, yca, whoa = control_features(np.random.default_rng(1), n_aug=2)
    yc_is_ctrl = np.isin(yc, CTRL)
    print('control samples:', pd.crosstab(who, yc).to_dict())
    live = load_live_tests(ROOT)
    Fl = np.array([features(normalise(p, mirror=(h == 'left'))) for p, h in zip(live.p, live.hand)]) if len(live) else None

    # 1) separation in standardised feature space
    sc = StandardScaler().fit(F[use]); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(F[use]))
    dist_c, idx_c = nn.kneighbors(sc.transform(Fc[yc_is_ctrl]))
    within = NearestNeighbors(n_neighbors=2).fit(sc.transform(F[use & (split == 'test')]))
    dl, _ = within.kneighbors(sc.transform(F[use & (split == 'test')]))
    sep = {}
    for g in CTRL:
        m = yc[yc_is_ctrl] == g
        near = pd.Series(y[use][idx_c[m, 0]]).value_counts().head(3).to_dict()
        sep[g] = {'median_distance_to_nearest_letter': round(float(np.median(dist_c[m])), 2), 'closest_letters': near}
    sep['typical_letter_to_letter_nearest_distance'] = round(float(np.median(dl[:, 1])), 2)
    print('separation:', json.dumps(sep))

    # 2) + 3) leave-one-recorder-out with the combined 38-class model
    gen = au.generated.values
    lt = use & (split == 'train') & (~gen if base.get('train_photos') == 'originals' else True)
    lte = use & (split == 'test') & ~gen            # scored on original test photos, like step 4
    rows = []
    for person in np.unique(who):
        trm = (whoa != person) & np.isin(yca, CTRL); tem = (who == person) & yc_is_ctrl
        m = clone(proto).fit(np.vstack([F[lt], Fca[trm]]), np.concatenate([y[lt], yca[trm]]))
        cls = list(m.classes_)
        pc = m.predict_proba(Fc[tem]); pred = np.array(cls)[pc.argmax(1)]; conf = pc.max(1)
        r = {'held_out_recorder': person}
        for g in CTRL:
            gm = yc[tem] == g
            r[f'{g}_recall'] = round(float(((pred == g) & (conf >= THRESH))[gm].mean()), 4)
        pl = m.predict_proba(F[lte]); pp = np.array(cls)[pl.argmax(1)]; fa = np.isin(pp, CTRL) & (pl.max(1) >= THRESH)
        r['false_alarms_on_test_letters'] = f'{int(fa.sum())}/{int(lte.sum())}'
        r['letters_taken_for_control'] = pd.Series(y[lte][fa]).value_counts().head(4).to_dict()
        r['letter_accuracy'] = round(float((pp == y[lte]).mean()), 4)
        if Fl is not None:
            pq = m.predict_proba(Fl); pr = np.array(cls)[pq.argmax(1)]; fl = np.isin(pr, CTRL) & (pq.max(1) >= THRESH)
            r['false_alarms_on_live_webcam_letters'] = f'{int(fl.sum())}/{len(Fl)}'
        rows.append(r); print(r, flush=True)

    # letter accuracy without controls (same training rows) for comparison
    m0 = clone(proto).fit(F[lt], y[lt]); acc0 = float((m0.predict(F[lte]) == y[lte]).mean())
    out = {'threshold': THRESH, 'separation': sep, 'leave_one_recorder_out': rows,
           'letter_accuracy_without_controls': round(acc0, 4)}
    # final deployment model: all letter images + all control recordings (+ augmentation if the letter model used it)
    allc = np.isin(yca, CTRL)
    rows_ = use & (~au.generated.values if base.get('train_photos') == 'originals' else True)
    Xd = np.vstack([F[rows_], Fca[allc]]); Yd = np.concatenate([y[rows_], yca[allc]])
    if base.get('augmented'):
        from importlib import import_module
        s4 = import_module('04_static_landmarks')
        Fa, Ya, _ = s4.augment(d['lm'][rows_], d['wh'][rows_], d['handedness'][rows_], y[rows_], au.subject.values[rows_], np.random.default_rng(0),
                               n_rot=6 if base.get('train_photos') == 'originals' else 2)
        Xd = np.vstack([Xd, Fa]); Yd = np.concatenate([Yd, Ya])
    final = clone(proto).fit(Xd, Yd)
    joblib.dump({'model': final, 'name': base['name'] + ' + space/delete', 'classes': list(final.classes_)}, os.path.join(MOD, 'static_combined.joblib'), compress=3)
    json.dump(out, open(os.path.join(REP, 'space_delete.json'), 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); print('saved models/v2/static_combined.joblib with classes', len(final.classes_))


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
