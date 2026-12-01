"""Step 4: static letters from hand landmarks (36 classes).

Compares classifiers and mirror strategies with people-wise validation, then tests once on the held-out
test people AND on the live webcam recordings (live_tests/). Saves the chosen model for the web app.
Outputs: models/v2/static_landmarks.joblib, reports/static_landmarks_*.csv, reports/figures/04_*.png
"""
import json, os, sys, time
import numpy as np, pandas as pd, joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense import letters as L  # noqa: E402
from signsense.landmarks import feature_matrix, features, normalise, rotate2d, to_pixels, canonical_mirror  # noqa: E402
from signsense.evaluate import metrics, person_bootstrap, per_class, confusion_figure, load_live_tests  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed'); REP = os.path.join(ROOT, 'reports'); FIG = os.path.join(REP, 'figures')
MOD = os.path.join(ROOT, 'models', 'v2'); os.makedirs(MOD, exist_ok=True)
SEED = 0


def augment(lm, wh, hand, y, subj, rng, n_rot=2, max_deg=12, noise=0.01):
    """Rotated (+-max_deg in the image plane) and slightly noisy copies, built on normalised landmarks."""
    F, Y, S = [], [], []
    for i in range(len(lm)):
        p = normalise(to_pixels(lm[i], *wh[i]), mirror=canonical_mirror(hand[i]))
        if p is None:
            continue
        for _ in range(n_rot):
            q = rotate2d(p, rng.uniform(-max_deg, max_deg)) + rng.normal(0, noise, p.shape).astype(np.float32)
            F.append(features(q)); Y.append(y[i]); S.append(subj[i])
    return np.array(F, np.float32), np.array(Y), np.array(S)


def candidates():
    return {
        'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
        'kNN (k=7)': make_pipeline(StandardScaler(), KNeighborsClassifier(7, weights='distance')),
        'RandomForest': RandomForestClassifier(400, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED),
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(C=10, gamma='scale', probability=True, random_state=SEED)),
        # early_stopping is off: scikit-learn 1.6.1 + numpy 2.5 crash in its internal check with text labels
        'MLP (256-128)': make_pipeline(StandardScaler(), MLPClassifier((256, 128), alpha=1e-3, max_iter=300, n_iter_no_change=15,
                                                                         random_state=SEED)),
    }


def live_features(live):
    """Webcam test frames; the tester's declared hand decides the mirror (left hands are mirrored, like canonical_mirror)."""
    return np.array([features(normalise(p, mirror=(h == 'left'))) for p, h in zip(live.p, live.hand)], np.float32)


def main():
    d = np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True)
    au = pd.read_csv(os.path.join(P, 'label_audit.csv'))
    assert (au.rel_path.values == d['rel_path']).all()
    F, ok = feature_matrix(d['lm'], d['wh'], d['handedness'], 'canonical')
    use = au.detected.values & ok
    y, subj, split, gen = au.label.values, au.subject.values, au.split.values, au.generated.values
    tr, va, te = use & (split == 'train'), use & (split == 'val'), use & (split == 'test')
    print('rows with a hand: train', tr.sum(), 'val', va.sum(), 'test', te.sum())
    live = load_live_tests(ROOT)
    Xl = live_features(live) if len(live) else None
    if len(live):
        print('live webcam frames:', len(live), 'from', live.person.nunique(), 'person(s),', live.letter.nunique(), 'letters')

    # the dataset's "generated" photos are colour/noise/zoom copies of the same photo (same hand shape), and only
    # 19 of 84 people have them; so we compare training on originals only vs all photos, and we SCORE on original
    # photos only (one photo per person and letter, every person counts equally)
    def build(mask, setting, aug, seed=SEED):
        rows_ = mask & (~gen if setting == 'originals' else np.ones_like(gen, bool))
        X_, Y_ = F[rows_], y[rows_]
        if aug:
            Fa_, Ya_, _ = augment(d['lm'][rows_], d['wh'][rows_], d['handedness'][rows_], y[rows_], subj[rows_], np.random.default_rng(seed),
                                  n_rot=6 if setting == 'originals' else 2)
            X_, Y_ = np.vstack([X_, Fa_]), np.concatenate([Y_, Ya_])
        return X_, Y_

    vo = va & ~gen
    rows, fitted = [], {}
    for setting in ('originals', 'all'):
        for aug in (False, True):
            Xtr, Ytr = build(tr, setting, aug)
            for name, m in candidates().items():
                if (aug or setting == 'all') and name not in ('MLP (256-128)', 'SVM (RBF)', 'LogisticRegression'):
                    continue
                t0 = time.time(); m.fit(Xtr, Ytr); fit_s = time.time() - t0
                pv = m.predict(F[vo]); pva = m.predict(F[va])
                r = {'model': name, 'train_photos': setting, 'augmented': aug, 'train_rows': len(Ytr), 'fit_s': round(fit_s, 1),
                     **{f'val_{k}': v for k, v in metrics(y[vo], pv).items()}, 'val_all_photos_acc': float((pva == y[va]).mean())}
                if Xl is not None:
                    pl = m.predict(Xl); r['live_acc'] = float((pl == live.letter.values).mean())
                    r['live_letters_majority'] = int(pd.Series(pl == live.letter.values).groupby(live.rec.values).mean().gt(0.5).sum())
                t0 = time.time(); m.predict_proba(F[va][:200]); r['ms_per_frame'] = round((time.time() - t0) / 200 * 1000, 3)
                rows.append(r); fitted[(name, setting, aug)] = m
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    res = pd.DataFrame(rows); res.to_csv(os.path.join(REP, 'static_landmarks_model_selection.csv'), index=False)

    # choose by validation macro-F1 on original photos (live data is NOT used for selection: it stays an independent check)
    best = res.sort_values(['val_macro_f1', 'val_all_photos_acc'], ascending=False).iloc[0]
    key = (best.model, best.train_photos, bool(best.augmented)); m = fitted[key]
    print('\nchosen by validation macro-F1:', key)
    np.savez_compressed(os.path.join(P, 'static_landmarks_val_probs.npz'), prob=m.predict_proba(F[va]), classes=np.array(m.classes_),
                        rel_path=au.rel_path.values[va])

    # ---- final: retrain on train+val, test once (scored on original photos; all photos reported too) ----
    trv = tr | va
    Xf, Yf = build(trv, key[1], key[2])
    final = candidates()[key[0]].fit(Xf, Yf)
    to = te & ~gen
    prob_all = final.predict_proba(F[te]); classes = list(final.classes_); pt_all = np.array(classes)[prob_all.argmax(1)]
    acc_all_photos = float((pt_all == y[te]).mean())
    prob = final.predict_proba(F[to]); pt = np.array(classes)[prob.argmax(1)]
    te_full = te
    te = to
    mt = metrics(y[te], pt, prob, classes); lo, hi = person_bootstrap(y[te], pt, subj[te])
    per_person = pd.Series(pt == y[te]).groupby(subj[te]).mean()
    summary = {'model': key[0], 'train_photos': key[1], 'augmented': key[2], 'scored_on': 'original photos of test people',
               'test_photos': int(te.sum()), 'test_people': int(len(np.unique(subj[te]))),
               **{f'test_{k}': round(v, 4) for k, v in mt.items()}, 'test_acc_95ci_people_bootstrap': [round(lo, 4), round(hi, 4)],
               'test_acc_all_photos_incl_augmented': round(acc_all_photos, 4), 'test_per_person_min': round(float(per_person.min()), 4),
               'test_per_person_median': round(float(per_person.median()), 4)}
    # original test photos where MediaPipe found no hand count as wrong in this end-to-end figure
    all_to = (split == 'test') & ~gen
    summary['test_acc_counting_no_hand_as_wrong'] = round(float((pt == y[te]).sum() / all_to.sum()), 4)
    conf = prob.max(1)
    summary['coverage_table'] = [{'threshold': t, 'kept': round(float((conf >= t).mean()), 3), 'acc_kept': round(float((pt == y[te])[conf >= t].mean()), 4)}
                                 for t in (0.5, 0.7, 0.8, 0.9, 0.95)]
    if Xl is not None:
        pl_prob = final.predict_proba(Xl); pl = np.array(classes)[pl_prob.argmax(1)]; okl = pl == live.letter.values
        summary['live_frame_acc'] = round(float(okl.mean()), 4)
        maj = pd.Series(okl).groupby(live.rec.values).mean()
        summary['live_recordings_majority_correct'] = f'{int((maj > 0.5).sum())}/{len(maj)}'
        lc = pd.DataFrame({'letter': live.letter, 'pred': pl, 'ok': okl, 'conf': pl_prob.max(1)})
        lc.groupby('letter').agg(correct=('ok', 'sum'), frames=('ok', 'size'), mean_conf=('conf', 'mean'),
                                 top_pred=('pred', lambda s: s.value_counts().index[0])).to_csv(os.path.join(REP, 'static_landmarks_live_per_letter.csv'))
        summary['live_coverage_table'] = [{'threshold': t, 'kept': round(float((pl_prob.max(1) >= t).mean()), 3),
                                           'acc_kept': round(float(okl[pl_prob.max(1) >= t].mean()) if (pl_prob.max(1) >= t).any() else float('nan'), 4)}
                                          for t in (0.5, 0.7, 0.8, 0.9)]
    json.dump(summary, open(os.path.join(REP, 'static_landmarks_test.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    pc = per_class(y[te], pt, L.STATIC); pc.to_csv(os.path.join(REP, 'static_landmarks_per_class_test.csv'), index=False)
    print('weakest letters (test):'); print(pc.sort_values('f1').head(8).round(3).to_string(index=False))
    confusion_figure(y[te], pt, L.STATIC, f'Static letters from landmarks ({key[0]}), test people', os.path.join(FIG, '04_static_landmarks_confusion.png'))
    np.savez_compressed(os.path.join(P, 'static_landmarks_test_probs.npz'), prob=prob, classes=np.array(classes), rel_path=au.rel_path.values[te])

    # deployment model: retrain on ALL people (train+val+test) with the chosen setting
    Xd, Yd = build(use, key[1], key[2])
    dep = candidates()[key[0]].fit(Xd, Yd)
    joblib.dump({'model': dep, 'name': key[0], 'train_photos': key[1], 'augmented': key[2], 'features': 'signsense.landmarks.features v1 (98)',
                 'mirror': 'canonical (mirror MediaPipe "Right")'}, os.path.join(MOD, 'static_landmarks.joblib'), compress=3)
    joblib.dump({'model': final, 'name': key[0]}, os.path.join(MOD, 'static_landmarks_eval.joblib'), compress=3)
    print('saved models/v2/static_landmarks.joblib (all people) and static_landmarks_eval.joblib (train+val)')


if __name__ == '__main__':
    main()
