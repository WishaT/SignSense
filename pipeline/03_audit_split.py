"""Step 3: EDA, label audit and person-wise split.

- detection rate, handedness and image statistics per class and person (figures in reports/figures)
- label audit: every ORIGINAL photo is classified by a k-nearest-neighbour model trained only on OTHER people;
  photos that confidently look like another letter are listed as suspects, and every class gets a
  "consistency" score (how well other people's signs predict it)
- sign sheets: one image per letter with that sign from many different people (reports/figures/signs/),
  suspects outlined in red, so a human can check what each sign really looks like
- split: people (subjects) -> train / val / test (70/15/15), balanced per class, shared by images and videos
Outputs: data/processed/splits.csv, data/processed/label_audit.csv, reports/figures/*.png
"""
import os, sys
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense import letters as L  # noqa: E402
from signsense.landmarks import feature_matrix  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

P = os.path.join(ROOT, 'data', 'processed'); FIG = os.path.join(ROOT, 'reports', 'figures'); SIGNS = os.path.join(FIG, 'signs')
os.makedirs(SIGNS, exist_ok=True)
SEED = 42


def load():
    meta = pd.read_csv(os.path.join(ROOT, 'data', 'interim', 'clean_metadata.csv'))
    d = np.load(os.path.join(P, 'image_landmarks.npz'), allow_pickle=True)
    im = pd.read_csv(os.path.join(P, 'image_landmarks.csv'))
    assert (im.rel_path.values == d['rel_path']).all()
    im = im.merge(meta[['rel_path', 'brightness', 'contrast', 'sharpness', 'width', 'height']], on='rel_path', how='left')
    return meta, d, im


def split_subjects(img_df, vid_df, ratios=(0.70, 0.15, 0.15), tries=2000):
    """Assign people to splits so every class is close to 70/15/15 for all images AND for original photos."""
    subs = sorted(set(img_df.subject) | set(vid_df.subject))
    A = img_df.groupby(['subject', 'label']).size().unstack(fill_value=0).reindex(subs, fill_value=0)
    O = img_df[~img_df.generated].groupby(['subject', 'label']).size().unstack(fill_value=0).reindex(index=subs, columns=A.columns, fill_value=0)
    V = vid_df.groupby(['subject', 'label']).size().unstack(fill_value=0).reindex(subs, fill_value=0)
    mats = [m.values.astype(float) for m in (A, O, V)]; tots = [np.maximum(m.sum(0), 1) for m in mats]
    best = (9e9, None); S = len(subs)
    for s in range(tries):
        perm = np.random.RandomState(s).permutation(S); a = np.zeros(S, int)
        n0, n1 = int(round(ratios[0] * S)), int(round(ratios[1] * S)); a[perm[n0:n0 + n1]] = 1; a[perm[n0 + n1:]] = 2
        dev = max(np.abs(m[a == k].sum(0) / t - ratios[k]).max() for m, t in zip(mats, tots) for k in range(3))
        if dev < best[0]:
            best = (dev, a)
    return dict(zip(subs, np.array(['train', 'val', 'test'])[best[1]])), best[0]


def sign_sheet(label, rows, path, ncol=10, cell=150):
    rows = rows.head(60)
    nrow = int(np.ceil(len(rows) / ncol)); sheet = np.full((nrow * (cell + 22) + 40, ncol * cell, 3), 255, np.uint8)
    cv2.putText(sheet, f'{L.NUM[label]:02d} {label}  ({L.display(label)}): {len(rows)} people', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    for k, (_, r) in enumerate(rows.iterrows()):
        cp = os.path.join(P, 'crops', label, os.path.splitext(os.path.basename(r.rel_path))[0] + '.jpg')
        im = cv2.imread(cp)
        if im is None:
            continue
        im = cv2.resize(im, (cell - 6, cell - 6)); y, x = 40 + (k // ncol) * (cell + 22), (k % ncol) * cell
        col = (0, 0, 230) if r.suspect else (200, 200, 200)
        cv2.rectangle(sheet, (x + 1, y + 1), (x + cell - 2, y + cell - 2), col, 3); sheet[y + 3:y + cell - 3, x + 3:x + cell - 3] = im
        txt = r.subject + ('' if not r.suspect else f' ~{r.knn_pred}')
        cv2.putText(sheet, txt, (x + 3, y + cell + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col if r.suspect else (60, 60, 60), 1)
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    meta, d, im = load()
    vids = meta[meta.media == 'video'].copy()
    det = d['detected']
    print('hand found per class (lowest 8):'); print(im.groupby('label').detected.mean().sort_values().head(8).round(3).to_string())
    print('overall hand found:', f'{det.mean():.1%}', '| originals:', f'{im[~im.generated].detected.mean():.1%}')

    # ---- handedness ----
    hd = im[im.detected]
    per_sub = hd.groupby('subject').handedness.agg(lambda s: (s == 'Left').mean())
    print('share of photos where MediaPipe sees a LEFT hand, per person: median', round(per_sub.median(), 2),
          '| people signing mostly with the RIGHT hand:', int((per_sub < 0.5).sum()), 'of', len(per_sub))
    im['subj_left_share'] = im.subject.map(per_sub)

    # ---- split ----
    s2s, dev = split_subjects(im, vids)
    im['split'] = im.subject.map(s2s); vids['split'] = vids.subject.map(s2s)
    pd.DataFrame({'subject': list(s2s), 'split': list(s2s.values())}).to_csv(os.path.join(P, 'splits.csv'), index=False)
    print('split worst per-class deviation', round(dev, 3), '| people:', pd.Series(s2s).value_counts().to_dict())
    print('images per split', im.split.value_counts().to_dict(), '| originals', im[~im.generated].split.value_counts().to_dict(),
          '| videos', vids.split.value_counts().to_dict())

    # ---- label audit (leave-one-person-out kNN on landmark features) ----
    F, ok = feature_matrix(d['lm'], d['wh'], d['handedness'], 'canonical')
    use = det & ok
    X = StandardScaler().fit(F[use]).transform(F); y = im.label.values; subj = im.subject.values
    orig = use & ~im.generated.values
    pred = np.array([''] * len(im), dtype=object); share = np.zeros(len(im))
    for s in np.unique(subj[orig]):
        te = orig & (subj == s); tr = use & (subj != s)
        knn = KNeighborsClassifier(n_neighbors=15).fit(X[tr], y[tr]); pr = knn.predict_proba(X[te])
        pred[te] = knn.classes_[pr.argmax(1)]; share[te] = pr.max(1)
    im['knn_pred'] = pred; im['knn_share'] = share
    im['suspect'] = orig & (im.knn_pred != im.label) & (im.knn_share >= 0.6)
    au = im[orig].copy()
    cons = (au.knn_pred == au.label).groupby(au.label).mean().sort_values()
    print('\nlabel audit: leave-one-person-out kNN accuracy on original photos:', f'{(au.knn_pred == au.label).mean():.1%}')
    print('least consistent classes:'); print(cons.head(10).round(3).to_string())
    print('suspect photos (confidently look like another letter):', int(im.suspect.sum()))
    top = au[au.knn_pred != au.label].groupby(['label', 'knn_pred']).size().sort_values(ascending=False).head(15)
    print('most common "looks like" pairs:'); print(top.to_string())
    im[['rel_path', 'label', 'subject', 'generated', 'split', 'detected', 'handedness', 'knn_pred', 'knn_share', 'suspect']].to_csv(
        os.path.join(P, 'label_audit.csv'), index=False)
    cons.rename('consistency').to_csv(os.path.join(P, 'class_consistency.csv'))

    # ---- sign sheets ----
    for lab in L.STATIC:
        rows = au[au.label == lab].sort_values(['suspect', 'subject'], ascending=[False, True])
        sign_sheet(lab, rows, os.path.join(SIGNS, f'{L.NUM[lab]:02d}_{lab}.jpg'))

    # ---- figures ----
    cls = L.STATIC
    fig, ax = plt.subplots(2, 2, figsize=(18, 9))
    c = im.groupby(['label', 'generated']).size().unstack(fill_value=0).reindex(cls)
    c.columns = ['original', 'generated'] if list(c.columns) == [False, True] else c.columns
    c.plot(kind='bar', stacked=True, ax=ax[0, 0], color=['#1f6f8b', '#9fc5d6']); ax[0, 0].set_title('Images per letter'); ax[0, 0].set_xlabel('')
    im.groupby('label').detected.mean().reindex(cls).plot(kind='bar', ax=ax[0, 1], color='#2a9d8f'); ax[0, 1].set_ylim(0.8, 1.0)
    ax[0, 1].set_title('Hand found by MediaPipe'); ax[0, 1].set_xlabel('')
    cons.reindex(cls).plot(kind='bar', ax=ax[1, 0], color='#e76f51'); ax[1, 0].set_ylim(0, 1); ax[1, 0].set_xlabel('')
    ax[1, 0].set_title('Label audit: how often other people\'s signs predict this letter (kNN on landmarks)')
    im.groupby('subject').size().sort_values(ascending=False).plot(kind='bar', ax=ax[1, 1], color='#6c757d'); ax[1, 1].set_xticks([])
    ax[1, 1].set_title('Images per person (84 people)'); ax[1, 1].set_xlabel('person')
    plt.tight_layout(); plt.savefig(os.path.join(FIG, '01_data_overview.png'), dpi=110); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(18, 4))
    for a_, col in zip(ax, ['brightness', 'contrast', 'sharpness']):
        a_.hist(im[col].dropna(), bins=50, color='#1f6f8b'); a_.set_title(col)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, '02_image_properties.png'), dpi=110); plt.close()
    print('\nsaved figures and', len(cls), 'sign sheets')


if __name__ == '__main__':
    main()
