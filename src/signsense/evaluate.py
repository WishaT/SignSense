"""Shared evaluation helpers: metrics, person-level bootstrap, confusion figures, live test loading."""
import os
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support


def metrics(y, p, prob=None, classes=None):
    out = {'accuracy': accuracy_score(y, p), 'macro_f1': f1_score(y, p, average='macro')}
    if prob is not None and classes is not None:
        idx = {c: i for i, c in enumerate(classes)}; t = np.array([idx[v] for v in y])
        out['top3'] = float((np.argsort(-prob, 1)[:, :3] == t[:, None]).any(1).mean())
    return out


def person_bootstrap(y, p, subj, B=2000, seed=0):
    """95% interval of accuracy when PEOPLE (not images) are resampled."""
    s, inv = np.unique(subj, return_inverse=True); n = np.bincount(inv).astype(float); c = np.bincount(inv, weights=(y == p).astype(float))
    idx = np.random.default_rng(seed).integers(0, len(s), (B, len(s)))
    acc = c[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def per_class(y, p, classes):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=classes, zero_division=0)
    return pd.DataFrame({'class': classes, 'precision': pr, 'recall': rc, 'f1': f1, 'support': sup})


def confusion_figure(y, p, classes, title, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cm = confusion_matrix(y, p, labels=classes).astype(float); cm /= np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11)); im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f'{cm[i, j]:.2f}'.lstrip('0'), ha='center', va='center', fontsize=6, color='white' if cm[i, j] > 0.5 else 'black')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title); fig.colorbar(im, shrink=0.6)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def load_live_tests(root):
    """Webcam test sessions recorded with tools/live_letter_test (legacy v1 tool): landmarks of held static letters.
    Returns DataFrame with person, letter, hand, recording id and a (21,3) array per row (wrist-centred, pixel-proportional)."""
    d = os.path.join(root, 'live_tests'); rows = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith('_frames.csv'):
            continue
        t = pd.read_csv(os.path.join(d, f))
        t['rec'] = f[:-11] + '_' + t.letter + '_' + (t.groupby('letter').cumcount() // 12).astype(str)
        lm = t[[f'lm{i}' for i in range(63)]].values.astype(np.float32)
        for (_, r), v in zip(t.iterrows(), lm):
            if np.isfinite(v).all():
                rows.append({'person': r.person, 'hand': r.hand, 'letter': r.letter, 'rec': r.rec, 'p': v.reshape(21, 3)})
    return pd.DataFrame(rows)
