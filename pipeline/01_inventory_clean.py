"""Step 1: inventory and cleaning of the raw UAlpha40 v3 dataset (non-destructive: raw files are never changed).

Outputs (data/interim/):
  inventory.csv        every raw file: folder, parsed subject / class number / generated flag, size, md5,
                       width, height, brightness, contrast, sharpness, perceptual hash
  clean_metadata.csv   one row per KEPT file with label, subject, generated flag and cleaning flags
  cleaning_log.csv     each issue, how many files, what was done
  v1_vs_v3.csv         comparison with the version-1 inventory the old project used
Run: .venv\\Scripts\\python.exe pipeline\\01_inventory_clean.py
"""
import hashlib, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense import letters as L  # noqa: E402

RAW = os.path.join(ROOT, 'data', 'raw', 'extracted')
OUT = os.path.join(ROOT, 'data', 'interim'); os.makedirs(OUT, exist_ok=True)
PAT = re.compile(r'^(?P<subject>s\d+)(?:-(?P<num>\d+)(?P<name>[A-Za-z]+))?(?:-Generated-(?P<gen>\d+))?\.(?P<ext>\w+)$', re.I)


def find_root():
    from pipeline_paths import raw_root
    return raw_root()


def analyse(path):
    out = {'path': path}
    data = open(path, 'rb').read()
    out['md5'] = hashlib.md5(data).hexdigest(); out['size_kb'] = len(data) / 1024
    if path.lower().endswith('.mp4'):
        cap = cv2.VideoCapture(path)
        out.update(width=cap.get(cv2.CAP_PROP_FRAME_WIDTH), height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                   frames=cap.get(cv2.CAP_PROP_FRAME_COUNT), fps=cap.get(cv2.CAP_PROP_FPS), readable=cap.isOpened() and cap.read()[0])
        cap.release(); return out
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)   # half size: faster, enough for statistics
    if img is None:
        out['readable'] = False; return out
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    out.update(readable=True, width=img.shape[1] * 2, height=img.shape[0] * 2, brightness=float(g.mean()), contrast=float(g.std()),
               sharpness=float(cv2.Laplacian(cv2.resize(g, (256, int(256 * g.shape[0] / g.shape[1]))), cv2.CV_64F).var()),
               dhash=''.join('1' if b else '0' for b in bits))
    return out


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    root = find_root()
    rows = []
    for folder in sorted(os.listdir(root)):
        fp = os.path.join(root, folder)
        if not os.path.isdir(fp):
            continue
        for fn in sorted(os.listdir(fp)):
            m = PAT.match(fn)
            rows.append({'folder': folder, 'filename': fn, 'rel_path': f'{folder}/{fn}', 'path': os.path.join(fp, fn),
                         'subject': m['subject'] if m else None, 'num_in_name': int(m['num']) if m and m['num'] else None,
                         'name_in_name': (m['name'] or '').lower() if m else None, 'generated': bool(m and m['gen']),
                         'ext': os.path.splitext(fn)[1].lower(), 'parsed': bool(m)})
    inv = pd.DataFrame(rows)
    inv['media'] = inv['ext'].map({'.jpg': 'image', '.jpeg': 'image', '.png': 'image', '.mp4': 'video'}).fillna('other')
    print('files:', len(inv), inv['media'].value_counts().to_dict(), '| folders:', inv['folder'].nunique())
    with ProcessPoolExecutor(max_workers=10) as ex:
        stats = pd.DataFrame(list(ex.map(analyse, inv['path'], chunksize=64)))
    inv = inv.merge(stats, on='path')
    inv.drop(columns=['path']).to_csv(os.path.join(OUT, 'inventory.csv'), index=False)

    log = []
    def add(issue, n, action): log.append({'issue': issue, 'files': int(n), 'action': action}); print(f'  {issue}: {n} -> {action}')
    from pipeline_paths import label_of
    inv['label'] = inv['folder'].map(label_of)
    inv['folder_kind'] = np.where(inv['folder'].str.endswith('-Original'), 'original', np.where(inv['folder'].str.endswith('-Augmented'), 'augmented', 'video'))
    unknown = ~inv['label'].isin(L.ALL); add('folders that are not one of the 40 classes', inv.loc[unknown, 'folder'].nunique(), 'ignored')
    inv = inv[~unknown].copy()
    bad_kind = ((inv.folder_kind == 'original') & inv.generated) | ((inv.folder_kind == 'augmented') & ~inv.generated)
    add('file in Original/Augmented folder that disagrees with its "Generated" name', bad_kind.sum(), 'kept; generated flag taken from the file name')
    add('unreadable files', (~inv['readable'].astype(bool)).sum(), 'dropped')
    inv['keep'] = inv['readable'].astype(bool)
    add('file names not matching the naming pattern', (~inv['parsed']).sum(), 'kept; subject taken where possible')
    # class number in the file name vs folder
    exp = inv['label'].map(L.NUM)
    mism = inv['num_in_name'].notna() & (inv['num_in_name'] != exp)
    inv['name_class'] = inv['num_in_name'].map(L.FOLDER_BY_NUM)
    add('class number in file name differs from folder', mism.sum(), 'see below')
    # exact duplicates
    inv = inv.sort_values(['md5', 'generated', 'filename']).reset_index(drop=True)
    grp = inv[inv['keep']].groupby('md5')
    cross = grp['label'].transform('nunique') > 1
    xmd5 = set(inv.loc[inv['keep']].loc[cross, 'md5'])
    add('files whose exact copy sits in another class folder', inv['md5'].isin(xmd5).sum(), 'drop the copy whose file-name class disagrees with its folder')
    drop_x = inv['md5'].isin(xmd5) & mism
    inv.loc[drop_x, 'keep'] = False
    # remaining mismatched names (not cross-duplicates): flag for the label audit
    inv['flag_name_mismatch'] = mism & inv['keep']
    add('remaining name/folder mismatches (not duplicates)', inv['flag_name_mismatch'].sum(), 'kept, flagged for the landmark label audit')
    k = inv[inv['keep']]
    dup = k.duplicated(['md5'], keep='first'); dup_idx = k.index[dup]
    add('exact duplicate files (same bytes) within a class', len(dup_idx), 'dropped, first copy kept')
    inv.loc[dup_idx, 'keep'] = False
    # perceptual near-duplicates (same dhash, same class, same subject): flagged only
    img = inv['keep'] & (inv['media'] == 'image')
    inv['dhash_group'] = inv[img].groupby(['label', 'dhash']).ngroup()
    nd = inv[img].groupby(['label', 'dhash'])['filename'].transform('count') > 1
    add('near-duplicate images (same perceptual hash and class)', nd.sum(), 'kept (augmented copies), grouped by subject in splits')
    add('images without a subject id', (img & inv['subject'].isna()).sum(), 'kept; grouped by file name')
    inv['subject'] = inv['subject'].fillna('unknown_' + inv['filename'])

    clean = inv[inv['keep']].copy()
    clean['dynamic'] = clean['label'].isin(L.DYNAMIC)
    clean['char'] = clean['label'].map(L.CHAR)
    cols = ['rel_path', 'folder_kind', 'label', 'char', 'dynamic', 'media', 'subject', 'generated', 'width', 'height', 'size_kb', 'brightness',
            'contrast', 'sharpness', 'frames', 'fps', 'md5', 'dhash', 'flag_name_mismatch', 'name_class']
    clean[cols].to_csv(os.path.join(OUT, 'clean_metadata.csv'), index=False)
    pd.DataFrame(log).to_csv(os.path.join(OUT, 'cleaning_log.csv'), index=False)

    # version 1 (old project) vs version 3
    v1p = os.path.join(ROOT, 'legacy_v1', 'dataset', 'file_inventory.csv')
    if os.path.exists(v1p):
        v1 = pd.read_csv(v1p); v1['key'] = v1['rel_folder'].str.split('/').str[-1] + '/' + v1['filename']
        inv['key'] = inv['label'] + '/' + inv['filename']
        a, b = set(v1['key']), set(inv['key'])
        cmp = pd.DataFrame({'only_in_v1': [len(a - b)], 'only_in_v3': [len(b - a)], 'in_both': [len(a & b)],
                            'v1_files': [len(a)], 'v3_files': [len(b)]})
        cmp.to_csv(os.path.join(OUT, 'v1_vs_v3.csv'), index=False); print('v1 vs v3:', cmp.iloc[0].to_dict())
        both = v1.merge(inv[['key', 'size_kb']], on='key', suffixes=('_v1', '_v3'))
        print('  files in both with a different size:', int((abs(both['size_kb_v1'] - both['size_kb_v3']) > 0.01).sum()))
        only3 = sorted(b - a); only1 = sorted(a - b)
        print('  examples only in v3:', only3[:8]); print('  examples only in v1:', only1[:8])
        pd.Series(only3, name='key').to_csv(os.path.join(OUT, 'only_in_v3.csv'), index=False)
        pd.Series(only1, name='key').to_csv(os.path.join(OUT, 'only_in_v1.csv'), index=False)

    print('\nkept:', clean['media'].value_counts().to_dict(), '| subjects (images):', clean.loc[clean.media == 'image', 'subject'].nunique(),
          '| subjects (videos):', clean.loc[clean.media == 'video', 'subject'].nunique(),
          '| subjects in both:', len(set(clean.loc[clean.media == 'image', 'subject']) & set(clean.loc[clean.media == 'video', 'subject'])))
    print('originals per class (min/max):', clean[(clean.media == 'image') & ~clean.generated].groupby('label').size().agg(['min', 'max']).to_dict())


if __name__ == '__main__':
    main()
