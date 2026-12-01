"""Where the extracted raw dataset lives (data/raw/extracted/.../<40 class folders>)."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from signsense import letters as L  # noqa: E402

RAW = os.path.join(ROOT, 'data', 'raw', 'extracted')


def label_of(folder):
    """Version 3 splits every static letter into '<Letter>-Original' and '<Letter>-Augmented' folders."""
    for suf in ('-Original', '-Augmented'):
        if folder.endswith(suf):
            return folder[:-len(suf)]
    return folder


def raw_root():
    for dp, dns, _ in os.walk(RAW):
        if len(set(L.ALL) & {label_of(d) for d in dns}) >= 30:
            return dp
    raise SystemExit('class folders not found under ' + RAW)
