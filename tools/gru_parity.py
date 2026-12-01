"""Writes tools/gru_cases.json: test-video sequences + Keras GRU probabilities, for tools/gru_parity.mjs."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from signsense.landmarks import canonical_mirror
from signsense.motion import frame_arrays, sequence_features
import keras
v = np.load(os.path.join(ROOT, 'data', 'processed', 'video_landmarks.npz'), allow_pickle=True)
m = keras.models.load_model(os.path.join(ROOT, 'models', 'v2', 'dynamic_gru.keras'))
cases = []
for i in range(0, len(v['rel_path']), 40):
    n = int(v['n_frames'][i]); mk = v['mask'][i, :n]; hand = pd.Series(v['handedness'][i, :n][mk]).mode().iloc[0]
    shp, pos, pal = frame_arrays(v['lm'][i, :n][mk], v['wh'][i], canonical_mirror(hand))
    seq = sequence_features(shp, pos, pal)
    cases.append({'seq': np.round(seq, 6).tolist(), 'probs': m.predict(seq[None], verbose=0)[0].round(6).tolist(), 'label': str(v['label'][i])})
json.dump(cases, open(os.path.join(ROOT, 'tools', 'gru_cases.json'), 'w'))
print(len(cases), 'cases')
