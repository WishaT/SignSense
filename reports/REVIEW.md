# SignSense v2: review of the rebuild (1 Dec 2026)

Version 1 of the project is in the team's original repository, [Fahad1110136/SignSense](https://github.com/Fahad1110136/SignSense); this repository holds version 2 only.

## 1. Results (people the models never saw)

| What | Result | How it was measured |
|---|---|---|
| Still letters (36) | **95.8%** (95% range 93.8–97.4%), top-3 99.6% | 454 original photos of 13 test people |
| …if ط/ڈ count as one sign | **98.2%** | same photos |
| Moving letters آ ج ڑ ہ | **95.1%** | 61 videos of test people |
| Non-letter movements rejected | 100% | 300 synthetic transitions/holds |
| Space / delete | 96–100% recall, **0 false alarms** | held-out recorder; 454 test letters + 480 webcam frames |
| Words typed exactly (dictionary on) | **98.2%** (170 words) | simulated camera stream from test people's hands |
| Words, dictionary off | 97.6% | same |
| Names (not in dictionary) | 92.9% | 28 names |
| Wrong letter → delete → fix | 100% (15) | same simulation |
| **Real browser, real pixels** | **12/12 words exact** | web app + MediaPipe JS, photos/videos of test people |
| Your webcam session (old recording) | 87.3% of frames, 35/40 letters | 1 person, not a fluent signer |

Image CNN (MobileNetV2, as in the proposal): 85.5%. Combined with landmarks: 96.9% (+1.1). Not deployed: small gain, heavy in a browser, and image models are what failed live in v1.

## 2. What was wrong with the old version

1. **Image models do not transfer to webcams** (dataset photos ≠ webcam frames). Hand landmarks do: 87% on your session vs 50% before.
2. Only ~80 real signers per letter: the 19,000 "augmented" photos are colour/noise/zoom copies of the same photos.
3. **ط and ڈ are signed with the same hand shape** in the dataset (see `reports/figures/signs/23_Tuey.jpg` and `13_Daal.jpg`). No model can separate them from a photo; the app now types the pair as one sign and the dictionary picks the letter.
4. Moving letters used a Record button and a model that removed the hand's movement. Videos *do* have person IDs (the old split was random).
5. The dataset labels themselves are fine: versions 1 and 3 have identical photos and labels (v3 only removed duplicates).

Correction to what I said during the session: left/right hands were **not** the problem. 79 of 84 signers use the right hand, like you.

## 3. How v2 works

Camera → MediaPipe 21 hand points (in the browser) → 98 shape features (left hands mirrored) → neural network (36 letters + space + delete) → a letter is typed when held ~0.65 s. A movement (position or shape changing) is sent to a GRU (آ ج ڑ ہ or "none"). If a moving letter started from a pose that was just typed, that letter is replaced. Holding thumbs-down keeps deleting. At a space, the dictionary corrects only unambiguous words, never names (with an undo button).

**Space/delete:** open palm and thumbs down were kept because the data shows they are 17–25× farther from every letter than letters are from each other, with zero false alarms.

## 4. Files

- `pipeline/01…12_*.py`: data cleaning → landmarks → audit/split → models → export → back-tests → results.
- `web/`: the website (index, live app, letter guide). Run: `.venv\Scripts\python.exe -m http.server 8080 --directory web`, open http://127.0.0.1:8080.
- `tools/`: parity checks (JS = Python), word back-test, test data.
- `reports/`: all numbers (`results_summary.json`), figures, sign sheets.

## 5. Fixes after the first team check

- Letter guide shows the whole photo (not a crop) and a looping, pausable video for each moving letter.
- Live app: Pause/Resume (button or P key), Stop camera, and automatic pause when the tab is hidden.
- Delete now works backwards through everything, including the space and the previous word.

## 6. Not tested / still to do

- **No live webcam test of v2 yet**: please run the app and sign letters and words (both hands, different light).
- Space/delete data comes from only 3 people; the "none" movements are synthetic.
- Speed on phones not measured (browser pane: ~30–40 ms per frame).
- Not done: notebooks for the course, a recording tool for new team data, committing/pushing.
