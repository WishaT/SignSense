# Data

The **raw dataset is not in this repository** (5.6 GB). Download UAlpha40 version 3 from
[Mendeley Data](https://data.mendeley.com/datasets/3pvnnckxyb/3) (CC BY 4.0) and unzip it into `data/raw/extracted/`.

What *is* here is small and is everything the models are trained from:

| File | What it is | Made by |
| --- | --- | --- |
| `control_gestures.csv` | 1,634 hand-point recordings of the space (open palm) and delete (thumbs down) gestures by the three team members. Hand points only, no images | team, recorded with the v1 tool |
| `urdu_lexicon.txt` | the 170-word dictionary used to correct finished words | team |
| `interim/clean_metadata.csv` | the cleaned dataset: one row per kept photo or video (21,359 photos, 393 videos) with letter, Urdu character, signer, original/augmented flag and image statistics | `pipeline/01_inventory_clean.py` |
| `interim/cleaning_log.csv` | every cleaning check, how many files it found, and what was done | step 1 |
| `interim/v1_vs_v3.csv` | file-by-file comparison of dataset versions 1 and 3 | step 1 |
| `processed/image_landmarks.npz` / `.csv` | MediaPipe hand points for every photo, which hand, and whether a hand was found | `pipeline/02_extract.py` |
| `processed/video_landmarks.npz` | hand points for every frame of every video | step 2 |
| `processed/label_audit.csv` | the train / validation / test split of every photo and the label-audit result | `pipeline/03_audit_split.py` |
| `processed/splits.csv` | which signer is in train, validation or test | step 3 |
| `processed/class_consistency.csv` | how consistently each letter is signed across people | step 3 |

**Without the raw dataset** you can run steps 3, 4, 6, 7, 8, 9 and 12 of `pipeline/` (all model training and the back-test data).
Steps 1, 2, 5, 10 and 11 read the photos and videos themselves, so they need the raw dataset.
