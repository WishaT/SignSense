# SignSense: Urdu fingerspelling to text

Spell a word in **Pakistan Sign Language (PSL)**, letter by letter, in front of a webcam and read it as **Urdu text**. SignSense recognises all 40 letters of the Urdu alphabet and runs entirely in the browser: no video leaves your device.

Names and new words have no sign of their own, so they are fingerspelled. SignSense covers this fingerspelling case.

## Results

Measured on signers who were never used for training or for choosing models.

| What | Result |
| --- | --- |
| Still letters (36), original photos of 13 new signers | **95.8%** (95% range 93.8–97.4%) |
| Still letters, if the look-alike pair ط/ڈ counts as one sign | 98.2% |
| Moving letters آ ج ڑ ہ, 61 videos | **95.1%** |
| Dictionary words typed exactly right (simulated camera stream) | 98.2% |
| Names typed exactly right | 92.9% |
| Real-photo/video words typed in the web app | 12 of 12 |
| Space and delete gestures mistaken for a letter | 0 times |

## How it works

1. **Find the hand:** Google MediaPipe finds 21 hand points in each camera frame.
2. **Describe its shape:** the points become 98 numbers (finger positions, joint bends, fingertip distances, palm direction). Left hands are mirrored, so both hands work.
3. **Still or moving?** If the hand's position or shape changes quickly, the movement goes to the moving-letter model (a GRU) for آ ج ڑ ہ. Otherwise the still-letter model (an MLP) reads the letter, space or delete.
4. **Type carefully:** a letter is typed once it is held for 0.65 s. Lower your hand to repeat a letter. **Open palm = space**, **thumbs down = delete** (hold to keep deleting). At each space, a dictionary fixes known words only when exactly one word fits.

## Try it

You need Python 3 and a webcam.

```powershell
python -m http.server 8080 --bind 127.0.0.1 --directory web
```

Open **http://127.0.0.1:8080** and press **Start camera**. Not sure of a sign? Open the **Letter guide**: a photo for every still letter and a video for every moving one.

In the app: **Pause** (or the P key) stops typing without turning off the camera, and **Stop camera** turns it off and keeps your text.

## Rebuild everything from the data

The models and the website are already in the repository. The cleaned data is too: `data/` holds the list of kept files, the hand points of every photo and video, the train/validation/test split and the team's gesture recordings (see [`data/README.md`](data/README.md)). So **retraining the models needs no download**: run steps 3, 4, 6, 7, 8, 9 and 12. Only steps 1, 2, 5, 10 and 11 read the photos and videos themselves.

To rebuild everything:

1. Download **UAlpha40 version 3** from [Mendeley Data](https://data.mendeley.com/datasets/3pvnnckxyb/3) (about 5.3 GB) and unzip it into `data/raw/extracted/` (only for steps 1, 2, 5, 10 and 11).
2. Install Python 3.12 and the pinned packages:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Run the 12 steps in `pipeline/` in order (`01_inventory_clean.py` … `12_results.py`). They run on a normal laptop CPU; extracting hand points takes about 30 minutes, everything else a few minutes.
4. Check the result with Node.js:

   ```powershell
   node tools/parity_check.mjs
   node tools/gru_parity.mjs
   node tools/backtest_words.mjs
   ```

## Project structure

```
SignSense/
├── web/          the website: live typing app, letter guide, project page (runs in the browser)
├── pipeline/     the 12 steps from raw data to the website's models
├── src/signsense the shared Python code (letters, hand features, movement, evaluation)
├── models/v2/    trained models
├── tools/        Python-vs-browser parity checks and the word back-test
├── reports/      every result, log and figure; REVIEW.md is a short summary
├── docs/         full technical documentation (PDF and Word)
```

## Documentation

- [`docs/SignSense_v2_Technical_Documentation.pdf`](docs/SignSense_v2_Technical_Documentation.pdf): dataset, cleaning, image quality, features, all models with their settings and results, the typing engine, evaluation and limitations.
- [`reports/REVIEW.md`](reports/REVIEW.md): a short review of what changed from version 1 and why.

## Limitations

- Accuracy was measured on dataset photos and videos of new signers plus one webcam recording. It has not yet been tested live with several people, rooms and cameras, or with fluent Deaf signers.
- ط and ڈ are signed with the same hand shape in the dataset, so only the dictionary can tell them apart; in names the app types ط.
- The space and delete gestures were recorded by 3 people.
- The dictionary is small (170 words), and speed on phones is not measured.

## Team

Data Science course project at FAST-NUCES, supervised by Ms. Sobia Tariq.

- Aamina Iftikhar
- Wisha Tahir
- Muhammad Fahad Idrees

## Credits

- **Dataset:** *UAlpha40: A Comprehensive Dataset of Urdu Alphabets for Pakistan Sign Language* by Shahood Sajid, Sameena Javaid and Yusra Baloch, Bahria University Karachi, [Mendeley Data](https://data.mendeley.com/datasets/3pvnnckxyb/3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The letter-guide photos and videos and the test videos in `web/` come from this dataset, resized.
- **Hand tracking:** [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (Apache 2.0).
- **Fonts:** Noto Nastaliq Urdu, Noto Naskh Arabic and Plus Jakarta Sans (SIL Open Font License).

## License

Code: MIT, see [`LICENSE`](LICENSE). The dataset material keeps its own CC BY 4.0 license.
