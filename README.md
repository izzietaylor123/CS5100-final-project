# CS5100 Final Project
 
Reads an image of a single staff of printed sheet music, predicts its musical symbols, and plays them back as audio.
 
```
staff image ──► CRNN (CNN + BiLSTM, CTC) ──► symbol sequence ──► synthesized audio
```
 
Trained on the [PrIMuS](https://grfia.dlsi.ua.es/primus/) dataset. Predictions use its semantic encoding, e.g. `clef-G2  timeSignature-2/4  note-A4_quarter  barline`.
 
## How it works
 
| Stage | What happens | File |
|---|---|---|
| Preprocess | Grayscale, resize to 64 px tall, and invert so ink = 1 | `src/preprocess.py` |
| Model | 3 conv/ReLU/max-pool blocks, 2-layer bidirectional LSTM, linear classifier | `src/model.py` |
| Loss | CTC, so no per-symbol alignment labels are needed | `src/ctc_loss.py` |
| Decode | Greedy CTC decoding; accuracy measured as symbol error rate (SER) | `src/decode.py` |
| Audio | Maps note, rest and time-signature tokens to pitch and duration, then synthesizes a waveform | `src/convert_to_music.py` |
 
## Setup
 
Requires Python 3.10–3.12.
 
```bash
git clone https://github.com/izzietaylor123/CS5100-final-project.git
cd CS5100-final-project
 
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
 
pip install --upgrade pip
pip install -r requirements.txt
```
 
### Dataset
 
Download [PrIMuS](https://grfia.dlsi.ua.es/primus/packages/primusCalvoRizoAppliedSciences2018.tgz) (too large for git) and extract it so the samples sit at:
 
```
sheet music/primus/package_aa/<sample>/<sample>.png
                                      /<sample>.semantic
```
 
## Usage
 
Run everything from the repo root.
 
**Train** (70/15/15 train/val/test split; saves the best-validation model to `checkpoints/`):
 
```bash
python -m src.training --epochs 10
```
 
**Predict and play** a staff image:
 
```bash
python -m src.predict "sheet music/primus/package_ab/<sample>/<sample>.png" --out out.wav
```
 
**Play a `.semantic` file** (no model needed):
 
```bash
python src/convert_to_music.py "sheet music/primus/package_ab/<sample>/<sample>.semantic"
```
 
## Project layout
 
```
src/            preprocessing, dataset, model, CTC loss, training, decoding, audio synthesis
test_scripts/   unit-style checks (pooling, CTC loss, preprocessing) and visualizations of conv/pooling
checkpoints/    trained weights and vocab (created by training; git-ignored)
```
 