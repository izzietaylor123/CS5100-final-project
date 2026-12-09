# CS5100 Final Project
 
Reads an image of a single staff of printed sheet music, predicts its musical symbols, and plays them back as audio.
 
```
staff image ──► CRNN (CNN + BiLSTM, CTC) ──► symbol sequence ──► synthesized audio
```
 
Trained on the [PrIMuS](https://grfia.dlsi.ua.es/primus/) dataset, then fine-tuned on Camera-PrIMuS, a version of the same samples with simulated camera distortions. Predictions use their semantic encoding, e.g. `clef-G2  timeSignature-2/4  note-A4_quarter  barline`.
 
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

**Camera-PrIMuS**: The same samples as distorted images, used for fine-tuning. Download `CameraPrIMuS.tgz` from the [PrIMuS page](https://grfia.dlsi.ua.es/primus/), and place it at:

```
sheet music/camera_primus/Corpus/<sample>/<sample>_distorted.jpg
                                         /<sample>.semantic
```

Each sample folder also contains the clean `<sample>.png`, so the training command below selects the distorted image with `--image-suffix`.
 
## Usage
 
Run everything from the repo root.
 
**Train** (70/15/15 train/val/test split; saves the best-validation model to `checkpoints/`):
 
```bash
python -m src.training --epochs 10
```

Training refuses to run if the checkpoint folder already contains `model.pt`. Use a new `--checkpoint-dir`, or pass `--overwrite`.

**Fine-tune on camera images** (starts from the clean model and saves to a separate folder, leaving `checkpoints/` untouched):

```bash
python -m src.training \
  --data-dir "sheet music/camera_primus/Corpus" \
  --only-ids-from "sheet music/primus/package_aa" \
  --image-suffix _distorted.jpg \
  --init-from checkpoints \
  --checkpoint-dir checkpoints_camera \
  --lr 3e-4 --epochs 5
```

| Option | Purpose |
|---|---|
| `--data-dir` | Folder of sample folders to train on (default: the clean `package_aa`) |
| `--image-suffix` | Image filename ending, `.png` (default) or `_distorted.jpg` |
| `--only-ids-from` | Keep only sample IDs found in this folder, so the train/val/test split matches the clean one |
| `--init-from` | Start from this checkpoint folder and reuse its `vocab.json` |
| `--checkpoint-dir` | Where to save `model.pt`, `vocab.json` and `history.json` (default: `checkpoints`) |
| `--overwrite` | Allow writing into a folder that already has `model.pt` |
| `--limit N` | Use only N samples, for quick tests |
 
**Predict and play** a staff image:
 
```bash
python -m src.predict "sheet music/primus/package_aa/<sample>/<sample>.png" --out {save_path}.wav
```

Use `--checkpoint-dir checkpoints_camera` to predict with the camera fine-tuned model (default: `checkpoints`).
 
**Play a `.semantic` file** (no model needed):
 
```bash
python -m src.convert_to_music "sheet music/primus/package_aa/<sample>/<sample>.semantic"
```
**Analyze the models**:
 ```bash
python -m src.accuracy --n {number of samples, default 100} --seed {to reproduce results, optional}
```

## Project layout
 
```
src/            preprocessing, dataset, model, CTC loss, training, decoding, audio synthesis
test_scripts/   unit-style checks (pooling, CTC loss, preprocessing) and visualizations of conv/pooling
checkpoints/    trained weights and vocab (created by training; git-ignored)
checkpoints_camera/   camera fine-tuned weights and vocab (git-ignored)
```
 