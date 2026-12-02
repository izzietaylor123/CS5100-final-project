"""End-to-end pipeline: sheet music image -> symbols -> audio.

Run from the repo root:
    python -m src.predict path/to/image.png [--bpm 120] [--out out.wav] [--no-play]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from src.convert_to_music import sample_to_audio
from src.decode import greedy_decode
from src.model import CRNN
from src.preprocess import load_image


def load_model(checkpoint_dir="checkpoints", device="cpu"):
    checkpoint_dir = Path(checkpoint_dir)
    token_to_id = json.loads((checkpoint_dir / "vocab.json").read_text())
    id_to_token = {0: "<blank>", **{i: t for t, i in token_to_id.items()}}
    model = CRNN(num_classes=len(token_to_id) + 1)
    model.load_state_dict(torch.load(checkpoint_dir / "model.pt", map_location=device))
    return model.to(device).eval(), id_to_token


def image_to_tokens(image_path, model, id_to_token, device="cpu"):
    img = load_image(str(image_path))                              # (64, W)
    x = torch.from_numpy(img)[None, None].to(device)               # (1, 1, 64, W)
    with torch.no_grad():
        logits = model(x)
    lengths = model.output_lengths(torch.tensor([img.shape[1]]))
    return greedy_decode(logits, lengths, id_to_token)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--bpm", type=int, default=120)
    parser.add_argument("--out", help="save audio to this .wav file")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()

    model, id_to_token = load_model(args.checkpoint_dir)
    tokens = image_to_tokens(args.image, model, id_to_token)
    print("Predicted:", "\t".join(tokens))

    audio = sample_to_audio(tokens, bpm=args.bpm, play=not args.no_play)
    if args.out:
        wavfile.write(args.out, 44100, (audio * 32767).astype(np.int16))
        print("Saved", args.out)


if __name__ == "__main__":
    main()
