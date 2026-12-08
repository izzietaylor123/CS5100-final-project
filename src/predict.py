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
from src.decode import (aligned_accuracy, edit_distance, greedy_decode,
                        positional_accuracy)
from src.model import CRNN
from src.preprocess import load_image
from src.vocab import read_tokens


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


def find_semantic_file(image_path):
    """Source the semantic file corresponding to the given image to get the true labels for comparison.

    Uses the folder name (not the image name) so camera images like
    <sample>_distorted.jpg still find <sample>.semantic.
    """
    folder = Path(image_path).parent
    path = folder / (folder.name + ".semantic")
    return path if path.exists() else None


def compare_to_truth(predicted, truth, show_sections=True):
    """Score the prediction against the true tokens, one section at a time."""
    accuracy, pairs, scores = aligned_accuracy(predicted, truth)
    positional, _ = positional_accuracy(predicted, truth)

    if show_sections:
        print(f"\n{'#':>3}  {'score':>5}  {'true':<28} {'predicted':<28} comment")
        for i, ((t, p), score) in enumerate(zip(pairs, scores)):
            if t is None:
                comment = "(extra token)"
            elif p is None:
                comment = "(missed token)"
            elif score == 0.5:
                comment = "(half right: pitch or duration)"
            elif t != p:
                comment = "(wrong token)"
            else:
                comment = "(correct)"
            print(f"{i:>3}  {score:>5g}  {t or '-':<28} {p or '-':<28} {comment}")

    ser = edit_distance(predicted, truth) / max(len(truth), 1)
    print(f"\nSections matched: {sum(scores):g}/{len(scores)}")
    print(f"Aligned accuracy: {accuracy:.1%}")
    print(f"Positional accuracy (no alignment): {positional:.1%}")
    print(f"Symbol error rate (edit distance): {ser:.1%}")
    return accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--bpm", type=int, default=120)
    parser.add_argument("--out", help="save audio to this .wav file")
    parser.add_argument("--no-play", action="store_true")
    parser.add_argument("--no-compare", action="store_true",
                        help="skip comparing against the .semantic file")
    args = parser.parse_args()

    model, id_to_token = load_model(args.checkpoint_dir)
    tokens = image_to_tokens(args.image, model, id_to_token)

    if not args.no_compare:
        semantic_path = find_semantic_file(args.image)
        if semantic_path:
            compare_to_truth(tokens, read_tokens(semantic_path))
        else:
            print("No .semantic file next to the image; skipping comparison.")
            print("Predicted:", "\t".join(tokens)) # print just the predicted tokens if we can't compare to truth


    audio = sample_to_audio(tokens, bpm=args.bpm, play=not args.no_play)
    if args.out:
        wavfile.write(args.out, 44100, (audio * 32767).astype(np.int16))
        print("Saved", args.out)


if __name__ == "__main__":
    main()
