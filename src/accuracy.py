import argparse
import random
from pathlib import Path

from src.decode import aligned_accuracy, positional_accuracy
from src.predict import image_to_tokens, load_model
from src.training import split_folders
from src.vocab import read_tokens

NORMAL_DIR = Path("sheet music/primus/package_aa")
CAMERA_DIR = Path("sheet music/camera_primus")


def evaluate(name, test_dirs, image_suffix, checkpoint_dir, n, rng):
    """Score n random UNSEEN images from the test split and print the average accuracies."""
    if not test_dirs:
        print(f"{name}: no test samples found")
        return None
    chosen = rng.sample(test_dirs, min(n, len(test_dirs)))

    model, id_to_token = load_model(checkpoint_dir)
    aligned, positional = [], []
    for i, folder in enumerate(chosen, 1):
        image = folder / (folder.name + image_suffix)
        semantic = folder / (folder.name + ".semantic")
        predicted = image_to_tokens(image, model, id_to_token)
        truth = read_tokens(semantic)
        aligned.append(aligned_accuracy(predicted, truth)[0])
        positional.append(positional_accuracy(predicted, truth)[0])
        if i % 10 == 0 or i == len(chosen):
            print(f"  {name}: {i}/{len(chosen)} images, aligned accuracy: {aligned[-1]:.1%}", flush=True)

    avg_aligned = sum(aligned) / len(aligned)
    avg_positional = sum(positional) / len(positional)
    print(f"{name} ({len(chosen)} random test images of {len(test_dirs)}, model: {checkpoint_dir})")
    print(f"  Average aligned accuracy:    {avg_aligned:.1%}")
    print(f"  Average positional accuracy: {avg_positional:.1%}\n")
    return avg_aligned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100,
                        help="number of random images per dataset (default 100)")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed, to pick the same images again")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--camera-checkpoint-dir", default="checkpoints_camera")
    parser.add_argument("--data-dir", default=str(NORMAL_DIR))
    parser.add_argument("--camera-dir", default=str(CAMERA_DIR))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    print()
    # same seed-42 split as training, so these images were never trained on
    _, _, normal_test = split_folders(args.data_dir)
    _, _, camera_test = split_folders(args.camera_dir, only_ids_from=args.data_dir)

    evaluate("Normal PrIMuS", normal_test, ".png", args.checkpoint_dir, args.n, rng)
    evaluate("Camera PrIMuS", camera_test, "_distorted.jpg",
             args.camera_checkpoint_dir, args.n, rng)


if __name__ == "__main__":
    main()
