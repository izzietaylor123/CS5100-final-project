"""Train the CRNN with CTC loss.

Run from the repo root:
    python -m src.training [--epochs 10] [--batch-size 16] [--lr 1e-3] [--limit N]

Extra options for training on another dataset (e.g. camera distorted PrIMuS dataset)
without modifying existing checkpoints:
    --data-dir          folder of sample folders
    --image-suffix      image filename ending, e.g. .png or _distorted.jpg
    --only-ids-from     keep only samples whose folder names exist in this folder,
                        so the split matches the clean-data split
    --checkpoint-dir    where to save model.pt, vocab.json, history.json
    --init-from         checkpoint dir to start from (fine-tune); reuses its vocab
    --overwrite         allow writing into a checkpoint dir that already has model.pt

Saves model.pt, vocab.json and history.json
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.ctc_loss import CTCSequenceLoss
from src.dataset import PrimusDataset, collate_batch
from src.decode import greedy_decode, split_flat_labels, symbol_error_rate
from src.model import CRNN
from src.vocab import build_vocab

DATA_DIR = Path("sheet music/primus/package_aa")
CHECKPOINT_DIR = Path("checkpoints")


def subfolder_names(path):
    """Names of the folders directly inside path.

    os.scandir knows whether each entry is a folder without a separate disk
    lookup per entry, which is much faster than Path.is_dir() on ~90k samples.
    """
    with os.scandir(path) as entries:
        return [e.name for e in entries if e.is_dir()]


def split_folders(data_dir=DATA_DIR, limit=None, only_ids_from=None):
    """Return (train_dirs, val_dirs, test_dirs): a fixed 70/15/15 split."""
    names = sorted(subfolder_names(data_dir))

    # keep only sample IDs that also exist in clean dataset, so the shuffle
    # below produces the same split as on that dataset
    if only_ids_from:
        keep = set(subfolder_names(only_ids_from))
        names = [n for n in names if n in keep]

    folders = [Path(data_dir) / n for n in names]
    random.Random(42).shuffle(folders)   # seed 42 -> same shuffle every run
    if limit:
        folders = folders[:limit]

    n = len(folders)
    return (folders[: int(0.7 * n)],
            folders[int(0.7 * n): int(0.85 * n)],
            folders[int(0.85 * n):])


def make_splits(data_dir=DATA_DIR, limit=None, image_suffix=".png",
                token_to_id=None, only_ids_from=None):
    # 70/15/15 split for training, validation, and testing
    train_dirs, val_dirs, test_dirs = split_folders(data_dir, limit, only_ids_from)
    folders = train_dirs + val_dirs + test_dirs

    if token_to_id is None:
        label_paths = [d / (d.name + ".semantic") for d in folders]
        token_to_id, id_to_token = build_vocab(label_paths)
    else:
        # reuse an existing vocabulary so token numbers match saved weights
        id_to_token = {0: "<blank>", **{i: t for t, i in token_to_id.items()}}

    datasets = tuple(PrimusDataset(d, token_to_id, image_suffix)
                     for d in (train_dirs, val_dirs, test_dirs))
    return datasets, token_to_id, id_to_token


def run_epoch(model, loader, criterion, device, id_to_token, optimizer=None,
              log_every=50, name=""):
    """One pass over loader. Trains if optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, refs = 0.0, [], []

    with torch.set_grad_enabled(training):
        for step, (images, labels, widths, label_lengths) in enumerate(loader, 1):
            images = images.to(device)
            input_lengths = model.output_lengths(widths)
            logits = model(images)
            loss = criterion(logits, labels, input_lengths, label_lengths)

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            total_loss += loss.item()
            if step % log_every == 0 or step == len(loader):
                print(f"  {name} batch {step}/{len(loader)} "
                      f"loss={total_loss / step:.3f}", flush=True)
            if not training:
                preds += greedy_decode(logits, input_lengths, id_to_token)
                refs += split_flat_labels(labels, label_lengths, id_to_token)

    avg_loss = total_loss / max(len(loader), 1)
    ser = symbol_error_rate(preds, refs) if not training else None
    return avg_loss, ser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None,
                        help="use only N samples (for quick tests)")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--image-suffix", default=".png")
    parser.add_argument("--only-ids-from", default=None)
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    if (ckpt_dir / "model.pt").exists() and not args.overwrite:
        raise SystemExit(f"{ckpt_dir}/model.pt already exists. "
                         "Choose a new --checkpoint-dir (or pass --overwrite).")

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")

    vocab = None
    if args.init_from:
        vocab = json.loads((Path(args.init_from) / "vocab.json").read_text())

    (train_ds, val_ds, test_ds), token_to_id, id_to_token = make_splits(
        args.data_dir, args.limit, args.image_suffix, vocab, args.only_ids_from)
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} "
          f"test={len(test_ds)} vocab={len(token_to_id)}")

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          collate_fn=collate_batch)
    train_loader, val_loader, test_loader = (
        loader(train_ds, True), loader(val_ds, False), loader(test_ds, False))

    model = CRNN(num_classes=len(token_to_id) + 1).to(device)
    if args.init_from:
        model.load_state_dict(torch.load(Path(args.init_from) / "model.pt",
                                         map_location=device))
        print(f"initialized from {args.init_from}")
    criterion = CTCSequenceLoss(blank=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "vocab.json").write_text(json.dumps(token_to_id))

    best_ser = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        print(f"--- epoch {epoch}/{args.epochs} ---", flush=True)
        train_loss, _ = run_epoch(model, train_loader, criterion, device,
                                  id_to_token, optimizer, name="train")
        val_loss, val_ser = run_epoch(model, val_loader, criterion, device,
                                      id_to_token, name="val")
        saved = val_ser < best_ser
        if saved:
            best_ser = val_ser
            torch.save(model.state_dict(), ckpt_dir / "model.pt")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_ser": val_ser})
        (ckpt_dir / "history.json").write_text(json.dumps(history))
        print(f"epoch {epoch}/{args.epochs} done in {time.time() - start:.0f}s: "
              f"train_loss={train_loss:.3f} val_loss={val_loss:.3f} "
              f"val_SER={val_ser:.3f}" + (" (saved best)" if saved else ""),
              flush=True)

    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    test_loss, test_ser = run_epoch(model, test_loader, criterion, device, id_to_token)
    print(f"test: loss={test_loss:.3f} SER={test_ser:.3f}")


if __name__ == "__main__":
    main()