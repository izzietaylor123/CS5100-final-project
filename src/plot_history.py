import json
from pathlib import Path
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent.parent
history_path = project_root / "checkpoints" / "history.json"
if not history_path.exists():
    raise FileNotFoundError(
        f"Training history not found at {history_path}. "
        "Run `python -m src.training` from the project root first."
    )

with history_path.open() as history_file:
    h = json.load(history_file)
epochs = [r["epoch"] for r in h]

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.plot(epochs, [r["train_loss"] for r in h], label="train")
a.plot(epochs, [r["val_loss"] for r in h], label="validation")
a.set(xlabel="epoch", ylabel="CTC loss", title="Loss")
a.legend()
b.plot(epochs, [r["val_ser"] for r in h])
b.set(xlabel="epoch", ylabel="SER", title="Validation symbol error rate")
fig.tight_layout()
fig.savefig(project_root / "loss_curve.png", dpi=200)
