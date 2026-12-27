"""Subject-held-out evaluation on the nine labeled BCI III V sessions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from models import EEG_CNN, EEG_DNN

ROOT = Path(__file__).resolve().parent
SUBJECTS = (1, 2, 3)
LABELS = (2, 3, 7)
NAMES = ("Left hand", "Right hand", "Word generation")
MODELS = {"cnn": EEG_CNN, "dnn": EEG_DNN}


def load_subject(subject):
    sessions = [loadmat(ROOT / "data_bci" / f"train_subject{subject}_psd0{i}.mat")
                for i in range(1, 4)]
    x = np.vstack([s["X"] for s in sessions])
    y = np.concatenate([s["Y"].ravel() for s in sessions])
    if x.shape != (len(y), 96) or not np.isfinite(x).all() or not np.isin(y, LABELS).all():
        raise ValueError(f"Invalid input for participant {subject}")
    return x, np.searchsorted(LABELS, y)


def inputs(x, kind):
    return x.reshape(-1, 1, 8, 12) if kind == "cnn" else x


def train(kind, held_out, data, epochs):
    torch.manual_seed(41 + held_out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids = [s for s in SUBJECTS if s != held_out]
    x = np.vstack([data[s][0] for s in train_ids])
    y = np.concatenate([data[s][1] for s in train_ids])
    scaler = StandardScaler().fit(x)
    features = inputs(torch.tensor(scaler.transform(x), dtype=torch.float32, device=device), kind)
    targets = torch.tensor(y, dtype=torch.long, device=device)
    model = MODELS[kind]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.bincount(targets).float().reciprocal())
    for epoch in range(epochs):
        for rows in torch.randperm(len(y), device=device).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features[rows]), targets[rows])
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 50 == 0:
            print(kind, held_out, epoch + 1, flush=True)
    return dict(kind=kind, held_out=held_out, epochs=epochs, state=model.cpu().state_dict(),
                mean=torch.tensor(scaler.mean_), scale=torch.tensor(scaler.scale_))


@torch.inference_mode()
def predict(checkpoint, x):
    kind = checkpoint["kind"]
    model = MODELS[kind]()
    model.load_state_dict(checkpoint["state"])
    model.eval()
    x = torch.as_tensor(x, dtype=torch.float64)
    if x.ndim != 2 or x.shape[1] != 96 or not torch.isfinite(x).all():
        raise ValueError("Expected finite PSD rows with 96 features")
    x = ((x - checkpoint["mean"]) / checkpoint["scale"]).float()
    return model(inputs(x, kind)).argmax(1).numpy()


def evaluate(checkpoint, data):
    subject = checkpoint["held_out"]
    x, y = data[subject]
    predictions = predict(checkpoint, x)
    acc = accuracy_score(y, predictions)
    f1 = f1_score(y, predictions, average="macro")
    print(f"{checkpoint['kind']} held out {subject}: {sum(y == predictions)}/{len(y)} "
          f"accuracy={acc:.6f} macro_f1={f1:.6f}", flush=True)
    return acc, f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    data = {s: load_subject(s) for s in SUBJECTS}
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    for kind in MODELS:
        scores = []
        for subject in SUBJECTS:
            path = folder / f"{kind}-{subject}.pt"
            torch.save(train(kind, subject, data, args.epochs), path)
            scores.append(evaluate(torch.load(path, weights_only=True, map_location="cpu"), data))
        print(kind, "mean accuracy and macro F1", np.mean(scores, axis=0), flush=True)


if __name__ == "__main__":
    main()
