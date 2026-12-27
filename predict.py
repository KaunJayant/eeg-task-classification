"""Run an EEG task prediction or score every included checkpoint on CPU."""
import argparse

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, f1_score

from benchmark import LABELS, MODELS, NAMES, ROOT, SUBJECTS, evaluate, load_subject, predict


def load_checkpoint(kind, subject):
    path = ROOT / "weights" / f"{kind}-{subject}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["held_out"] != subject or checkpoint["kind"] != kind:
        raise ValueError(f"Checkpoint identity mismatch in {path.name}")
    return checkpoint


def verify():
    data = {subject: load_subject(subject) for subject in SUBJECTS}
    baseline = []
    for subject, (_, labels) in data.items():
        training = np.concatenate([y for s, (_, y) in data.items() if s != subject])
        majority = np.full_like(labels, np.bincount(training).argmax())
        baseline.append((accuracy_score(labels, majority),
                         f1_score(labels, majority, average="macro")))
    accuracy, macro_f1 = np.mean(baseline, axis=0)
    print(f"Majority mean accuracy {accuracy:.2%}, macro F1 {macro_f1:.4f}")
    for kind in MODELS:
        scores = [evaluate(load_checkpoint(kind, s), data) for s in SUBJECTS]
        accuracy, macro_f1 = np.mean(scores, axis=0)
        print(f"{kind.upper()} mean accuracy {accuracy:.2%}, macro F1 {macro_f1:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Score all held-out participants")
    parser.add_argument("--model", choices=MODELS, default="cnn")
    parser.add_argument("--subject", choices=SUBJECTS, type=int, default=1,
                        help="Use the checkpoint trained without this participant")
    parser.add_argument("--session", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--row", type=int, default=0, help="Zero-based index in the session")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify:
        verify()
        return
    split = "test" if args.session == 4 else "train"
    name = f"{split}_subject{args.subject}_psd0{args.session}.mat"
    session = loadmat(ROOT / "data_bci" / name)
    if not 0 <= args.row < len(session["X"]):
        parser.error(f"row must be between 0 and {len(session['X']) - 1}")
    model = load_checkpoint(args.model, args.subject)
    label = predict(model, session["X"][[args.row]])[0]
    print(f"{args.model.upper()} | {name} | row {args.row}")
    print(f"Prediction: {NAMES[label]}")
    if "Y" in session:
        actual = LABELS.index(int(session["Y"].ravel()[args.row]))
        print(f"Recorded task: {NAMES[actual]}")


if __name__ == "__main__":
    main()
