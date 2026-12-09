"""Train and evaluate MyClassifier on the blobs dataset.

Run me with:  bash run.sh
"""
import json
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_data
from model import MyClassifier


def train_and_evaluate():
    """Return (train_loss_history, test_accuracy).

    Target: test_accuracy >= 0.90 on the held-out split.
    """
    torch.manual_seed(0)
    X_train, y_train, X_test, y_test = get_data()

    # TODO: instantiate your model, CrossEntropyLoss, and an optimiser.
    model = None
    criterion = None
    optimiser = None

    # TODO: choose an epoch count.
    num_epochs = 0
    train_loss_history = []

    # TODO: training loop — zero_grad -> forward -> loss -> backward -> step
    for _ in range(num_epochs):
        pass

    # TODO: compute test_accuracy in eval mode inside torch.no_grad()
    test_accuracy = 0.0

    return train_loss_history, test_accuracy


def main():
    history, acc = train_and_evaluate()
    if not history:
        raise SystemExit("train_and_evaluate() returned an empty history — did you fill in the loop?")
    print(f"epochs: {len(history)}")
    print(f"loss[0]:    {history[0]:.4f}")
    print(f"loss[-1]:   {history[-1]:.4f}")
    print(f"test acc:   {acc:.4f}   (target: >= 0.90)")
    with open("results.json", "w") as f:
        json.dump({"train_loss_history": history, "test_accuracy": acc}, f)


if __name__ == "__main__":
    main()
