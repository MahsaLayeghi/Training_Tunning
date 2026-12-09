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
    model = MyClassifier()
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr = 0.01)

    # TODO: choose an epoch count.
    num_epochs = 300
    train_loss_history = []


    # TODO: training loop — zero_grad -> forward -> loss -> backward -> step
    model.train()

    for _ in range(num_epochs):
        #pass
        optimiser.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimiser.step()
        train_loss_history.append(loss.item()) 


    # TODO: compute test_accuracy in eval mode inside torch.no_grad()
    test_accuracy = 0.0
    model.eval()

    with torch.no_grad():
        logits = model(X_test)
        prediction = logits.argmax(dim=1)
        test_accuracy = (prediction == y_test).float().mean().item()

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
