import json, os, subprocess, sys
import torch

from model import MyClassifier
from data import get_data


def test_model_shape():
    m = MyClassifier()
    out = m(torch.zeros(4, 2))
    assert out.shape == (4, 3), f"expected (4,3), got {out.shape}"


def test_data_shapes():
    Xtr, ytr, Xte, yte = get_data()
    assert Xtr.shape[1] == 2
    assert Xte.shape[1] == 2
    assert ytr.dtype == torch.long
    assert set(ytr.tolist()) == {0, 1, 2}


def test_training_runs():
    result = subprocess.run(
        [sys.executable, "train.py"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, f"train.py failed:\n{result.stderr}"
    assert os.path.exists("results.json")


def test_loss_decreased():
    with open("results.json") as f:
        d = json.load(f)
    hist = d["train_loss_history"]
    assert len(hist) >= 50, "need >=50 epochs"
    early = sum(hist[:5]) / 5
    late = sum(hist[-5:]) / 5
    assert late < early * 0.9, f"loss did not meaningfully decrease: {early:.3f} -> {late:.3f}"


def test_accuracy_above_bar():
    with open("results.json") as f:
        d = json.load(f)
    acc = d["test_accuracy"]
    assert 0.0 <= acc <= 1.0
    assert acc >= 0.90, (
        f"test_accuracy = {acc:.4f} — target is 0.90. Try more epochs, "
        "a wider hidden layer, or a smaller learning rate."
    )
