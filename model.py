"""You own this file. Define MyClassifier for a 2-feature -> 3-class task.

Requirements:
    - Subclass nn.Module.
    - Accept input of shape (N, 2).
    - Return raw logits of shape (N, 3) (no softmax here — CrossEntropyLoss
      applies it internally).

Depth, width, and activations are up to you.
"""
import torch
import torch.nn as nn


class MyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: define your layers.
        raise NotImplementedError("design MyClassifier")

    def forward(self, x):
        # TODO: return logits of shape (N, 3)
        raise NotImplementedError("implement forward()")
