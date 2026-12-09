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
        #raise NotImplementedError("design MyClassifier")
        self.layers = nn.Sequential(
            nn.Linear(2,32), #2 input feature because each input has two features
            nn.ReLU(), #allows the model to learn nonlinear relationships
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,3) #3 output neurons because there are 3 classes
        )

    def forward(self, x):
        # TODO: return logits of shape (N, 3)
        #raise NotImplementedError("implement forward()")
        return self.layers(x)
