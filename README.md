# From-Scratch Training & Tuning Challenge

Design your own MLP, write the training loop, and drive test accuracy above **0.90** on a 3-class blob dataset.

## Layout

```
data.py    given
model.py   YOU own — define MyClassifier
train.py   YOU own — write train_and_evaluate()
tests/     given
```

## Quickstart

```bash
bash run.sh  # train, evaluate, save results.json
bash test.sh # pytest
```

## Reflection

**Architecture** 
I designed a neural network with two hidden layers containing 32 and 16 neurons, respectively. The input layer accepts two features, and the output layer produces three logits, one for each class. I used ReLU activation functions after each hidden layer to allow the model to learn nonlinear relationships. I chose a relatively small network because the dataset has only two input features, and I wanted to keep the model simple and computationally efficient.

 **Hyperparameters** 
 I chose Adam as the optimiser because it automatically adjusts the learning rate for individual parameters. I started with a learning rate of 0.01 to allow the model to learn relatively quickly. I chose 300 epochs to give the model enough opportunities to learn the underlying patterns. I also used CrossEntropyLoss because this is a multiclass classification problem.

 **What didn't work** 
I experimented with reducing the number of epochs from 300 to 10. The model achieved a lower test accuracy and had a higher training loss. This helped me understand that the model needs enough training iterations to adjust its weights and learn the patterns in the dataset. Training for too few epochs can lead to underfitting.