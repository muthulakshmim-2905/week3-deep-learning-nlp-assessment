# WEEK 3 ASSESSMENT
# TASK 1: NEURAL NETWORK FUNDAMENTALS

import numpy as np
import matplotlib.pyplot as plt
import torch


# 1. ACTIVATION FUNCTIONS

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


# 2. LOSS FUNCTIONS

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )


# TEST ACTIVATION AND LOSS FUNCTIONS

print("ACTIVATION FUNCTIONS")

print("ReLU:", relu(np.array([-2, 0, 3])))
print("Sigmoid:", sigmoid(np.array([0, 1, 2])))
print("Softmax:", softmax(np.array([2.0, 1.0, 0.1])))


# 3. XOR DATASET

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# 4. BUILD AND TRAIN NEURAL NETWORK

def train_xor(learning_rate, epochs=5000):

    np.random.seed(0)

    # Initialize weights and biases

    W1 = np.random.randn(2, 4) * 1.0
    b1 = np.ones((1, 4)) * 0.1

    W2 = np.random.randn(4, 1) * 1.0
    b2 = np.zeros((1, 1))

    loss_history = []

    for epoch in range(epochs):

        # Forward propagation

        Z1 = np.dot(X, W1) + b1
        A1 = relu(Z1)

        Z2 = np.dot(A1, W2) + b2
        A2 = sigmoid(Z2)

        # Calculate loss

        loss = cross_entropy(y, A2)

        if not np.isfinite(loss):
            break

        loss_history.append(loss)

        # Backpropagation

        dZ2 = A2 - y

        dW2 = np.dot(A1.T, dZ2) / len(X)
        db2 = np.mean(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, W2.T)
        dZ1 = dA1 * (Z1 > 0)

        dW1 = np.dot(X.T, dZ1) / len(X)
        db1 = np.mean(dZ1, axis=0, keepdims=True)

        # Update weights

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    # Final predictions

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    predictions = sigmoid(Z2)

    return predictions, loss_history


# Train XOR network with learning rate 0.5

predictions, losses = train_xor(0.5)

print("\nXOR PREDICTIONS")
print(np.round(predictions, 2))


# 5. MANUAL GRADIENT CALCULATION

w = 1
x = 2
b = 0
t = 10

gradient_w = 2 * (w * x + b - t) * x
gradient_b = 2 * (w * x + b - t)

print("\nMANUAL GRADIENT")

print("Gradient w:", gradient_w)
print("Gradient b:", gradient_b)


# 6. PYTORCH AUTOGRAD

w_t = torch.tensor(1.0, requires_grad=True)
b_t = torch.tensor(0.0, requires_grad=True)

loss = (w_t * 2 + b_t - 10) ** 2

loss.backward()

print("\nPYTORCH AUTOGRAD")

print("w.grad:", w_t.grad.item())
print("b.grad:", b_t.grad.item())


# 7. LEARNING RATE COMPARISON

pred_001, loss_001 = train_xor(0.01)
pred_05, loss_05 = train_xor(0.5)
pred_5, loss_5 = train_xor(5.0)

print("\nLEARNING RATE COMPARISON")

print("LR 0.01 Final Loss:", loss_001[-1])
print("LR 0.5 Final Loss:", loss_05[-1])
print("LR 5 Final Loss:", loss_5[-1])


# 8. LOSS CURVE VISUALIZATION

plt.figure(figsize=(10, 6))

plt.plot(loss_001, label="Learning Rate 0.01")
plt.plot(loss_05, label="Learning Rate 0.5")
plt.plot(loss_5, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.title("XOR Neural Network Loss Comparison")

plt.legend()
plt.grid(True)

import os
plt.savefig(os.path.join(os.path.dirname(__file__), "task1_loss_curve.png"))

plt.show()


# 9. REGULARIZATION CONCEPTS

print("\nREGULARIZATION CONCEPTS")

print("""
DROPOUT:
Dropout randomly disables some neurons during training.
It helps prevent overfitting.

BATCH NORMALIZATION:
BatchNorm normalizes inputs between network layers.
It stabilizes and speeds up training.

EARLY STOPPING:
Early stopping monitors validation performance.
It stops training when validation performance stops improving.
""")


# 10. TASK COMPLETION

print("\nTASK 1 EXECUTION COMPLETED!")