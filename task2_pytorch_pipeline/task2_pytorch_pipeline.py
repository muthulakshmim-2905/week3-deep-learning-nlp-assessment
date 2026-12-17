# WEEK 3 ASSESSMENT
# TASK 2 - PYTORCH TRAINING PIPELINE

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import copy

# Load Breast Cancer Dataset

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)

# Split Dataset

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

print("Training Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Dataset Loaded Successfully!")
# STEP 3: CREATE CUSTOM DATASET

class CsvDataset(Dataset):

    def __init__(self, features, labels):
        self.features = torch.tensor(
            features, dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels, dtype=torch.float32
        )

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


# Create Training and Validation Datasets

train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)


# Create DataLoaders

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# Verify DataLoader

print("\nDATASET AND DATALOADER")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

for features, labels in train_loader:
    print("Batch features shape:", features.shape)
    print("Batch labels shape:", labels.shape)
    break

print("DataLoader Created Successfully!")
# STEP 4: BUILD MLP NEURAL NETWORK

class MLP(nn.Module):

    def __init__(self, input_size):

        super(MLP, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


# Create Model

model = MLP(input_size=30)

# Count Parameters

total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nMLP MODEL")
print(model)

print("Total Parameters:", total_params)

print("MLP Model Created Successfully!")
# STEP 5: TRAINING LOOP

# Loss Function
criterion = nn.BCEWithLogitsLoss()

# Adam Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training Settings
epochs = 40
patience = 5

best_val_accuracy = 0
best_model_weights = copy.deepcopy(model.state_dict())
counter = 0

train_losses = []

print("\nSTARTING MODEL TRAINING")

for epoch in range(epochs):

    # Training Mode
    model.train()

    running_loss = 0

    for features, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(features)

        labels = labels.view(-1, 1)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    # Validation Mode
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in val_loader:

            outputs = model(features)

            predictions = (outputs >= 0).float()

            labels = labels.view(-1, 1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    val_accuracy = correct / total

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {epoch_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Early Stopping
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        counter = 0

    else:

        counter += 1

    if counter >= patience:

        print("Early Stopping Activated!")

        break


# Load Best Model Weights

model.load_state_dict(best_model_weights)

print("\nTRAINING COMPLETED")

print(
    "Best Validation Accuracy:",
    round(best_val_accuracy, 4)
)
# STEP 6: SAVE AND RELOAD MODEL

import os

# Save model

model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "best_mlp_model.pth"
)

torch.save(model.state_dict(), model_path)

print("\nMODEL SAVED SUCCESSFULLY!")


# Create a new model

new_model = MLP(input_size=30)

# Load saved weights

new_model.load_state_dict(
    torch.load(model_path, map_location="cpu")
)

new_model.eval()

# Evaluate original model

model.eval()

correct_original = 0
total = 0

with torch.no_grad():

    for features, labels in val_loader:

        outputs = model(features)

        predictions = (outputs >= 0).float()

        labels = labels.view(-1, 1)

        correct_original += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)


original_accuracy = correct_original / total


# Evaluate reloaded model

correct_reloaded = 0

with torch.no_grad():

    for features, labels in val_loader:

        outputs = new_model(features)

        predictions = (outputs >= 0).float()

        labels = labels.view(-1, 1)

        correct_reloaded += (
            predictions == labels
        ).sum().item()


reloaded_accuracy = correct_reloaded / total

print("Original Model Accuracy:", original_accuracy)
print("Reloaded Model Accuracy:", reloaded_accuracy)

print(
    "Accuracy Identical:",
    original_accuracy == reloaded_accuracy
)


# Compare with Logistic Regression

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val,
    logistic_predictions
)

print("\nLOGISTIC REGRESSION")

print("Logistic Regression Accuracy:", logistic_accuracy)

print("\nTASK 2 COMPLETED!")