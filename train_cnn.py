#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Title: CNN for CIFAR-10 Classification with Visualization
Author: Khaled
Date: May 16, 2025
Description: This script trains a Convolutional Neural Network (CNN) on the CIFAR-10 dataset
using PyTorch and visualizes predictions on test images. The code leverages GPU acceleration
if available and saves the visualization as an image file.
GitHub Repository: [Insert your GitHub repo URL here after uploading]
License: MIT
"""

# Standard library imports
import os

# Third-party library imports
import matplotlib.pyplot as plt
import torch
import torchvision
from torch.utils.data import DataLoader
from torch import nn, optim
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# CIFAR-10 classes
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Data Transformation
TRANSFORM = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Data Loading
def load_cifar10_data(root="data"):
    """
    Load and prepare the CIFAR-10 dataset for training and testing.

    Args:
        root (str): Directory to store the dataset (default: "data").

    Returns:
        tuple: Training dataset and test dataset objects.
    """
    train_dataset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=TRANSFORM
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=root, train=False, download=True, transform=TRANSFORM
    )
    return train_dataset, test_dataset

TRAIN_DATA, TEST_DATA = load_cifar10_data()

# CNN Model Definition
class CNN(nn.Module):
    """
    Convolutional Neural Network (CNN) for CIFAR-10 classification.

    Attributes:
        cnn (nn.Sequential): Sequential container for convolutional and linear layers.
    """
    def __init__(self):
        super(CNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(in_features=32 * 8 * 8, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=10)
        )

    def forward(self, imgs):
        """
        Forward pass of the CNN.

        Args:
            imgs (torch.Tensor): Input images of shape (batch_size, 3, 32, 32).

        Returns:
            torch.Tensor: Output scores of shape (batch_size, 10).
        """
        return self.cnn(imgs)

    def predict(self, imgs):
        """
        Predict class indices for input images.

        Args:
            imgs (torch.Tensor): Input images of shape (batch_size, 3, 32, 32).

        Returns:
            torch.Tensor: Predicted class indices of shape (batch_size).
        """
        return torch.argmax(self.forward(imgs), dim=1)

# Hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 128
EPOCHS = 10

# Loss Function
def cross_entropy_loss_stable(predictions, labels):
    """
    Compute the numerically stable cross-entropy loss.

    Args:
        predictions (torch.Tensor): Model predictions of shape (batch_size, 10).
        labels (torch.Tensor): True class indices of shape (batch_size).

    Returns:
        torch.Tensor: Average loss value of shape (1).
    """
    max_z = torch.max(predictions, dim=1, keepdim=True).values
    exp_z = torch.exp(predictions - max_z)
    log_sum_exp = torch.log(torch.sum(exp_z, dim=1, keepdim=True))
    loss = log_sum_exp - predictions[range(len(labels)), labels] + max_z
    return torch.mean(loss)

# Data Loaders
TRAIN_LOADER = DataLoader(TRAIN_DATA, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, persistent_workers=False)
TEST_LOADER = DataLoader(TEST_DATA, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, persistent_workers=False)

# Training Step
def training_step(model, images, labels, optimizer):
    """
    Perform a single training step.

    Args:
        model (nn.Module): Neural network model.
        images (torch.Tensor): Input batch of images.
        labels (torch.Tensor): Corresponding labels.
        optimizer (torch.optim.Optimizer): Optimizer for weight updates.

    Returns:
        torch.Tensor: Detached loss value for the batch.
    """
    images, labels = images.to(DEVICE), labels.to(DEVICE)
    outputs = model(images)
    loss = cross_entropy_loss_stable(outputs, labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.detach()

# Training Loop
def train_network(model, training_step, train_loader, test_loader, optimizer, epochs, model_path="cnn_model.pth"):
    """
    Train the neural network for a specified number of epochs and save the model.

    Args:
        model (nn.Module): Neural network model.
        training_step (callable): Training step function.
        train_loader (DataLoader): Training data loader.
        test_loader (DataLoader): Test data loader.
        optimizer (torch.optim.Optimizer): Optimizer.
        epochs (int): Number of training epochs.
        model_path (str): Path to save the trained model.
    """
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            loss = training_step(model, images, labels, optimizer)
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.4f}")
    # Save the model
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

# Visualize Predictions
def visualize_predictions(model, test_loader, device, classes, num_images=10):
    """
    Visualize predictions on CIFAR-10 test images.

    Args:
        model (nn.Module): Trained CNN model.
        test_loader (DataLoader): Test data loader.
        device (torch.device): Device to run the model on.
        classes (list): List of class names.
        num_images (int): Number of images to visualize (default: 10).
    """
    model.eval()
    images, labels = next(iter(test_loader))  # Get a batch of test images
    images, labels = images[:num_images].to(device), labels[:num_images].to(device)

    with torch.no_grad():
        predictions = model.predict(images)

    # Denormalize images for visualization
    images = images.cpu().numpy()  # Move to CPU and convert to numpy
    images = (images * 0.5 + 0.5)  # Undo normalization: [-1, 1] -> [0, 1]
    images = np.transpose(images, (0, 2, 3, 1))  # Reshape: (batch, 3, 32, 32) -> (batch, 32, 32, 3)

    # Create a grid of images
    plt.figure(figsize=(15, 5))
    for idx in range(num_images):
        plt.subplot(2, 5, idx + 1)
        plt.imshow(images[idx])
        true_label = classes[labels[idx].item()]
        pred_label = classes[predictions[idx].item()]
        plt.title(f"True: {true_label}\nPred: {pred_label}", fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("cifar10_predictions.png")
    print("Visualization saved to cifar10_predictions.png")
    plt.show()

# Main Execution
if __name__ == "__main__":
    # Initialize Model and Optimizer
    MODEL = CNN().to(DEVICE)
    OPTIMIZER = optim.Adam(MODEL.parameters(), lr=LEARNING_RATE)
    
    # Train the Model (or load a pre-trained model)
    MODEL_PATH = "cnn_model.pth"
    if not os.path.exists(MODEL_PATH):
        print("Training the model...")
        train_network(MODEL, training_step, TRAIN_LOADER, TEST_LOADER, OPTIMIZER, EPOCHS, model_path=MODEL_PATH)
    else:
        print(f"Loading pre-trained model from {MODEL_PATH}")
        MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    # Visualize Predictions on CIFAR-10 Test Images
    visualize_predictions(MODEL, TEST_LOADER, DEVICE, CLASSES, num_images=10)