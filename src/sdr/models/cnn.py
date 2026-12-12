
"""CNN classifier (owner: Tasneem)."""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

from ..config import CLASSES, SEED


class DrawingCNN(nn.Module):
    """Small CNN for 28x28 drawing classification."""

    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class CNNClassifier:
    """CNN classifier following the shared model interface."""

    name = "cnn"

    def __init__(
        self,
        augmentation=True,
        epochs=15,
        batch_size=64,
        learning_rate=0.001,
        seed=SEED
    ):
        self.augmentation = augmentation
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed

        self.device = torch.device("cpu")
        self.model = DrawingCNN(len(CLASSES)).to(self.device)

        self.history = {"train_loss": [], "val_loss": []}

    def _prepare_images(self, X):
        X = np.asarray(X)

        if X.ndim == 3:
            X = X[:, None, :, :]
        elif X.ndim != 4 or X.shape[1] != 1:
            raise ValueError("Expected images with shape [N, 28, 28] or [N, 1, 28, 28]")

        if X.shape[2:] != (28, 28):
            raise ValueError("CNN expects 28x28 images")

        return torch.from_numpy(
            X.astype(np.float32) / 255.0
        )

    def _augment(self, images):
        """Apply random small rotations and translations to training images."""

        batch_size = images.size(0)

        angles = (
            torch.rand(batch_size) * 30.0 - 15.0
        ) * np.pi / 180.0

        translations = (
            torch.rand(batch_size, 2) - 0.5
        ) * 0.15

        theta = torch.zeros(batch_size, 2, 3)

        theta[:, 0, 0] = torch.cos(angles)
        theta[:, 0, 1] = -torch.sin(angles)
        theta[:, 1, 0] = torch.sin(angles)
        theta[:, 1, 1] = torch.cos(angles)

        theta[:, :, 2] = translations

        grid = F.affine_grid(
            theta,
            images.size(),
            align_corners=False
        )

        return F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False
        )

    def fit(self, X, y, X_val=None, y_val=None):
        """Train the CNN. Validation data is optional."""

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_tensor = self._prepare_images(X)
        y_tensor = torch.as_tensor(y, dtype=torch.long)

        if len(X_tensor) != len(y_tensor):
            raise ValueError("Images and labels must have the same length")

        if len(y_tensor) == 0:
            raise ValueError("Training data cannot be empty")

        if torch.any(y_tensor < 0) or torch.any(y_tensor >= len(CLASSES)):
            raise ValueError("Labels must be class indices from 0 to 9")

        dataset = TensorDataset(X_tensor, y_tensor)

        generator = torch.Generator().manual_seed(self.seed)

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator
        )

        if X_val is not None:
            if y_val is None:
                raise ValueError("y_val is required when X_val is provided")

            val_images = self._prepare_images(X_val)
            val_labels = torch.as_tensor(y_val, dtype=torch.long)

            if len(val_images) != len(val_labels):
                raise ValueError("Validation images and labels must match")

            if len(val_labels) == 0:
                raise ValueError("Validation data cannot be empty")
        else:
            val_images = val_labels = None

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        best_loss = float("inf")
        best_weights = None
        patience = 3
        epochs_without_improvement = 0

        for epoch in range(self.epochs):

            self.model.train()
            total_loss = 0.0

            for images, labels in loader:

                if self.augmentation:
                    images = self._augment(images)

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(labels)

            train_loss = total_loss / len(dataset)
            self.history["train_loss"].append(train_loss)

            if val_images is not None:
                self.model.eval()

                with torch.no_grad():
                    val_outputs = self.model(val_images)
                    val_loss = criterion(
                        val_outputs, val_labels
                    ).item()

                self.history["val_loss"].append(val_loss)

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_weights = copy.deepcopy(
                        self.model.state_dict()
                    )
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= patience:
                    break

            print(
                f"Epoch {epoch + 1}/{self.epochs} "
                f"- loss: {train_loss:.4f}"
            )

        if best_weights is not None:
            self.model.load_state_dict(best_weights)

        return self

    def predict_proba(self, X):
        """Return probabilities with shape [N, 10]."""

        images = self._prepare_images(X)

        if len(images) == 0:
            return np.empty((0, len(CLASSES)), dtype=np.float32)

        self.model.eval()

        with torch.no_grad():
            logits = self.model(images)
            probabilities = torch.softmax(logits, dim=1)

        return probabilities.numpy().astype(np.float32)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)

    def config(self):
        return {
            "augmentation": self.augmentation,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
            "architecture": "3-layer CNN",
            "device": "cpu"
        }
