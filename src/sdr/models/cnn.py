
"""CNN classifier with ambiguity-aware shape recognition."""

import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..config import CLASSES, SEED


class DrawingCNN(nn.Module):
    def __init__(self):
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

        self.classifier = nn.Linear(64, len(CLASSES))

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class CNNClassifier:
    name = "cnn"

    def __init__(
        self,
        augmentation=False,
        epochs=15,
        batch_size=64,
        lr=0.001,
        seed=SEED,
        patience=3
    ):
        self.augmentation = augmentation
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.patience = patience

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.device = torch.device("cpu")
        self.model = DrawingCNN().to(self.device)

    def _prepare_images(self, X):
        X = np.asarray(X)

        if X.ndim == 3:
            X = X[:, None, :, :]

        if X.ndim != 4 or X.shape[1:] != (1, 28, 28):
            raise ValueError("Expected images with shape [N,28,28]")

        X = torch.as_tensor(X, dtype=torch.float32)
        return X / 255.0

    def _augment(self, X):
        batch_size = X.shape[0]

        angles = (
            torch.rand(batch_size) * 30.0 - 15.0
        ) * (np.pi / 180.0)

        translations = torch.rand(batch_size, 2) * 0.15 - 0.075

        theta = torch.zeros(batch_size, 2, 3)

        theta[:, 0, 0] = torch.cos(angles)
        theta[:, 0, 1] = -torch.sin(angles)
        theta[:, 1, 0] = torch.sin(angles)
        theta[:, 1, 1] = torch.cos(angles)

        theta[:, :, 2] = translations

        grid = F.affine_grid(
            theta, X.size(), align_corners=False
        )

        return F.grid_sample(
            X,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False
        )

    def fit(self, X, y, X_val, y_val):
        torch.manual_seed(self.seed)

        X_train = self._prepare_images(X)
        y_train = torch.as_tensor(y, dtype=torch.long)

        X_validation = self._prepare_images(X_val)
        y_validation = torch.as_tensor(y_val, dtype=torch.long)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr
        )

        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(self.epochs):
            self.model.train()

            indices = torch.randperm(len(X_train))

            for start in range(0, len(indices), self.batch_size):
                batch_indices = indices[start:start + self.batch_size]

                xb = X_train[batch_indices]
                yb = y_train[batch_indices]

                if self.augmentation:
                    xb = self._augment(xb)

                optimizer.zero_grad()

                logits = self.model(xb)
                loss = F.cross_entropy(logits, yb)

                loss.backward()
                optimizer.step()

            self.model.eval()

            with torch.no_grad():
                validation_logits = self.model(X_validation)
                validation_loss = F.cross_entropy(
                    validation_logits, y_validation
                ).item()

            print(
                f"Epoch {epoch + 1}/{self.epochs} "
                f"- validation loss: {validation_loss:.4f}"
            )

            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.patience:
                print("Early stopping.")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self

    def predict_proba(self, X):
        self.model.eval()
        X = self._prepare_images(X)

        outputs = []

        with torch.no_grad():
            for start in range(0, len(X), self.batch_size):
                xb = X[start:start + self.batch_size]
                logits = self.model(xb)
                probabilities = torch.softmax(logits, dim=1)
                outputs.append(probabilities.numpy())

        if not outputs:
            return np.empty((0, len(CLASSES)), dtype=np.float32)

        return np.concatenate(outputs).astype(np.float32)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)

    def _is_valid_drawing(self, image, min_ink_ratio=0.015):
        """Reject blank or extremely sparse drawings."""
        image = np.asarray(image)

        if image.ndim == 3:
            image = image[0]

        ink_ratio = np.count_nonzero(image > 20) / image.size

        return ink_ratio >= min_ink_ratio

    def predict_with_alternatives(
        self,
        X,
        confidence_threshold=0.60,
        margin_threshold=0.15,
        min_second_confidence=0.20
    ):
        """
        Return a clear prediction, two alternatives,
        or a redraw request for an invalid drawing.
        """
        X = np.asarray(X)

        if X.ndim == 4:
            quality_images = X[:, 0]
        else:
            quality_images = X

        probabilities = self.predict_proba(X)
        results = []

        for image, probs in zip(quality_images, probabilities):

            # First check whether the drawing contains enough ink.
            if not self._is_valid_drawing(image):
                results.append({
                    "status": "unclear",
                    "message": "Drawing unclear. Please redraw your shape."
                })
                continue

            ranked = np.argsort(probs)[::-1]

            first = int(ranked[0])
            second = int(ranked[1])

            first_confidence = float(probs[first])
            second_confidence = float(probs[second])

            margin = first_confidence - second_confidence

            # Only offer two choices if both predictions
            # have meaningful confidence and are close.
            if (
                first_confidence < confidence_threshold
                and second_confidence >= min_second_confidence
                and margin < margin_threshold
            ):
                results.append({
                    "status": "ambiguous",
                    "message": "Which shape is closest to your drawing?",
                    "options": [
                        {
                            "shape": CLASSES[first],
                            "confidence": first_confidence
                        },
                        {
                            "shape": CLASSES[second],
                            "confidence": second_confidence
                        }
                    ]
                })

            elif first_confidence >= confidence_threshold:
                results.append({
                    "status": "recognized",
                    "prediction": CLASSES[first],
                    "confidence": first_confidence
                })

            else:
                results.append({
                    "status": "unclear",
                    "message": "Drawing unclear. Please redraw your shape."
                })

        return results

    def config(self):
        return {
            "augmentation": self.augmentation,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.lr,
            "seed": self.seed,
            "patience": self.patience
        }
