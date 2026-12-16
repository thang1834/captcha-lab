"""Learned router baseline: nearest-centroid classifier over image features.

Train it on labelled images from your own challenge generator/dataset, then
compare it against the rule router in ``router.py`` on a held-out split —
only deploy the classifier if it wins there. It abstains when the two nearest
classes are too close, mirroring the rule router's conservative behaviour.
No weights ship with the repo; a trained model is a small JSON file you own.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .router import RouteDecision
from .slider import ImageLike


def image_features(image: ImageLike) -> np.ndarray:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    width, height = image.size
    gray = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float64) / 255.0
    rgb = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float64) / 255.0
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    features = [
        math.log(max(width, 1) / max(height, 1)),  # aspect
        gray.mean(),
        gray.std(),
        gx.mean(),
        gy.mean(),
        (gx > 0.2).mean(),  # vertical edge density (grid lines, glyphs)
        (gy > 0.2).mean(),
        rgb.std(axis=2).mean(),  # colourfulness
        gray[:16].mean() - gray[16:].mean(),
        gray[:, :16].mean() - gray[:, 16:].mean(),
    ]
    # Edge profiles: grid lines and glyph columns produce periodic peaks,
    # which generalise better than raw pixel layout on random backgrounds.
    gx_profile = np.array([part.mean() for part in np.array_split(gx.mean(axis=0), 8)])
    gy_profile = np.array([part.mean() for part in np.array_split(gy.mean(axis=1), 8)])
    return np.concatenate([features, gx_profile, gy_profile])


class RouterClassifier:
    """Nearest-centroid classifier with margin-based abstention."""

    def __init__(self, centroids: dict[str, list[float]], scale: list[float]):
        self.centroids = {label: np.array(vec) for label, vec in centroids.items()}
        self.scale = np.array(scale)

    @classmethod
    def train(cls, samples: list[tuple[ImageLike, str]]) -> "RouterClassifier":
        if not samples:
            raise ValueError("no training samples")
        by_label: dict[str, list[np.ndarray]] = {}
        for image, label in samples:
            by_label.setdefault(label, []).append(image_features(image))
        if len(by_label) < 2:
            raise ValueError("need at least two classes to train a router")
        all_features = np.stack([f for feats in by_label.values() for f in feats])
        scale = all_features.std(axis=0)
        scale[scale == 0] = 1.0
        centroids = {
            label: np.stack(feats).mean(axis=0).tolist() for label, feats in by_label.items()
        }
        return cls(centroids, scale.tolist())

    def predict(self, image: ImageLike, *, min_margin: float = 0.05) -> RouteDecision:
        features = image_features(image)
        distances = sorted(
            (
                (float(np.linalg.norm((features - centroid) / self.scale)), label)
                for label, centroid in self.centroids.items()
            )
        )
        best_distance, best_label = distances[0]
        second_distance = distances[1][0] if len(distances) > 1 else best_distance + 1.0
        margin = (second_distance - best_distance) / max(second_distance, 1e-9)
        if margin < min_margin:
            return RouteDecision(
                "unknown", margin, f"classifier margin {margin:.3f} below {min_margin}"
            )
        confidence = max(0.0, min(1.0, margin))
        return RouteDecision(best_label, confidence, "nearest-centroid router classifier")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "centroids": {k: v.tolist() for k, v in self.centroids.items()},
                    "scale": self.scale.tolist(),
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "RouterClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["centroids"], data["scale"])
