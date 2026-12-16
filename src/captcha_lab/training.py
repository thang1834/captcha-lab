"""Training pipelines for your own labelled/synthetic captcha data.

Pure-Python parts (charset, CTC decoding, synthetic text rendering, dataset
manifests, YOLO label conversion) have no heavy dependencies and are unit
tested. The CRNN trainer needs ``captcha-lab[train]`` (torch) and is
experimental: validate on a held-out split before trusting any checkpoint.
Datasets you generate or label yourself stay outside this repo.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_CHARSET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(slots=True)
class Charset:
    characters: str = DEFAULT_CHARSET

    def encode(self, text: str) -> list[int]:
        index = {c: i + 1 for i, c in enumerate(self.characters)}  # 0 = CTC blank
        return [index[c] for c in text if c in index]

    def decode_ctc(self, indices: list[int]) -> str:
        out: list[str] = []
        previous = 0
        for idx in indices:
            if idx != 0 and idx != previous and 1 <= idx <= len(self.characters):
                out.append(self.characters[idx - 1])
            previous = idx
        return "".join(out)


def load_manifest(path: str | Path) -> list[tuple[Path, str]]:
    """Read a ``image,text`` CSV manifest (paths relative to the CSV)."""
    manifest = Path(path)
    rows: list[tuple[Path, str]] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append((manifest.parent / row["image"], row["text"]))
    return rows


def synthetic_text_image(
    text: str, rng: random.Random, *, width: int = 160, height: int = 48
) -> Image.Image:
    """Render one synthetic text-captcha image (your data, your generator)."""
    image = Image.new("RGB", (width, height), (rng.randint(220, 255),) * 3)
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(2, 5)):  # interference lines
        draw.line(
            [rng.randint(0, width), rng.randint(0, height),
             rng.randint(0, width), rng.randint(0, height)],
            fill=tuple(rng.randint(120, 220) for _ in range(3)),
            width=1,
        )
    try:
        font = ImageFont.load_default(size=rng.choice([26, 30, 34]))
    except TypeError:  # older Pillow without size argument
        font = ImageFont.load_default()
    x = rng.randint(6, 18)
    for char in text:
        y = rng.randint(4, max(5, height - 38))
        draw.text((x, y), char, fill=tuple(rng.randint(0, 90) for _ in range(3)), font=font)
        x += rng.randint(16, 24)
    return image


def generate_synthetic_dataset(
    output_dir: str | Path,
    count: int,
    *,
    seed: int = 42,
    charset: str = DEFAULT_CHARSET,
    length: int = 5,
) -> Path:
    """Write ``count`` synthetic images + ``manifest.csv``; return its path."""
    rng = random.Random(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "text"])
        for i in range(count):
            text = "".join(rng.choice(charset) for _ in range(length))
            name = f"{i:06d}.png"
            synthetic_text_image(text, rng).save(out / name)
            writer.writerow([name, text])
    return manifest


def yolo_label(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    class_id: int = 0,
) -> str:
    """Convert an xyxy pixel box to a YOLO label line."""
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2) / image_width
    cy = ((y1 + y2) / 2) / image_height
    w = (x2 - x1) / image_width
    h = (y2 - y1) / image_height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def yolo_dataset_yaml(root: str, class_names: list[str]) -> str:
    names = ", ".join(class_names)
    return f"path: {root}\ntrain: images/train\nval: images/val\nnames: [{names}]\n"


def trocr_finetune_config(base_model: str, manifest: str, output_dir: str) -> dict:
    """Config for a TrOCR fine-tune run (executed by your training job)."""
    return {
        "base_model": base_model,
        "manifest": manifest,
        "output_dir": output_dir,
        "task": "image-to-text",
        "metric": "exact_match + CER on a held-out split",
        "notes": "Check base model + dataset licenses; keep a real held-out set.",
    }


def train_crnn(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 20,
    charset: Charset | None = None,
    seed: int = 42,
) -> Path:
    """Train a small CRNN-CTC text recogniser on a manifest. Needs torch.

    Experimental and CPU-slow; use a GPU machine for real datasets. Returns
    the checkpoint path (``model.pt`` + ``charset.json`` beside it).
    """
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "torch not installed: pip install 'captcha-lab[train]'"
        ) from exc

    charset = charset or Charset()
    rows = load_manifest(manifest_path)
    if not rows:
        raise ValueError("manifest is empty")
    torch.manual_seed(seed)

    class CaptchaDataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, i: int):
            path, text = rows[i]
            image = Image.open(path).convert("L").resize((128, 32))
            pixels = torch.tensor(list(image.getdata()), dtype=torch.float32)
            pixels = (pixels / 255.0).view(1, 32, 128)
            return pixels, torch.tensor(charset.encode(text), dtype=torch.long)

    def collate(batch):
        images = torch.stack([item[0] for item in batch])
        targets = torch.cat([item[1] for item in batch])
        lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
        return images, targets, lengths

    class CRNN(nn.Module):
        def __init__(self, num_classes: int):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
                nn.MaxPool2d((2, 1), (2, 1)),
            )
            self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(512, num_classes)

        def forward(self, x):
            features = self.cnn(x)  # (B, 256, 4, 32)
            features = features.mean(dim=2).permute(0, 2, 1)  # (B, 32, 256)
            sequence, _ = self.rnn(features)
            return self.fc(sequence).log_softmax(dim=2)  # (B, T, C)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CRNN(len(charset.characters) + 1).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = DataLoader(CaptchaDataset(), batch_size=32, shuffle=True, collate_fn=collate)
    for _epoch in range(epochs):
        model.train()
        for images, targets, lengths in loader:
            images, targets = images.to(device), targets.to(device)
            log_probs = model(images).permute(1, 0, 2)  # (T, B, C)
            input_lengths = torch.full(
                (images.size(0),), log_probs.size(0), dtype=torch.long
            )
            loss = loss_fn(log_probs, targets, input_lengths, lengths)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    (out / "charset.json").write_text(
        json.dumps({"characters": charset.characters}), encoding="utf-8"
    )
    return checkpoint
