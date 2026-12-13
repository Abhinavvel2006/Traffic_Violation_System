"""
data.py
Traffic image input and preprocessing module.

Keeps the original project's X concept: each image is represented as an
RGB NumPy array. Supports JPG, JPEG, PNG, and WEBP images.
"""
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image and return an RGB NumPy array (H, W, 3)."""
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Cannot read image: {path}") from exc


def list_images(input_path: str | Path) -> Iterator[Path]:
    """Yield supported image files from a file path or directory."""
    path = Path(input_path)

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format: {path.suffix}. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        yield path
        return

    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    files = sorted(
        item for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise ValueError(f"No supported images found in: {path}")

    yield from files


if __name__ == "__main__":
    # Quick input-module test:
    default_image = Path(__file__).with_name("input") / "Traffic.png"
    if default_image.exists():
        x = load_image(default_image)
        print(f"Image loaded successfully: shape={x.shape}, dtype={x.dtype}")
    else:
        print("Place a traffic image at input/Traffic.png to test data.py.")
