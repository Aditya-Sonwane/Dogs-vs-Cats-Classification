"""Image loading shared by training and the app (PIL + numpy only, so the app stays light)."""
import numpy as np
from PIL import Image, ImageOps

from .config import IMG_SIZE


def load_image(source, size: int = IMG_SIZE) -> np.ndarray:
    """Read an image path / file object and return a (size, size, 3) uint8 RGB array.

    Honours the camera's rotation flag (EXIF) and converts any mode (RGBA, grayscale, CMYK) to RGB.
    """
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)
