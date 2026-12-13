"""Turn an arbitrary uploaded digit image into an MNIST-style 28x28 input.

MNIST digits are white on black, scaled to fit a 20x20 box and centred by
centre of mass inside a 28x28 frame. A raw photo or screenshot that is simply
resized to 28x28 looks nothing like that, which is the main reason a ~99%
MNIST model mispredicts real uploads.
"""

import numpy as np
from PIL import Image


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Return a (1, 28, 28, 1) float32 array in [0, 1]."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)

    # 1) Invert only if the background is light (black ink on white paper).
    #    Always inverting broke MNIST-style images such as the bundled samples.
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if border.mean() > 127:
        gray = 255.0 - gray

    # 2) Suppress background noise / paper texture.
    gray[gray < 0.25 * gray.max()] = 0

    # 3) Crop to the digit's bounding box.
    ys, xs = np.nonzero(gray)
    if len(xs) == 0:
        return np.zeros((1, 28, 28, 1), dtype=np.float32)
    digit = gray[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]

    # 4) Scale the longer side to 20 px, keeping the aspect ratio.
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = np.asarray(
        Image.fromarray(digit.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS),
        dtype=np.float32,
    )

    # 5) Paste into a 28x28 canvas so the centre of mass sits in the middle.
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top: top + new_h, left: left + new_w] = digit
    total = canvas.sum()
    if total > 0:
        cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
        cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
        canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))

    return (canvas / 255.0).reshape(1, 28, 28, 1).astype(np.float32)
