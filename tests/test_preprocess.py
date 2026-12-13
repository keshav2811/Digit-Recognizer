import numpy as np
import pytest
from PIL import Image, ImageDraw

from preprocess import preprocess_image


def _digit_image(size=(200, 160), ink=0, paper=255, box=(40, 30, 90, 130)):
    """A thick vertical bar ('1'-like stroke) drawn off-centre."""
    img = Image.new("L", size, paper)
    ImageDraw.Draw(img).rectangle(box, fill=ink)
    return img


def _centre_of_mass(arr):
    total = arr.sum()
    cy = (arr.sum(axis=1) * np.arange(arr.shape[0])).sum() / total
    cx = (arr.sum(axis=0) * np.arange(arr.shape[1])).sum() / total
    return cy, cx


def test_output_shape_and_range():
    out = preprocess_image(_digit_image())
    assert out.shape == (1, 28, 28, 1)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.parametrize("ink,paper", [(0, 255), (255, 0)])
def test_digit_is_white_on_black_either_way(ink, paper):
    """Dark-on-light AND light-on-dark uploads must both become MNIST style."""
    arr = preprocess_image(_digit_image(ink=ink, paper=paper))[0, :, :, 0]
    assert arr[0, 0] == 0.0                 # background black
    assert arr.max() > 0.5                  # digit bright


def test_digit_is_scaled_and_centred():
    arr = preprocess_image(_digit_image())[0, :, :, 0]
    ys, xs = np.nonzero(arr > 0.1)
    assert max(np.ptp(ys), np.ptp(xs)) + 1 <= 21   # fits the 20 px MNIST box
    cy, cx = _centre_of_mass(arr)
    assert abs(cy - 14) <= 1.5 and abs(cx - 14) <= 1.5


def test_blank_image_gives_zeros():
    assert preprocess_image(Image.new("L", (50, 50), 255)).sum() == 0


def test_rgb_input_is_accepted():
    out = preprocess_image(_digit_image().convert("RGB"))
    assert out.shape == (1, 28, 28, 1)
