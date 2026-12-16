import sys
from pathlib import Path

import pytest
from PIL import Image

# Allow `from code...` imports when running pytest from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_image(path: Path, size=(32, 24), color=(200, 100, 50), fmt="JPEG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color=color)
    image.save(path, format=fmt)
    return path


@pytest.fixture
def make_image():
    return _make_image


@pytest.fixture
def valid_image(tmp_path):
    return _make_image(tmp_path / "img_1.jpg")


@pytest.fixture
def valid_png(tmp_path):
    return _make_image(tmp_path / "img_2.png", fmt="PNG")


@pytest.fixture
def corrupt_image(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"this is not an image")
    return path


@pytest.fixture
def zero_byte_image(tmp_path):
    path = tmp_path / "empty.jpg"
    path.write_bytes(b"")
    return path
