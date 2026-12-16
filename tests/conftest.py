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


@pytest.fixture
def valid_images():
    return [
        {"image_id": "img_1", "data_url": "data:image/jpeg;base64,AAAA"},
    ]


@pytest.fixture
def valid_images_two():
    return [
        {"image_id": "img_1", "data_url": "data:image/jpeg;base64,AAAA"},
        {"image_id": "img_2", "data_url": "data:image/png;base64,BBBB"},
    ]


@pytest.fixture
def applicable_requirements():
    return [
        {
            "requirement_id": "REQ_GENERAL_OBJECT_PART",
            "claim_object": "all",
            "applies_to": "general claim review",
            "minimum_image_evidence": "The claimed object and relevant part should be visible clearly enough.",
        },
        {
            "requirement_id": "REQ_CAR_BODY_PANEL",
            "claim_object": "car",
            "applies_to": "dent or scratch",
            "minimum_image_evidence": "The claimed car panel or bumper should be visible from an angle where damage can be assessed.",
        },
    ]


@pytest.fixture
def user_history():
    return {
        "past_claim_count": 3,
        "rejected_claim": 1,
        "last_90_days_claim_count": 2,
        "history_flags": "none",
    }
