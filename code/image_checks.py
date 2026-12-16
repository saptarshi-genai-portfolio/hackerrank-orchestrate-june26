"""Step 3: load and validate claim images.

This module only checks that image files exist and are readable. It does not
inspect image content; later steps decide whether the evidence supports a claim.
"""

from pathlib import Path

from PIL import Image, UnidentifiedImageError


def resolve_image_path(raw_path, dataset_root="dataset"):
    """Resolve a CSV image path against the dataset root."""
    return Path(dataset_root) / str(raw_path).strip()


def is_valid_image_file(path):
    """Return True when ``path`` is a readable image file."""
    path = Path(path)
    if not path.is_file():
        return False

    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def load_and_validate_images(image_paths, dataset_root="dataset"):
    """Validate semicolon-separated image paths.

    Returns ``(valid_images, invalid_paths)``. Each valid image is stored as a
    small dict for later steps so the image object itself is not kept open.
    """
    if image_paths is None or (isinstance(image_paths, float) and image_paths != image_paths):
        raw_value = ""
    else:
        raw_value = str(image_paths)

    valid_images = []
    invalid_paths = []

    for raw_path in raw_value.split(";"):
        raw_path = raw_path.strip()
        if not raw_path:
            continue

        resolved = resolve_image_path(raw_path, dataset_root)
        if not is_valid_image_file(resolved):
            invalid_paths.append(raw_path)
            continue

        valid_images.append(
            {
                "image_id": Path(raw_path).stem,
                "path": str(resolved),
                "source_path": raw_path,
            }
        )

    return valid_images, invalid_paths
