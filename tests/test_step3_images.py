from pathlib import Path

from code.image_checks import is_valid_image_file, load_and_validate_images, resolve_image_path


class TestResolveImagePath:
    def test_resolves_relative_to_dataset_root(self):
        resolved = resolve_image_path("images/test/case_001/img_1.jpg", "dataset")
        assert resolved == Path("dataset/images/test/case_001/img_1.jpg")

    def test_absolute_path_preserved(self, tmp_path):
        absolute = tmp_path / "img_1.jpg"
        assert resolve_image_path(str(absolute), "dataset") == absolute


class TestIsValidImageFile:
    def test_valid_image(self, valid_image):
        assert is_valid_image_file(valid_image) is True

    def test_missing_file(self, tmp_path):
        assert is_valid_image_file(tmp_path / "missing.jpg") is False

    def test_corrupt_file(self, corrupt_image):
        assert is_valid_image_file(corrupt_image) is False


class TestLoadAndValidateImages:
    def test_returns_two_tuple(self, valid_image):
        result = load_and_validate_images(str(valid_image), "/")
        assert isinstance(result, tuple)
        assert len(result) == 2
        valid_images, invalid_paths = result
        assert isinstance(valid_images, list)
        assert isinstance(invalid_paths, list)

    def test_image_id_is_filename_stem(self, tmp_path, make_image):
        path = make_image(tmp_path / "img_1.jpg")
        valid_images, invalid_paths = load_and_validate_images(str(path), "/")
        assert invalid_paths == []
        assert valid_images[0]["image_id"] == "img_1"

    def test_image_id_uses_stem_for_multi_dot_name(self, tmp_path, make_image):
        path = make_image(tmp_path / "img.final.jpg")
        valid_images, _ = load_and_validate_images(str(path), "/")
        assert valid_images[0]["image_id"] == "img.final"

    def test_relative_paths_resolve_against_dataset_root(self, tmp_path, make_image):
        make_image(tmp_path / "images" / "test" / "case_001" / "img_1.jpg")
        valid_images, invalid_paths = load_and_validate_images(
            "images/test/case_001/img_1.jpg", tmp_path
        )
        assert invalid_paths == []
        assert valid_images[0]["image_id"] == "img_1"
        assert valid_images[0]["source_path"] == "images/test/case_001/img_1.jpg"

    def test_absolute_paths_work(self, valid_image):
        valid_images, invalid_paths = load_and_validate_images(str(valid_image), "/unused")
        assert invalid_paths == []
        assert valid_images[0]["path"] == str(valid_image)

    def test_missing_file_is_invalid(self, tmp_path):
        valid_images, invalid_paths = load_and_validate_images(
            "images/test/case_001/missing.jpg", tmp_path
        )
        assert valid_images == []
        assert invalid_paths == ["images/test/case_001/missing.jpg"]

    def test_corrupt_file_is_invalid(self, corrupt_image):
        valid_images, invalid_paths = load_and_validate_images(str(corrupt_image), "/")
        assert valid_images == []
        assert invalid_paths == [str(corrupt_image)]

    def test_text_renamed_to_image_is_invalid(self, tmp_path):
        fake = tmp_path / "looks_like_image.jpg"
        fake.write_text("hello", encoding="utf-8")
        valid_images, invalid_paths = load_and_validate_images(str(fake), "/")
        assert valid_images == []
        assert invalid_paths == [str(fake)]

    def test_zero_byte_file_is_invalid(self, zero_byte_image):
        valid_images, invalid_paths = load_and_validate_images(str(zero_byte_image), "/")
        assert valid_images == []
        assert invalid_paths == [str(zero_byte_image)]

    def test_valid_image_block_has_expected_keys(self, valid_image):
        valid_images, _ = load_and_validate_images(str(valid_image), "/")
        block = valid_images[0]
        assert block["image_id"] == "img_1"
        assert block["path"] == str(valid_image)
        assert block["source_path"] == str(valid_image)
        # Current implementation stores metadata only (no data URL / resize).
        assert "data_url" not in block

    def test_partial_validity(self, tmp_path, make_image, corrupt_image):
        good = make_image(tmp_path / "good.jpg")
        raw = f"{good};{corrupt_image};{tmp_path / 'missing.jpg'}"
        valid_images, invalid_paths = load_and_validate_images(raw, "/")
        assert [img["image_id"] for img in valid_images] == ["good"]
        assert invalid_paths == [str(corrupt_image), str(tmp_path / "missing.jpg")]

    def test_all_invalid(self, tmp_path, corrupt_image):
        missing = str(tmp_path / "missing.jpg")
        valid_images, invalid_paths = load_and_validate_images(
            f"{corrupt_image};{missing}", "/"
        )
        assert valid_images == []
        assert invalid_paths == [str(corrupt_image), missing]

    def test_empty_string_returns_empty_no_crash(self):
        assert load_and_validate_images("", "dataset") == ([], [])

    def test_none_returns_empty_no_crash(self):
        assert load_and_validate_images(None, "dataset") == ([], [])

    def test_semicolon_only_returns_empty_no_crash(self):
        assert load_and_validate_images(" ; ; ", "dataset") == ([], [])
