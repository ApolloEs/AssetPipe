"""Your own image as a job's concept: checked, cleaned and stored (decision 0015)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from PIL import Image

from assetpipe import uploads
from assetpipe.uploads import (
    ImageError,
    check_source,
    decode_base64,
    prepare_image,
    save,
)


def encoded(image: Image.Image, fmt: str, **save_args) -> bytes:
    out = io.BytesIO()
    image.save(out, fmt, **save_args)
    return out.getvalue()


def opened(prepared: uploads.PreparedImage) -> Image.Image:
    return Image.open(io.BytesIO(prepared.png))


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_png_and_jpeg_become_png(fmt: str) -> None:
    prepared = prepare_image(encoded(Image.new("RGB", (40, 30), "red"), fmt))
    image = opened(prepared)
    assert image.format == "PNG" and image.size == (40, 30) == (prepared.width, prepared.height)
    assert prepared.png.startswith(b"\x89PNG")  # what the GPU server's _png() accepts


@pytest.mark.parametrize("fmt", ["GIF", "WEBP", "BMP"])
def test_other_formats_are_refused(fmt: str) -> None:
    with pytest.raises(ImageError, match="PNG or a JPEG"):
        prepare_image(encoded(Image.new("RGB", (8, 8)), fmt))


def test_text_is_refused() -> None:
    with pytest.raises(ImageError, match="PNG or a JPEG"):
        prepare_image(b"a ceramic teapot")
    with pytest.raises(ImageError, match="empty"):
        prepare_image(b"")


def test_over_20_mb_is_refused() -> None:
    with pytest.raises(ImageError, match="at most 20 MB"):
        prepare_image(b"\x89PNG" + bytes(uploads.MAX_BYTES))


def test_a_huge_pixel_count_is_refused_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uploads, "MAX_PIXELS", 100 * 100)
    with pytest.raises(ImageError, match="too large"):
        prepare_image(encoded(Image.new("L", (101, 100)), "PNG"))


def test_exif_rotation_is_applied_and_metadata_dropped() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90° clockwise to view
    exif[0x010F] = "PhoneMaker"  # Make
    data = encoded(Image.new("RGB", (60, 20), "blue"), "JPEG", exif=exif.tobytes())
    image = opened(prepare_image(data))
    assert image.size == (20, 60)  # turned upright
    assert not image.getexif() and "exif" not in image.info


def test_large_images_are_scaled_to_2048_on_the_long_side() -> None:
    prepared = prepare_image(encoded(Image.new("RGB", (4096, 1024)), "PNG"))
    assert (prepared.width, prepared.height) == (2048, 512)


def test_alpha_is_kept_and_its_absence_is_not_invented() -> None:
    assert opened(prepare_image(encoded(Image.new("RGBA", (8, 8), (0, 0, 0, 0)), "PNG"))).mode == "RGBA"
    assert opened(prepare_image(encoded(Image.new("RGB", (8, 8)), "PNG"))).mode == "RGB"


def test_the_same_bytes_land_on_the_same_file(tmp_path: Path) -> None:
    data = encoded(Image.new("RGB", (8, 8), "green"), "PNG")
    first = save(prepare_image(data), tmp_path)
    again = save(prepare_image(data), tmp_path)
    assert first == again and first.startswith("uploads/") and first.endswith(".png")
    assert (tmp_path / first).read_bytes().startswith(b"\x89PNG")
    assert [p.name for p in (tmp_path / first).parent.iterdir()] == [Path(first).name]  # no temp files left
    other = save(prepare_image(encoded(Image.new("RGB", (8, 8), "white"), "PNG")), tmp_path)
    assert other != first


def test_base64_and_data_urls_decode() -> None:
    assert decode_base64(base64.b64encode(b"abc").decode()) == b"abc"
    assert decode_base64("data:image/png;base64," + base64.b64encode(b"abc").decode()) == b"abc"
    for bad in ("not base64!", "", None, 3):
        with pytest.raises(ImageError):
            decode_base64(bad)


SOURCE = {"origin": "licensed", "licence": "CC-BY-4.0", "attribution": "A. Painter",
          "url": "https://example.org/teapot", "filename": "C:\\photos\\teapot.jpg"}


def test_a_full_source_is_kept() -> None:
    source, errors = check_source(SOURCE)
    assert errors == []
    assert source == {"origin": "licensed", "licence": "CC-BY-4.0", "attribution": "A. Painter",
                      "url": "https://example.org/teapot", "filename": "teapot.jpg"}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"origin": "found"}, "image.origin is required"),
        ({"licence": ""}, "image.licence is required"),
        ({"licence": "CC BY 4.0"}, "without spaces"),
        ({"attribution": ""}, "CC-BY-4.0 requires attribution"),
        ({"licence": "CC-BY-SA-4.0", "attribution": "  "}, "CC-BY-SA-4.0 requires attribution"),
        ({"url": "ftp://example.org/x"}, "http(s) link"),
    ],
)
def test_a_bad_source_is_refused(change: dict, error: str) -> None:
    _, errors = check_source({**SOURCE, **change})
    assert any(error in e for e in errors), errors


def test_unknown_licence_is_accepted_here_and_left_to_f1() -> None:
    source, errors = check_source({"origin": "unknown", "licence": "NOASSERTION"})
    assert errors == [] and source["licence"] == "NOASSERTION" and source["attribution"] is None


def test_the_candidate_carries_the_jobs_seed() -> None:
    assert uploads.upload_candidate({"path": "uploads/ab/abc.png", "licence": "CC0-1.0"}, 42) == {
        "path": "uploads/ab/abc.png", "seed": 42, "source": "upload"}
