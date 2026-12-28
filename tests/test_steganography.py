"""Unit tests for lossless LSB image steganography."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from payload import FRAME_HEADER_SIZE, frame_encrypted_payload
from steganography import embed_bytes, extract_encrypted_bytes, get_image_info
from utils import (
    CorruptedPayloadError,
    InsufficientCapacityError,
    NoHiddenDataError,
    UnsupportedImageError,
)


def _make_image_bytes(
    width: int,
    height: int,
    *,
    mode: str = "RGB",
    fmt: str = "PNG",
    with_transparency: bool = False,
) -> bytes:
    rng = np.random.default_rng(42)
    if mode == "RGB":
        arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
    elif mode == "RGBA":
        arr = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
        if with_transparency:
            arr[:, :, 3] = np.where((np.arange(height)[:, None] + np.arange(width)) % 2 == 0, 0, 200)
        img = Image.fromarray(arr, mode="RGBA")
    elif mode == "L":
        arr = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
    elif mode == "LA":
        arr = rng.integers(0, 256, size=(height, width, 2), dtype=np.uint8)
        if with_transparency:
            arr[:, :, 1] = 128
        img = Image.fromarray(arr, mode="LA")
    elif mode == "P":
        arr = rng.integers(0, 16, size=(height, width), dtype=np.uint8)
        img = Image.fromarray(arr, mode="P")
        palette = [i % 256 for i in range(256 * 3)]
        img.putpalette(palette)
        if with_transparency:
            img.info["transparency"] = 0
    else:
        raise ValueError(f"Unsupported test mode: {mode}")

    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_capacity_calculation_rgb_and_rgba() -> None:
    rgb_bytes = _make_image_bytes(100, 80, mode="RGB", fmt="PNG")
    rgb_info = get_image_info(rgb_bytes)
    expected_capacity = (100 * 80 * 3) // 8
    assert rgb_info.format == "PNG"
    assert rgb_info.mode == "RGB"
    assert rgb_info.embed_channels == 3
    assert rgb_info.has_alpha is False
    assert rgb_info.capacity_bytes == expected_capacity
    assert rgb_info.usable_payload_bytes == expected_capacity - FRAME_HEADER_SIZE

    rgba_bytes = _make_image_bytes(100, 80, mode="RGBA", fmt="PNG", with_transparency=True)
    rgba_info = get_image_info(rgba_bytes)
    assert rgba_info.mode == "RGBA"
    assert rgba_info.embed_channels == 3
    assert rgba_info.has_alpha is True
    assert rgba_info.capacity_bytes == expected_capacity


def test_embed_extract_exact_bytes_and_png_output() -> None:
    carrier = _make_image_bytes(64, 64, mode="RGB", fmt="PNG")
    raw_encrypted = bytes(range(256))
    framed = frame_encrypted_payload(raw_encrypted)

    result = embed_bytes(carrier, framed)
    with Image.open(io.BytesIO(result.stego_png_bytes)) as out_img:
        assert out_img.format == "PNG"
        assert out_img.mode == "RGB"

    extracted = extract_encrypted_bytes(result.stego_png_bytes)
    assert extracted == raw_encrypted
    assert result.psnr_db > 40.0


def test_bmp_input_outputs_lossless_png() -> None:
    bmp_carrier = _make_image_bytes(64, 64, mode="RGB", fmt="BMP")
    info = get_image_info(bmp_carrier)
    assert info.format == "BMP"

    raw_encrypted = b"\x00\xff\xaa\x55" * 40
    framed = frame_encrypted_payload(raw_encrypted)
    result = embed_bytes(bmp_carrier, framed)

    with Image.open(io.BytesIO(result.stego_png_bytes)) as out_img:
        assert out_img.format == "PNG"

    assert extract_encrypted_bytes(result.stego_png_bytes) == raw_encrypted


def test_alpha_channel_strictly_preserved() -> None:
    rgba_bytes = _make_image_bytes(50, 50, mode="RGBA", fmt="PNG", with_transparency=True)
    with Image.open(io.BytesIO(rgba_bytes)) as orig_img:
        orig_alpha = np.array(orig_img)[:, :, 3].copy()

    raw_encrypted = b"alpha-channel-preservation-test-" * 10
    framed = frame_encrypted_payload(raw_encrypted)
    result = embed_bytes(rgba_bytes, framed)

    with Image.open(io.BytesIO(result.stego_png_bytes)) as stego_img:
        assert stego_img.mode == "RGBA"
        stego_alpha = np.array(stego_img)[:, :, 3]

    np.testing.assert_array_equal(stego_alpha, orig_alpha)
    assert extract_encrypted_bytes(result.stego_png_bytes) == raw_encrypted


def test_grayscale_and_palette_images_supported() -> None:
    for mode, with_tr in [("L", False), ("LA", True), ("P", False), ("P", True)]:
        carrier = _make_image_bytes(64, 64, mode=mode, fmt="PNG", with_transparency=with_tr)
        raw_encrypted = b"mode-test-" + mode.encode("ascii") * 12
        framed = frame_encrypted_payload(raw_encrypted)
        result = embed_bytes(carrier, framed)
        assert extract_encrypted_bytes(result.stego_png_bytes) == raw_encrypted


def test_exact_capacity_boundary() -> None:
    # 16 x 16 RGB = 768 channels -> 96 bytes exact capacity.
    carrier = _make_image_bytes(16, 16, mode="RGB", fmt="PNG")
    max_encrypted_len = 96 - FRAME_HEADER_SIZE

    exact_payload = b"X" * max_encrypted_len
    result = embed_bytes(carrier, frame_encrypted_payload(exact_payload))
    assert extract_encrypted_bytes(result.stego_png_bytes) == exact_payload
    assert result.utilization_percent == pytest.approx(100.0)

    oversized_payload = b"X" * (max_encrypted_len + 1)
    with pytest.raises(InsufficientCapacityError):
        embed_bytes(carrier, frame_encrypted_payload(oversized_payload))


def test_image_without_hidden_data_rejected() -> None:
    clean_png = _make_image_bytes(64, 64, mode="RGB", fmt="PNG")
    with pytest.raises(NoHiddenDataError):
        extract_encrypted_bytes(clean_png)


def test_corrupted_length_header_rejected() -> None:
    carrier = _make_image_bytes(32, 32, mode="RGB", fmt="PNG")
    # Valid magic + version, absurdly large payload length (10 MB).
    fake_header = b"IMGVLT01\x01" + (10_000_000).to_bytes(4, "big")
    result = embed_bytes(carrier, fake_header)

    with pytest.raises(CorruptedPayloadError):
        extract_encrypted_bytes(result.stego_png_bytes)


def test_jpeg_and_spoofed_jpeg_rejected() -> None:
    rgb = Image.new("RGB", (64, 64), color=(120, 80, 200))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=95)
    jpeg_bytes = buf.getvalue()

    with pytest.raises(UnsupportedImageError, match="JPEG"):
        get_image_info(jpeg_bytes)

    with pytest.raises(UnsupportedImageError, match="JPEG"):
        embed_bytes(jpeg_bytes, b"IMGVLT01\x01\x00\x00\x00\x01A")

    with pytest.raises(UnsupportedImageError, match="JPEG"):
        extract_encrypted_bytes(jpeg_bytes)


def test_corrupted_image_bytes_rejected() -> None:
    with pytest.raises(UnsupportedImageError):
        get_image_info(b"not a real image at all")

    with pytest.raises(UnsupportedImageError):
        embed_bytes(b"", b"payload")

    with pytest.raises(UnsupportedImageError):
        extract_encrypted_bytes(b"\x89PNG\r\n\x1a\ncorrupted-data")
