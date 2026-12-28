"""Lossless LSB image steganography for PNG and BMP images."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from payload import (
    FRAME_HEADER_SIZE,
    PayloadRecord,
    pack_payload,
    parse_frame_header,
    unpack_payload,
)
from utils import (
    CorruptedPayloadError,
    InsufficientCapacityError,
    SUPPORTED_IMAGE_FORMATS,
    UnsupportedImageError,
)

# Modes preserved directly with their alpha channel (if any) untouched.
_MODE_CHANNELS: dict[str, tuple[int, bool]] = {
    "RGB": (3, False),   # 3 embeddable channels, no alpha
    "RGBA": (3, True),   # 3 embeddable channels (R, G, B), A untouched
    "L": (1, False),     # 1 embeddable channel (grayscale), no alpha
    "LA": (1, True),     # 1 embeddable channel (grayscale), A untouched
}


@dataclass(frozen=True)
class ImageInfo:
    """Metadata and embedding capacity summary for a carrier image."""

    format: str
    mode: str
    width: int
    height: int
    embed_channels: int
    has_alpha: bool
    capacity_bytes: int
    usable_payload_bytes: int


@dataclass(frozen=True)
class EmbedResult:
    """Result of embedding an encrypted payload into a carrier image."""

    stego_png_bytes: bytes
    payload_bytes_length: int
    capacity_bytes: int
    utilization_percent: float
    psnr_db: float
    image_info: ImageInfo


def _load_and_normalize_image(image_bytes: bytes) -> tuple[np.ndarray, str, str]:
    """Validate image format/mode via Pillow and return (pixel_array, orig_format, mode).

    Alpha channels are preserved intact. Palette images are converted to RGBA if they
    contain transparency, otherwise RGB, so LSB modifications remain lossless.
    """
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        raise UnsupportedImageError("Uploaded image file is empty or invalid.")

    try:
        with Image.open(io.BytesIO(bytes(image_bytes))) as img:
            img_format = (img.format or "").upper()
            if img_format == "JPEG" or img_format == "JPG":
                raise UnsupportedImageError(
                    "JPEG images are not supported because lossy compression destroys hidden data. "
                    "Please use a PNG or BMP image."
                )
            if img_format not in SUPPORTED_IMAGE_FORMATS:
                label = img_format or "unknown"
                raise UnsupportedImageError(
                    f"Unsupported image format ({label}). Only PNG and BMP images are supported."
                )

            img.load()

            if img.mode == "P":
                target_mode = "RGBA" if "transparency" in img.info else "RGB"
                img = img.convert(target_mode)
            elif img.mode == "RGBX":
                img = img.convert("RGB")

            if img.mode not in _MODE_CHANNELS:
                raise UnsupportedImageError(
                    f"Unsupported image color mode ({img.mode}). "
                    "Please use an 8-bit RGB, RGBA, or grayscale PNG/BMP image."
                )

            mode = img.mode
            arr = np.array(img, dtype=np.uint8, copy=True)
    except UnsupportedImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UnsupportedImageError(
            "Invalid or corrupted image file. Please upload a valid PNG or BMP image."
        ) from exc

    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]

    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise UnsupportedImageError("Invalid image dimensions.")

    return arr, img_format, mode


def get_image_info(image_bytes: bytes) -> ImageInfo:
    """Inspect a PNG/BMP image and calculate its exact LSB embedding capacity."""
    arr, img_format, mode = _load_and_normalize_image(image_bytes)
    height, width, _ = arr.shape
    embed_channels, has_alpha = _MODE_CHANNELS[mode]
    capacity_bytes = (height * width * embed_channels) // 8
    usable_payload_bytes = max(0, capacity_bytes - FRAME_HEADER_SIZE)

    return ImageInfo(
        format=img_format,
        mode=mode,
        width=width,
        height=height,
        embed_channels=embed_channels,
        has_alpha=has_alpha,
        capacity_bytes=capacity_bytes,
        usable_payload_bytes=usable_payload_bytes,
    )


def _encode_png(arr: np.ndarray, mode: str) -> bytes:
    """Encode an uint8 pixel array losslessly as PNG bytes."""
    if mode == "L" and arr.ndim == 3 and arr.shape[2] == 1:
        pil_img = Image.fromarray(arr[:, :, 0], mode="L")
    else:
        pil_img = Image.fromarray(arr, mode=mode)

    output = io.BytesIO()
    pil_img.save(output, format="PNG", compress_level=6, optimize=False)
    return output.getvalue()


def _compute_psnr(original: np.ndarray, modified: np.ndarray) -> float:
    """Calculate Peak Signal-to-Noise Ratio (dB) using OpenCV."""
    if np.array_equal(original, modified):
        return float("inf")
    return float(cv2.PSNR(original, modified))


def embed_bytes(image_bytes: bytes, payload_bytes: bytes) -> EmbedResult:
    """Embed raw payload bytes into the LSBs of a PNG/BMP image and output a PNG.

    Deterministic ordering:
      - Pixels are traversed in row-major (C) order.
      - Only color channels are modified (R, G, B for RGB/RGBA; L for L/LA).
      - Alpha channel (if present) is strictly preserved untouched.
      - Bits within each byte are packed MSB-first (`bitorder='big'`).
    """
    arr, img_format, mode = _load_and_normalize_image(image_bytes)
    height, width, _ = arr.shape
    embed_channels, has_alpha = _MODE_CHANNELS[mode]

    capacity_bytes = (height * width * embed_channels) // 8
    payload_len = len(payload_bytes)

    if payload_len > capacity_bytes:
        raise InsufficientCapacityError(
            f"Image capacity is too small to hold the encrypted payload. "
            f"Required: {payload_len:,} bytes | Available: {capacity_bytes:,} bytes. "
            f"Please choose a larger PNG/BMP image."
        )

    stego_arr = arr.copy()
    bits = np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8), bitorder="big")
    bit_count = bits.size

    # Work on a contiguous flattened view of only the embeddable color channels.
    carrier_slice = stego_arr[:, :, :embed_channels].copy()
    flat = carrier_slice.ravel()
    flat[:bit_count] = (flat[:bit_count] & 0xFE) | bits
    stego_arr[:, :, :embed_channels] = carrier_slice

    stego_png_bytes = _encode_png(stego_arr, mode)
    utilization = (payload_len / capacity_bytes * 100.0) if capacity_bytes > 0 else 0.0
    psnr_db = _compute_psnr(arr, stego_arr)

    info = ImageInfo(
        format=img_format,
        mode=mode,
        width=width,
        height=height,
        embed_channels=embed_channels,
        has_alpha=has_alpha,
        capacity_bytes=capacity_bytes,
        usable_payload_bytes=max(0, capacity_bytes - FRAME_HEADER_SIZE),
    )

    return EmbedResult(
        stego_png_bytes=stego_png_bytes,
        payload_bytes_length=payload_len,
        capacity_bytes=capacity_bytes,
        utilization_percent=utilization,
        psnr_db=psnr_db,
        image_info=info,
    )


def extract_encrypted_bytes(image_bytes: bytes) -> bytes:
    """Extract the raw encrypted payload bytes from a steganographic PNG/BMP image.

    Reads the 13-byte frame header first to verify the signature and payload length
    before extracting the exact remaining bytes.
    """
    arr, _, mode = _load_and_normalize_image(image_bytes)
    embed_channels, _ = _MODE_CHANNELS[mode]
    flat = arr[:, :, :embed_channels].ravel()

    header_bits_count = FRAME_HEADER_SIZE * 8
    if flat.size < header_bits_count:
        raise CorruptedPayloadError("Image is too small to contain a valid ImageVault header.")

    header_bits = flat[:header_bits_count] & 1
    header_bytes = np.packbits(header_bits, bitorder="big").tobytes()

    encrypted_len = parse_frame_header(header_bytes)
    total_bits_needed = (FRAME_HEADER_SIZE + encrypted_len) * 8

    if total_bits_needed > flat.size:
        raise CorruptedPayloadError(
            "Embedded payload length exceeds image capacity. The image may be truncated or corrupted."
        )

    payload_bits = flat[header_bits_count:total_bits_needed] & 1
    return np.packbits(payload_bits, bitorder="big").tobytes()


def hide_secret(
    image_bytes: bytes,
    content: bytes,
    filename: str,
    password: str,
    *,
    source: str = "file",
) -> EmbedResult:
    """End-to-end sender pipeline: frame metadata, encrypt, and embed into PNG."""
    framed_payload = pack_payload(content, filename, password, source=source)
    return embed_bytes(image_bytes, framed_payload)


def recover_secret(image_bytes: bytes, password: str) -> PayloadRecord:
    """End-to-end receiver pipeline: extract payload, decrypt, and verify integrity."""
    encrypted_blob = extract_encrypted_bytes(image_bytes)
    return unpack_payload(encrypted_blob, password)
