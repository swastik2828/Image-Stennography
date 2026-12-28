"""Payload serialization, framing, and integrity verification for ImageVault."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass

from encryption import decrypt_bytes, encrypt_bytes, encryption_overhead_bytes
from utils import (
    CorruptedPayloadError,
    NoHiddenDataError,
    sanitize_filename,
    sha256_hex,
    validate_content_bytes,
    validate_password,
)

# Recognizable 8-byte ASCII signature for stego payload detection.
PAYLOAD_MAGIC = b"IMGVLT01"
FRAME_VERSION = 0x01

# Outer unencrypted stego frame header:
#   magic (8 bytes) | version (1 byte) | encrypted_payload_length (uint32 BE)
_FRAME_HEADER_STRUCT = struct.Struct(">8sBI")
FRAME_HEADER_SIZE = _FRAME_HEADER_STRUCT.size  # 13 bytes

# Inner encrypted record prefix:
#   metadata_json_length (uint32 BE) | metadata_json (UTF-8) | raw_content_bytes
_INNER_LEN_STRUCT = struct.Struct(">I")
_INNER_LEN_SIZE = _INNER_LEN_STRUCT.size


@dataclass(frozen=True)
class PayloadRecord:
    """Recovered confidential file or text payload with verified integrity."""

    filename: str
    content: bytes
    sha256: str
    source: str = "file"


def build_inner_record(content: bytes, filename: str, source: str = "file") -> bytes:
    """Pack original filename, SHA-256 digest, exact size, and raw content bytes."""
    validate_content_bytes(content)
    safe_name = sanitize_filename(filename)
    raw = bytes(content)

    metadata = {
        "filename": safe_name,
        "size": len(raw),
        "sha256": sha256_hex(raw),
        "source": source if source in ("file", "text") else "file",
    }
    meta_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _INNER_LEN_STRUCT.pack(len(meta_bytes)) + meta_bytes + raw


def parse_inner_record(record_bytes: bytes) -> PayloadRecord:
    """Unpack and verify the decrypted inner record against size and SHA-256."""
    if not isinstance(record_bytes, (bytes, bytearray)) or len(record_bytes) < _INNER_LEN_SIZE:
        raise CorruptedPayloadError("Decrypted payload record is truncated or malformed.")

    data = bytes(record_bytes)
    (meta_len,) = _INNER_LEN_STRUCT.unpack_from(data, 0)
    content_start = _INNER_LEN_SIZE + meta_len

    if meta_len == 0 or content_start > len(data):
        raise CorruptedPayloadError("Decrypted payload metadata is invalid or truncated.")

    try:
        metadata = json.loads(data[_INNER_LEN_SIZE:content_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptedPayloadError("Decrypted payload metadata could not be parsed.") from exc

    if not isinstance(metadata, dict):
        raise CorruptedPayloadError("Decrypted payload metadata has an unexpected structure.")

    raw_filename = metadata.get("filename")
    expected_size = metadata.get("size")
    expected_sha256 = metadata.get("sha256")
    source = metadata.get("source", "file")

    if not isinstance(raw_filename, str) or not isinstance(expected_size, int) or not isinstance(expected_sha256, str):
        raise CorruptedPayloadError("Decrypted payload metadata is missing required fields.")

    safe_name = sanitize_filename(raw_filename)
    content = data[content_start:]

    if len(content) != expected_size:
        raise CorruptedPayloadError(
            "Integrity check failed: recovered file size does not match the original."
        )

    actual_sha256 = sha256_hex(content)
    if actual_sha256 != expected_sha256:
        raise CorruptedPayloadError(
            "Integrity check failed: SHA-256 hash mismatch detected."
        )

    return PayloadRecord(
        filename=safe_name,
        content=content,
        sha256=actual_sha256,
        source=source if source in ("file", "text") else "file",
    )


def frame_encrypted_payload(encrypted_blob: bytes) -> bytes:
    """Wrap an encrypted blob with the ImageVault signature, version, and length header."""
    if not isinstance(encrypted_blob, (bytes, bytearray)) or len(encrypted_blob) == 0:
        raise CorruptedPayloadError("Encrypted payload cannot be empty.")

    raw = bytes(encrypted_blob)
    if len(raw) > 0xFFFFFFFF:
        raise CorruptedPayloadError("Encrypted payload exceeds maximum supported frame size.")

    header = _FRAME_HEADER_STRUCT.pack(PAYLOAD_MAGIC, FRAME_VERSION, len(raw))
    return header + raw


def parse_frame_header(header_bytes: bytes) -> int:
    """Validate the 13-byte frame header and return the expected encrypted payload length."""
    if len(header_bytes) != FRAME_HEADER_SIZE:
        raise CorruptedPayloadError("Steganographic payload header is incomplete.")

    magic, version, encrypted_len = _FRAME_HEADER_STRUCT.unpack(header_bytes)

    if magic != PAYLOAD_MAGIC:
        raise NoHiddenDataError(
            "No ImageVault hidden data was found in this image."
        )

    if version != FRAME_VERSION:
        raise CorruptedPayloadError(
            f"Unsupported payload frame version ({version}). The image may be corrupted."
        )

    if encrypted_len <= 0:
        raise CorruptedPayloadError("Embedded payload length is invalid or corrupted.")

    return encrypted_len


def estimate_payload_size(content: bytes, filename: str, source: str = "file") -> int:
    """Compute the exact total byte size that will be embedded for the given inputs."""
    inner = build_inner_record(content, filename, source=source)
    return FRAME_HEADER_SIZE + encryption_overhead_bytes() + len(inner)


def pack_payload(
    content: bytes,
    filename: str,
    password: str,
    *,
    source: str = "file",
) -> bytes:
    """Build metadata envelope, encrypt with AES-256-GCM (Argon2id), and frame for embedding."""
    validate_password(password)
    inner_record = build_inner_record(content, filename, source=source)
    encrypted_blob = encrypt_bytes(inner_record, password)
    return frame_encrypted_payload(encrypted_blob)


def unpack_payload(encrypted_blob: bytes, password: str) -> PayloadRecord:
    """Decrypt an extracted encrypted blob and verify inner record integrity."""
    validate_password(password)
    inner_record = decrypt_bytes(encrypted_blob, password)
    return parse_inner_record(inner_record)
