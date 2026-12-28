"""Unit tests for AES-256-GCM + Argon2id encryption and decryption."""

from __future__ import annotations

import pytest

from encryption import decrypt_bytes, encrypt_bytes, encryption_overhead_bytes
from utils import DecryptionError, ValidationError


def test_encrypt_decrypt_roundtrip_simple() -> None:
    plaintext = b"Hello, ImageVault secret message!"
    password = "CorrectHorseBatteryStaple!2026"

    encrypted = encrypt_bytes(plaintext, password)
    assert encrypted != plaintext
    assert password.encode("utf-8") not in encrypted
    assert len(encrypted) == encryption_overhead_bytes() + len(plaintext)

    recovered = decrypt_bytes(encrypted, password)
    assert recovered == plaintext


def test_random_salt_and_nonce_per_encryption() -> None:
    plaintext = b"identical plaintext for uniqueness check"
    password = "same-password"

    blob1 = encrypt_bytes(plaintext, password)
    blob2 = encrypt_bytes(plaintext, password)

    assert blob1 != blob2
    assert decrypt_bytes(blob1, password) == plaintext
    assert decrypt_bytes(blob2, password) == plaintext


def test_wrong_password_rejected() -> None:
    encrypted = encrypt_bytes(b"top secret code", "right-password")

    with pytest.raises(DecryptionError):
        decrypt_bytes(encrypted, "wrong-password")


def test_empty_password_rejected() -> None:
    with pytest.raises(ValidationError):
        encrypt_bytes(b"data", "")

    encrypted = encrypt_bytes(b"data", "valid")
    with pytest.raises(ValidationError):
        decrypt_bytes(encrypted, "")


def test_tampered_ciphertext_rejected() -> None:
    encrypted = bytearray(encrypt_bytes(b"def secret():\n    return 42\n", "pw123"))
    encrypted[-1] ^= 0x01

    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(encrypted), "pw123")


def test_tampered_auth_tag_rejected() -> None:
    encrypted = bytearray(encrypt_bytes(b"authenticated data", "pw123"))
    # Tag sits immediately before ciphertext.
    tag_index = encryption_overhead_bytes() - 1
    encrypted[tag_index] ^= 0x80

    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(encrypted), "pw123")


def test_tampered_aad_header_and_nonce_rejected() -> None:
    encrypted = bytearray(encrypt_bytes(b"header integrity check", "pw123"))
    # Flip a bit in the nonce (authenticated as AAD).
    encrypted[encryption_overhead_bytes() - 20] ^= 0x04

    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(encrypted), "pw123")


def test_truncated_blob_rejected() -> None:
    encrypted = encrypt_bytes(b"some payload", "pw123")

    with pytest.raises(DecryptionError):
        decrypt_bytes(encrypted[:10], "pw123")

    with pytest.raises(DecryptionError):
        decrypt_bytes(encrypted[: encryption_overhead_bytes() - 1], "pw123")


def test_invalid_version_rejected() -> None:
    encrypted = bytearray(encrypt_bytes(b"version check", "pw123"))
    encrypted[0] = 0xFF

    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(encrypted), "pw123")


def test_invalid_argon2_memory_bound_rejected() -> None:
    encrypted = bytearray(encrypt_bytes(b"dos protection", "pw123"))
    # Set memory_cost_kib (bytes 5..8) to a huge value to ensure bounds check stops it.
    encrypted[5:9] = (0x7FFFFFFF).to_bytes(4, "big")

    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(encrypted), "pw123")


def test_unicode_password_supported() -> None:
    plaintext = b"unicode password test"
    password = "pässwörd-🔐-日本語"

    encrypted = encrypt_bytes(plaintext, password)
    assert decrypt_bytes(encrypted, password) == plaintext
