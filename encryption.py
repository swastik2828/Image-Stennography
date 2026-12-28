"""AES-256-GCM encryption and decryption with Argon2id key derivation."""

from __future__ import annotations

import struct

from argon2.exceptions import Argon2Error
from argon2.low_level import Type, hash_secret_raw
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes

from utils import DecryptionError, EncryptionError, validate_password

CRYPTO_VERSION = 0x01
KEY_LENGTH_BYTES = 32  # 256-bit key for AES-256
SALT_LENGTH_BYTES = 16  # 128-bit random salt per encryption
NONCE_LENGTH_BYTES = 12  # 96-bit recommended nonce for GCM
TAG_LENGTH_BYTES = 16  # 128-bit authentication tag

# Balanced Argon2id defaults: strong resistance to brute-force/GPU attacks, fast UX.
DEFAULT_TIME_COST = 2
DEFAULT_MEMORY_COST_KIB = 65536  # 64 MiB
DEFAULT_PARALLELISM = 2

# Bounds checked before invoking Argon2id during decryption to prevent resource exhaustion.
_MAX_TIME_COST = 20
_MAX_MEMORY_COST_KIB = 512 * 1024  # 512 MiB
_MIN_MEMORY_COST_KIB = 8 * 1024  # 8 MiB
_MAX_PARALLELISM = 16

# Header layout before salt/nonce/tag/ciphertext:
#   version (B), time_cost (I), memory_cost_kib (I), parallelism (H),
#   salt_len (B), nonce_len (B), tag_len (B)
_HEADER_STRUCT = struct.Struct(">BIIHBBB")
_HEADER_SIZE = _HEADER_STRUCT.size


def _derive_key(
    password: str,
    salt: bytes,
    time_cost: int = DEFAULT_TIME_COST,
    memory_cost: int = DEFAULT_MEMORY_COST_KIB,
    parallelism: int = DEFAULT_PARALLELISM,
) -> bytes:
    """Derive a 256-bit key from password and salt using Argon2id."""
    try:
        return hash_secret_raw(
            secret=password.encode("utf-8"),
            salt=salt,
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
            hash_len=KEY_LENGTH_BYTES,
            type=Type.ID,
        )
    except (Argon2Error, ValueError, TypeError) as exc:
        raise EncryptionError(f"Key derivation failed: {exc}") from exc


def encryption_overhead_bytes(
    salt_len: int = SALT_LENGTH_BYTES,
    nonce_len: int = NONCE_LENGTH_BYTES,
    tag_len: int = TAG_LENGTH_BYTES,
) -> int:
    """Return fixed byte overhead added by encrypt_bytes."""
    return _HEADER_SIZE + salt_len + nonce_len + tag_len


def encrypt_bytes(
    plaintext: bytes,
    password: str,
    *,
    time_cost: int = DEFAULT_TIME_COST,
    memory_cost: int = DEFAULT_MEMORY_COST_KIB,
    parallelism: int = DEFAULT_PARALLELISM,
) -> bytes:
    """Encrypt raw bytes using Argon2id + AES-256-GCM with fresh random salt and nonce.

    The encryption header (version, KDF parameters, salt, nonce) is passed as
    Associated Authenticated Data (AAD) so any tampering invalidates the GCM tag.
    The password and derived key are never stored in the output.
    """
    validate_password(password)
    if not isinstance(plaintext, (bytes, bytearray)):
        raise EncryptionError("Plaintext must be bytes.")

    salt = get_random_bytes(SALT_LENGTH_BYTES)
    nonce = get_random_bytes(NONCE_LENGTH_BYTES)

    header = _HEADER_STRUCT.pack(
        CRYPTO_VERSION,
        time_cost,
        memory_cost,
        parallelism,
        SALT_LENGTH_BYTES,
        NONCE_LENGTH_BYTES,
        TAG_LENGTH_BYTES,
    )
    aad = header + salt + nonce

    key = _derive_key(
        password=password,
        salt=salt,
        time_cost=time_cost,
        memory_cost=memory_cost,
        parallelism=parallelism,
    )

    try:
        cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=TAG_LENGTH_BYTES)
        cipher.update(aad)
        ciphertext, tag = cipher.encrypt_and_digest(bytes(plaintext))
    except Exception as exc:
        raise EncryptionError(f"Encryption failed: {exc}") from exc

    return aad + tag + ciphertext


def decrypt_bytes(encrypted_blob: bytes, password: str) -> bytes:
    """Authenticate and decrypt a blob produced by encrypt_bytes.

    Raises DecryptionError on wrong password, corrupted header, or modified payload.
    Never returns unauthenticated or partially decrypted data.
    """
    validate_password(password)
    if not isinstance(encrypted_blob, (bytes, bytearray)):
        raise DecryptionError("Encrypted payload must be bytes.")

    data = bytes(encrypted_blob)
    if len(data) < _HEADER_SIZE:
        raise DecryptionError("Encrypted payload is truncated or corrupted.")

    version, time_cost, memory_cost, parallelism, salt_len, nonce_len, tag_len = (
        _HEADER_STRUCT.unpack_from(data, 0)
    )

    if version != CRYPTO_VERSION:
        raise DecryptionError(f"Unsupported encryption format version: {version}.")

    if not (
        1 <= time_cost <= _MAX_TIME_COST
        and _MIN_MEMORY_COST_KIB <= memory_cost <= _MAX_MEMORY_COST_KIB
        and 1 <= parallelism <= _MAX_PARALLELISM
    ):
        raise DecryptionError("Encryption parameters in payload are invalid or corrupted.")

    if salt_len < 8 or salt_len > 64 or nonce_len < 8 or nonce_len > 64 or tag_len != TAG_LENGTH_BYTES:
        raise DecryptionError("Encryption metadata in payload is invalid or corrupted.")

    aad_end = _HEADER_SIZE + salt_len + nonce_len
    tag_end = aad_end + tag_len
    if len(data) < tag_end:
        raise DecryptionError("Encrypted payload is truncated or corrupted.")

    salt = data[_HEADER_SIZE : _HEADER_SIZE + salt_len]
    nonce = data[_HEADER_SIZE + salt_len : aad_end]
    tag = data[aad_end:tag_end]
    ciphertext = data[tag_end:]
    aad = data[:aad_end]

    try:
        key = _derive_key(
            password=password,
            salt=salt,
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
        )
    except EncryptionError as exc:
        raise DecryptionError(str(exc)) from exc

    try:
        cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=tag_len)
        cipher.update(aad)
        return cipher.decrypt_and_verify(ciphertext, tag)
    except (ValueError, KeyError) as exc:
        raise DecryptionError(
            "Decryption failed: incorrect password or the hidden payload has been modified/corrupted."
        ) from exc
