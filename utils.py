"""Shared utilities, constants, validation helpers, and exceptions for ImageVault."""

from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath, PureWindowsPath


class ImageVaultError(Exception):
    """Base exception for all ImageVault errors."""


class ValidationError(ImageVaultError):
    """Raised when user input fails validation."""


class EncryptionError(ImageVaultError):
    """Raised when encryption fails unexpectedly."""


class DecryptionError(ImageVaultError):
    """Raised when decryption or authentication tag verification fails."""


class UnsupportedImageError(ImageVaultError):
    """Raised when an image format or color mode is not supported."""


class InsufficientCapacityError(ImageVaultError):
    """Raised when the carrier image cannot hold the encrypted payload."""


class NoHiddenDataError(ImageVaultError):
    """Raised when no valid ImageVault payload signature is found."""


class CorruptedPayloadError(ImageVaultError):
    """Raised when the extracted payload header or structure is corrupted."""


SUPPORTED_CODE_EXTENSIONS: tuple[str, ...] = (
    "py",
    "js",
    "java",
    "c",
    "cpp",
    "h",
    "hpp",
    "go",
    "php",
    "html",
    "htm",
    "css",
    "json",
    "txt",
    "ts",
    "jsx",
    "tsx",
    "sql",
    "sh",
    "xml",
    "yaml",
    "yml",
    "md",
    "rs",
    "rb",
)

SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset({"PNG", "BMP"})
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = ("png", "bmp")

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".go": "go",
    ".php": "php",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".json": "json",
    ".txt": "text",
    ".sql": "sql",
    ".sh": "bash",
    ".xml": "xml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".rs": "rust",
    ".rb": "ruby",
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def sha256_hex(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    if num_bytes < 0:
        return "0 B"
    if num_bytes < 1024:
        return f"{num_bytes:,} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.2f} KB ({num_bytes:,} B)"
    return f"{num_bytes / (1024 * 1024):.2f} MB ({num_bytes:,} B)"


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe control characters while keeping extension."""
    if not isinstance(filename, str):
        raise ValidationError("Invalid filename.")

    cleaned = _CONTROL_CHARS_RE.sub("", filename).strip()
    if not cleaned:
        raise ValidationError("Filename cannot be empty.")

    # Handle both POSIX and Windows separators safely.
    basename = PureWindowsPath(PurePosixPath(cleaned).name).name
    if basename in ("", ".", ".."):
        raise ValidationError("Invalid filename.")

    # Guard against excessively long filenames.
    if len(basename.encode("utf-8")) > 255:
        raise ValidationError("Filename is too long (maximum 255 UTF-8 bytes).")

    return basename


def detect_language(filename: str) -> str:
    """Return a Streamlit syntax-highlighting language identifier for a filename."""
    suffix = PurePosixPath(filename).suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(suffix, "text")


def is_text_content(data: bytes) -> tuple[bool, str]:
    """Decode bytes strictly as UTF-8 if possible; otherwise return binary notice."""
    try:
        return True, data.decode("utf-8")
    except UnicodeDecodeError:
        return False, ""


def validate_password(password: str) -> None:
    """Ensure a password is provided."""
    if not isinstance(password, str) or len(password) == 0:
        raise ValidationError("Password cannot be empty.")


def validate_content_bytes(content: bytes) -> None:
    """Ensure payload content is non-empty bytes."""
    if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
        raise ValidationError("Content cannot be empty. Provide code, text, or a non-empty file.")
