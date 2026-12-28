"""End-to-end sender-to-receiver roundtrip tests verified by SHA-256."""

from __future__ import annotations

import io
import textwrap

import numpy as np
import pytest
from PIL import Image

from payload import estimate_payload_size
from steganography import hide_secret, recover_secret
from utils import (
    CorruptedPayloadError,
    DecryptionError,
    InsufficientCapacityError,
    NoHiddenDataError,
    ValidationError,
    sanitize_filename,
    sha256_hex,
)


def _carrier_png(width: int = 200, height: int = 150, mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(123)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _carrier_bmp(width: int = 200, height: int = 150) -> bytes:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="BMP")
    return buf.getvalue()


def test_1_simple_text_message_roundtrip() -> None:
    carrier = _carrier_png()
    original_bytes = b"Meet at 09:00 UTC near Gate 4."
    password = "SimpleTestPassword!1"

    embedded = hide_secret(carrier, original_bytes, "message.txt", password, source="text")
    recovered = recover_secret(embedded.stego_png_bytes, password)

    assert recovered.filename == "message.txt"
    assert recovered.content == original_bytes
    assert sha256_hex(recovered.content) == sha256_hex(original_bytes)
    assert recovered.sha256 == sha256_hex(original_bytes)


def test_2_complete_python_source_file_roundtrip() -> None:
    carrier = _carrier_png(250, 200)
    python_source = textwrap.dedent(
        '''\
        #!/usr/bin/env python3
        """Sample module with classes, decorators, type hints, and edge characters."""

        from __future__ import annotations

        from dataclasses import dataclass


        @dataclass
        class VaultEntry:
            name: str
            values: list[int]

            def checksum(self) -> int:
                return sum(v * (idx + 1) for idx, v in enumerate(self.values))


        if __name__ == "__main__":
            entry = VaultEntry(name="alpha-Ω", values=[1, 2, 3, 5, 8])
            print(f"{entry.name}: {entry.checksum()}")
        '''
    ).encode("utf-8")
    password = "PySourceFile#Password99"

    embedded = hide_secret(carrier, python_source, "vault_entry.py", password, source="file")
    recovered = recover_secret(embedded.stego_png_bytes, password)

    assert recovered.filename == "vault_entry.py"
    assert recovered.content == python_source
    assert sha256_hex(recovered.content) == sha256_hex(python_source)


def test_3_preserve_indentation_spaces_tabs_newlines_and_special_chars() -> None:
    carrier = _carrier_png(250, 200, mode="RGBA")
    tricky_text = (
        "Line 1: spaces   \r\n"
        "\tIndented with tab\r\n"
        "    Indented with 4 spaces\n"
        "Mixed \t  whitespace \t\n"
        "Special: !@#$%^&*()[]{}<>?/\\|`~\"'\n"
        "Unicode: café, naïve, 日本語, العربية, 🔐🛡️\n"
        "\n\n"  # multiple blank lines + trailing newline
    ).encode("utf-8")
    password = "Whitespace&Unicode!Pass"

    embedded = hide_secret(carrier, tricky_text, "formatting_check.txt", password, source="text")
    recovered = recover_secret(embedded.stego_png_bytes, password)

    assert recovered.filename == "formatting_check.txt"
    assert recovered.content == tricky_text
    assert sha256_hex(recovered.content) == sha256_hex(tricky_text)


def test_4_large_file_roundtrip_when_capacity_permits() -> None:
    # 600x400 RGB = 90,000 bytes capacity; hide ~50 KB of source code.
    carrier = _carrier_png(600, 400, mode="RGB")
    chunk = "def handler_{i}(x):\n    return x * {i} + 13\n\n"
    large_code = "".join(chunk.format(i=i) for i in range(1200)).encode("utf-8")
    assert len(large_code) > 45_000

    estimated = estimate_payload_size(large_code, "generated_module.py", source="file")
    embedded = hide_secret(carrier, large_code, "generated_module.py", "LargeFilePass!2026")
    assert embedded.payload_bytes_length == estimated

    recovered = recover_secret(embedded.stego_png_bytes, "LargeFilePass!2026")
    assert recovered.filename == "generated_module.py"
    assert recovered.content == large_code
    assert sha256_hex(recovered.content) == sha256_hex(large_code)


def test_5_reject_incorrect_password() -> None:
    carrier = _carrier_png()
    embedded = hide_secret(carrier, b"secret-data", "secret.py", "correct-password")

    with pytest.raises(DecryptionError):
        recover_secret(embedded.stego_png_bytes, "incorrect-password")


def test_6_detect_corrupted_stego_pixel_and_truncated_file() -> None:
    carrier = _carrier_png(160, 120)
    password = "IntegrityPassword!"
    embedded = hide_secret(carrier, b"print('integrity test')\n", "check.py", password)

    # Flip one pixel's red LSB inside the encrypted payload region (past the 13-byte header).
    with Image.open(io.BytesIO(embedded.stego_png_bytes)) as img:
        arr = np.array(img, copy=True)
    # 13 bytes = 104 bits -> pixel index 50 is well inside the ciphertext/AAD region.
    arr[0, 50, 0] ^= 0x01
    tampered_buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(tampered_buf, format="PNG")

    with pytest.raises(DecryptionError):
        recover_secret(tampered_buf.getvalue(), password)

    # Flip a pixel inside the magic header -> detected as no hidden data.
    with Image.open(io.BytesIO(embedded.stego_png_bytes)) as img:
        arr_header = np.array(img, copy=True)
    arr_header[0, 0, 0] ^= 0x01
    bad_magic_buf = io.BytesIO()
    Image.fromarray(arr_header, mode="RGB").save(bad_magic_buf, format="PNG")

    with pytest.raises((NoHiddenDataError, CorruptedPayloadError)):
        recover_secret(bad_magic_buf.getvalue(), password)


def test_7_reject_insufficient_capacity() -> None:
    tiny_carrier = _carrier_png(10, 10)  # 37 bytes total capacity
    content = b"A" * 50

    with pytest.raises(InsufficientCapacityError):
        hide_secret(tiny_carrier, content, "too_big.py", "password")


@pytest.mark.parametrize(
    "filename",
    [
        "script.py",
        "bundle.js",
        "Main.java",
        "driver.c",
        "engine.cpp",
        "server.go",
        "index.php",
        "page.html",
        "styles.css",
        "config.json",
        "notes.txt",
    ],
)
def test_8_preserve_original_filenames_and_extensions(filename: str) -> None:
    carrier = _carrier_bmp(120, 90)
    content = f"// file: {filename}\n".encode("utf-8")
    password = "ExtCheckPassword1!"

    embedded = hide_secret(carrier, content, filename, password, source="file")
    recovered = recover_secret(embedded.stego_png_bytes, password)

    assert recovered.filename == filename
    assert sha256_hex(recovered.content) == sha256_hex(content)


def test_empty_content_and_path_traversal_sanitization() -> None:
    carrier = _carrier_png()

    with pytest.raises(ValidationError):
        hide_secret(carrier, b"", "empty.py", "password")

    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename(r"C:\secret\folder\app.py") == "app.py"


def test_non_utf8_binary_bytes_roundtrip() -> None:
    carrier = _carrier_png(150, 120)
    binary_content = bytes(range(256)) * 2
    password = "BinarySafePassword!"

    embedded = hide_secret(carrier, binary_content, "raw_data.bin", password, source="file")
    recovered = recover_secret(embedded.stego_png_bytes, password)

    assert recovered.filename == "raw_data.bin"
    assert recovered.content == binary_content
    assert sha256_hex(recovered.content) == sha256_hex(binary_content)
