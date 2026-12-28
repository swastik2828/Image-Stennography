# ImageVault — Image Steganography & Data Encryption System

ImageVault is a local Python application built with Streamlit that encrypts source code or confidential text using **AES-256-GCM** with **Argon2id** key derivation and hides the encrypted payload inside **PNG** or **BMP** images using lossless **LSB (Least Significant Bit)** steganography.

The primary guarantee: **recovered files are byte-for-byte identical to the original**, verified by both AES-GCM authentication tags and SHA-256 hashing.

## Features

- **Sender — Encrypt & Hide**
  - Paste code/text directly or upload files (`.py`, `.js`, `.java`, `.c`, `.cpp`, `.go`, `.php`, `.html`, `.css`, `.json`, `.txt`, and more).
  - Encrypt content and original filename/metadata together using AES-256-GCM + Argon2id.
  - Fresh random 128-bit salt and 96-bit nonce generated on every encryption.
  - Live carrier image inspection and exact LSB capacity calculation.
  - Alpha channel preserved untouched on RGBA/LA images.
  - Exports lossless PNG output (JPEG is rejected to prevent lossy data destruction).
- **Receiver — Extract & Decrypt**
  - Extracts hidden payload using deterministic header signature and length framing.
  - Verifies AES-GCM authentication tag and inner SHA-256 integrity hash.
  - Rejects wrong passwords, modified/corrupted payloads, and images without hidden data.
  - Displays syntax-highlighted recovered code and downloads the file with its original filename and extension.

## Tech Stack

- **Python 3.11+**
- **Streamlit** — User interface
- **OpenCV** — Image processing / PSNR quality metrics
- **NumPy** — Vectorized pixel & bit manipulation
- **Pillow** — Image format validation and lossless PNG encoding
- **PyCryptodome** — AES-256-GCM encryption
- **Argon2-cffi** — Argon2id password-based key derivation
- **Pytest** — Automated testing

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`).

## Running Tests

```bash
pytest -v
```

## Security Design

- **Confidentiality:** Both the file content and metadata (original filename, extension, size, SHA-256 digest) are encrypted inside AES-256-GCM. Only a 13-byte frame header (signature, version, payload length) sits unencrypted in the image LSBs.
- **No stored secrets:** Passwords and raw derived keys are never stored inside the image.
- **Tamper detection:** Encryption metadata (version, Argon2id parameters, salt, nonce) is passed as Additional Authenticated Data (AAD). Modifying any single bit of metadata, ciphertext, or tag causes decryption to fail cleanly.
- **Lossless transmission:** Always share the generated steganographic `.png` file without recompression (avoid services that automatically convert uploads to JPEG).

## Project Structure

```text
├── app.py
├── encryption.py
├── payload.py
├── steganography.py
├── utils.py
├── requirements.txt
├── README.md
└── tests/
    ├── test_encryption.py
    ├── test_steganography.py
    └── test_roundtrip.py
```
