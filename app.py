"""ImageVault — Streamlit UI for AES-256-GCM + Argon2id LSB Image Steganography."""

from __future__ import annotations

import io
from pathlib import PurePosixPath

import streamlit as st
from PIL import Image, UnidentifiedImageError

from payload import estimate_payload_size
from steganography import EmbedResult, ImageInfo, get_image_info, hide_secret, recover_secret
from utils import (
    ImageVaultError,
    SUPPORTED_CODE_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    ValidationError,
    detect_language,
    format_bytes,
    is_text_content,
    sanitize_filename,
    sha256_hex,
)

SECTION_DASHBOARD = "Dashboard"
SECTION_SENDER = "Sender"
SECTION_RECEIVER = "Receiver"
SECTIONS = [SECTION_DASHBOARD, SECTION_SENDER, SECTION_RECEIVER]

_TEXT_EXTENSION_OPTIONS = [
    ".py",
    ".txt",
    ".js",
    ".java",
    ".c",
    ".cpp",
    ".go",
    ".php",
    ".html",
    ".css",
    ".json",
    ".ts",
    ".sql",
    ".sh",
    ".md",
    ".xml",
    ".yaml",
]


def _init_state() -> None:
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = SECTION_DASHBOARD
    if "pending_nav" not in st.session_state:
        st.session_state["pending_nav"] = None
    if "sender_result" not in st.session_state:
        st.session_state["sender_result"] = None
    if "sender_input_key" not in st.session_state:
        st.session_state["sender_input_key"] = None
    if "receiver_result" not in st.session_state:
        st.session_state["receiver_result"] = None
    if "receiver_image_hash" not in st.session_state:
        st.session_state["receiver_image_hash"] = None


def _go_to(section: str) -> None:
    st.session_state["pending_nav"] = section
    st.rerun()


def _safe_preview_image(image_bytes: bytes) -> Image.Image | None:
    """Return a PIL Image for preview without raising uncaught UI exceptions."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        return img
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None


def _build_stego_filename(original_image_name: str) -> str:
    stem = PurePosixPath(original_image_name).stem or "image"
    return f"{stem}_vault.png"


def _render_sidebar() -> str:
    if st.session_state["pending_nav"] is not None:
        st.session_state["nav_section"] = st.session_state["pending_nav"]
        st.session_state["pending_nav"] = None

    with st.sidebar:
        st.title("ImageVault")
        st.caption("Encrypted Image Steganography")
        st.divider()
        section = st.radio(
            "Navigation",
            options=SECTIONS,
            key="nav_section",
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Security Stack")
        st.markdown(
            "- **Cipher:** AES-256-GCM\n"
            "- **KDF:** Argon2id (64 MiB)\n"
            "- **Embedding:** Lossless LSB\n"
            "- **Output:** PNG (alpha preserved)\n"
            "- **Integrity:** SHA-256 verified"
        )
    return section


def _render_dashboard() -> None:
    st.title("ImageVault")
    st.markdown(
        "Hide encrypted source code or confidential text inside a lossless PNG or BMP image, "
        "and recover it byte-for-byte with the correct password."
    )
    st.divider()

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.subheader("Encrypt & Hide")
            st.markdown(
                "Paste code or upload a source file, set an encryption password, "
                "and embed the AES-256-GCM encrypted payload inside a PNG or BMP image."
            )
            if st.button("Open Sender", type="primary", use_container_width=True):
                _go_to(SECTION_SENDER)

    with col2:
        with st.container(border=True):
            st.subheader("Extract & Decrypt")
            st.markdown(
                "Upload a received ImageVault PNG image, enter the password, "
                "and recover the original file with exact formatting and SHA-256 verification."
            )
            if st.button("Open Receiver", type="primary", use_container_width=True):
                _go_to(SECTION_RECEIVER)

    st.divider()
    st.subheader("How It Works")
    step1, step2, step3 = st.columns(3)
    with step1:
        st.markdown("**1. Derive & Encrypt**")
        st.caption(
            "A unique random salt and nonce are generated per encryption. "
            "Argon2id derives a 256-bit key to encrypt both the content and filename with AES-256-GCM."
        )
    with step2:
        st.markdown("**2. Embed Losslessly**")
        st.caption(
            "The encrypted frame is hidden in the least significant bits of the image color channels. "
            "Alpha transparency is preserved and output is always saved as lossless PNG."
        )
    with step3:
        st.markdown("**3. Authenticate & Recover**")
        st.caption(
            "The GCM authentication tag rejects wrong passwords and modified images. "
            "Recovered bytes are verified against the original SHA-256 hash before download."
        )


def _render_capacity_panel(
    info: ImageInfo,
    content_bytes: bytes | None,
    filename: str | None,
    source: str,
) -> bool:
    """Display image metadata and embedding capacity. Returns True if payload fits."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Format", info.format)
    c2.metric("Dimensions", f"{info.width} × {info.height}")
    c3.metric("Color Mode", info.mode)
    c4.metric("Total Capacity", format_bytes(info.capacity_bytes))

    details = f"Embeddable channels: **{info.embed_channels}** (1 LSB per channel)"
    if info.has_alpha:
        details += " • Alpha channel **preserved untouched**"
    st.caption(details)

    if not content_bytes or not filename:
        st.info(
            f"Usable payload capacity (after 13-byte frame header): "
            f"**{format_bytes(info.usable_payload_bytes)}**"
        )
        return True

    try:
        estimated_total = estimate_payload_size(content_bytes, filename, source=source)
    except ValidationError:
        return False

    fits = estimated_total <= info.capacity_bytes
    ratio = min(estimated_total / info.capacity_bytes, 1.0) if info.capacity_bytes > 0 else 1.0
    percent = (estimated_total / info.capacity_bytes * 100.0) if info.capacity_bytes > 0 else 100.0

    st.progress(ratio, text=f"Estimated usage: {format_bytes(estimated_total)} / {format_bytes(info.capacity_bytes)} ({percent:.1f}%)")

    if fits:
        st.success(
            f"Image has sufficient capacity. "
            f"Remaining space after embedding: **{format_bytes(info.capacity_bytes - estimated_total)}**."
        )
    else:
        shortfall = estimated_total - info.capacity_bytes
        st.error(
            f"Insufficient image capacity. The encrypted payload requires "
            f"**{format_bytes(estimated_total)}**, which exceeds capacity by **{format_bytes(shortfall)}**. "
            f"Please upload a larger PNG or BMP image."
        )
    return fits


def _render_sender() -> None:
    st.title("Sender — Encrypt & Hide")
    st.caption("Encrypt source code or text with AES-256-GCM and embed it inside a PNG or BMP image.")

    left_col, right_col = st.columns([1.15, 1], gap="large")

    content_bytes: bytes | None = None
    filename: str | None = None
    source_type = "text"

    with left_col:
        st.subheader("1. Secret Content")
        input_mode = st.radio(
            "Input Method",
            options=["Paste Code / Text", "Upload Code File"],
            horizontal=True,
        )

        if input_mode == "Paste Code / Text":
            source_type = "text"
            name_col, ext_col = st.columns([2, 1])
            with name_col:
                base_name = st.text_input("Output Filename (without extension)", value="secret_code")
            with ext_col:
                extension = st.selectbox("Extension", options=_TEXT_EXTENSION_OPTIONS, index=0)

            text_value = st.text_area(
                "Source Code or Confidential Text",
                height=220,
                placeholder="Paste your source code or confidential message here...",
            )
            if text_value:
                content_bytes = text_value.encode("utf-8")
                stem = (base_name or "secret_code").strip() or "secret_code"
                filename = f"{stem}{extension}"
        else:
            source_type = "file"
            uploaded_code = st.file_uploader(
                "Upload Source Code / Text File",
                type=list(SUPPORTED_CODE_EXTENSIONS),
                help="Supported: Python, JS, Java, C, C++, Go, PHP, HTML, CSS, JSON, TXT, and more.",
            )
            if uploaded_code is not None:
                raw = uploaded_code.getvalue()
                if len(raw) == 0:
                    st.error("The uploaded file is empty. Please choose a non-empty file.")
                else:
                    content_bytes = raw
                    filename = uploaded_code.name
                    st.info(
                        f"Loaded **{filename}** — {format_bytes(len(raw))} | "
                        f"SHA-256: `{sha256_hex(raw)[:16]}...`"
                    )

        st.subheader("2. Encryption Password")
        pw_col1, pw_col2 = st.columns(2)
        with pw_col1:
            password = st.text_input(
                "Password",
                type="password",
                key="sender_password",
                placeholder="Enter a strong password",
            )
        with pw_col2:
            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                key="sender_confirm_password",
                placeholder="Re-enter password",
            )

    image_bytes: bytes | None = None
    image_info: ImageInfo | None = None
    image_name = "image.png"

    with right_col:
        st.subheader("3. Carrier Image (PNG or BMP)")
        uploaded_image = st.file_uploader(
            "Upload Carrier Image",
            type=list(SUPPORTED_IMAGE_EXTENSIONS),
            key="sender_image_uploader",
            help="JPEG is excluded because lossy compression destroys embedded data.",
        )

        if uploaded_image is not None:
            image_bytes = uploaded_image.getvalue()
            image_name = uploaded_image.name
            try:
                image_info = get_image_info(image_bytes)
                preview = _safe_preview_image(image_bytes)
                if preview is not None:
                    st.image(preview, caption=f"Carrier preview: {image_name}", use_container_width=True)
            except ImageVaultError as exc:
                st.error(str(exc))
                image_info = None

    st.divider()
    st.subheader("4. Capacity Check & Embed")

    fits = True
    if image_info is not None:
        fits = _render_capacity_panel(image_info, content_bytes, filename, source_type)
    else:
        st.caption("Upload a valid PNG or BMP carrier image to inspect embedding capacity.")

    # Fingerprint current inputs so stale results clear automatically when anything changes.
    input_key = (
        sha256_hex(content_bytes) if content_bytes else "",
        filename or "",
        sha256_hex(image_bytes) if image_bytes else "",
        sha256_hex(password.encode("utf-8")) if password else "",
    )
    if st.session_state["sender_input_key"] != input_key:
        st.session_state["sender_result"] = None
        st.session_state["sender_input_key"] = input_key

    if st.button("Encrypt & Hide", type="primary", use_container_width=True):
        if content_bytes is None or len(content_bytes) == 0:
            st.error("Content cannot be empty. Please enter code/text or upload a non-empty file.")
        elif input_mode == "Paste Code / Text" and not content_bytes.decode("utf-8").strip():
            st.error("Content cannot be empty or whitespace-only. Please enter code or text.")
        elif not password:
            st.error("Password cannot be empty. Please set an encryption password.")
        elif password != confirm_password:
            st.error("Passwords do not match. Please re-enter both fields.")
        elif image_bytes is None or image_info is None:
            st.error("Please upload a valid PNG or BMP carrier image.")
        else:
            try:
                safe_name = sanitize_filename(filename or "secret_code.txt")
                if not fits:
                    st.error(
                        "Cannot embed payload: the selected image does not have enough capacity. "
                        "Please upload a larger PNG or BMP image."
                    )
                else:
                    with st.spinner("Deriving key (Argon2id), encrypting (AES-256-GCM), and embedding..."):
                        result = hide_secret(
                            image_bytes=image_bytes,
                            content=content_bytes,
                            filename=safe_name,
                            password=password,
                            source=source_type,
                        )
                    st.session_state["sender_result"] = {
                        "embed": result,
                        "original_sha256": sha256_hex(content_bytes),
                        "original_filename": safe_name,
                        "original_size": len(content_bytes),
                        "stego_filename": _build_stego_filename(image_name),
                    }
            except ImageVaultError as exc:
                st.session_state["sender_result"] = None
                st.error(str(exc))
            except Exception as exc:
                st.session_state["sender_result"] = None
                st.error(f"An unexpected error occurred during encryption/embedding: {exc}")

    saved = st.session_state.get("sender_result")
    if saved is not None:
        embed: EmbedResult = saved["embed"]
        st.success("Encryption and embedding completed successfully.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Embedded Payload", format_bytes(embed.payload_bytes_length))
        m2.metric("Capacity Used", f"{embed.utilization_percent:.2f}%")
        psnr_label = "∞ dB" if embed.psnr_db == float("inf") else f"{embed.psnr_db:.2f} dB"
        m3.metric("Image Quality (PSNR)", psnr_label)

        st.code(f"Original File : {saved['original_filename']} ({saved['original_size']:,} bytes)\nOriginal SHA-256: {saved['original_sha256']}", language="text")

        st.download_button(
            label="Download Steganographic PNG",
            data=embed.stego_png_bytes,
            file_name=saved["stego_filename"],
            mime="image/png",
            type="primary",
            use_container_width=True,
        )
        st.caption(
            "Share this PNG file losslessly (avoid messaging apps or services that recompress images to JPEG)."
        )


def _render_receiver() -> None:
    st.title("Receiver — Extract & Decrypt")
    st.caption("Upload an ImageVault PNG image and enter the password to recover the original file.")

    left_col, right_col = st.columns([1, 1], gap="large")

    image_bytes: bytes | None = None
    image_info: ImageInfo | None = None

    with left_col:
        st.subheader("1. Steganographic Image")
        uploaded_stego = st.file_uploader(
            "Upload Received Image (PNG or BMP)",
            type=list(SUPPORTED_IMAGE_EXTENSIONS),
            key="receiver_image_uploader",
        )

        if uploaded_stego is not None:
            image_bytes = uploaded_stego.getvalue()
            current_hash = sha256_hex(image_bytes)
            if st.session_state["receiver_image_hash"] != current_hash:
                st.session_state["receiver_result"] = None
                st.session_state["receiver_image_hash"] = current_hash

            try:
                image_info = get_image_info(image_bytes)
                preview = _safe_preview_image(image_bytes)
                if preview is not None:
                    st.image(preview, caption=f"Received image: {uploaded_stego.name}", use_container_width=True)
                st.caption(
                    f"Format: **{image_info.format}** • Dimensions: **{image_info.width} × {image_info.height}** • "
                    f"Mode: **{image_info.mode}**"
                )
            except ImageVaultError as exc:
                st.error(str(exc))
                image_info = None
        else:
            st.session_state["receiver_result"] = None
            st.session_state["receiver_image_hash"] = None

    with right_col:
        st.subheader("2. Decryption Password")
        password = st.text_input(
            "Enter Encryption Password",
            type="password",
            key="receiver_password",
            placeholder="Password used by sender",
        )

        st.write("")
        if st.button("Extract & Decrypt", type="primary", use_container_width=True):
            st.session_state["receiver_result"] = None
            if image_bytes is None or image_info is None:
                st.error("Please upload a valid PNG or BMP steganographic image.")
            elif not password:
                st.error("Password cannot be empty. Please enter the encryption password.")
            else:
                try:
                    with st.spinner("Extracting hidden payload and verifying authenticity..."):
                        record = recover_secret(image_bytes=image_bytes, password=password)
                    st.session_state["receiver_result"] = record
                except ImageVaultError as exc:
                    st.session_state["receiver_result"] = None
                    st.error(str(exc))
                except Exception as exc:
                    st.session_state["receiver_result"] = None
                    st.error(f"An unexpected error occurred during extraction/decryption: {exc}")

        st.caption(
            "Authentication tags and SHA-256 digests are verified automatically. "
            "Corrupted or incorrectly decrypted data is never displayed."
        )

    record = st.session_state.get("receiver_result")
    if record is not None:
        st.divider()
        st.subheader("3. Recovered Content")
        st.success("Payload extracted, authenticated, and SHA-256 integrity verified.")

        m1, m2 = st.columns([1, 2])
        m1.metric("Original Filename", record.filename)
        m2.metric("Recovered Size", format_bytes(len(record.content)))
        st.code(f"Verified SHA-256: {record.sha256}", language="text")

        st.download_button(
            label=f"Download {record.filename}",
            data=record.content,
            file_name=record.filename,
            mime="application/octet-stream",
            type="primary",
            use_container_width=True,
        )

        is_utf8, decoded_text = is_text_content(record.content)
        if is_utf8:
            language = detect_language(record.filename)
            st.markdown("**Preview of Recovered Code / Text**")
            st.code(decoded_text, language=language, line_numbers=True)
        else:
            st.info(
                "This file contains non-UTF-8 binary data. "
                "Use the download button above to save the exact recovered bytes."
            )


def main() -> None:
    st.set_page_config(
        page_title="ImageVault — Encrypted Image Steganography",
        page_icon="🔐",
        layout="wide",
    )
    _init_state()
    section = _render_sidebar()

    if section == SECTION_DASHBOARD:
        _render_dashboard()
    elif section == SECTION_SENDER:
        _render_sender()
    elif section == SECTION_RECEIVER:
        _render_receiver()


if __name__ == "__main__":
    main()
