"""Blob storage, media-type detection and video processing for the content store."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("clef_server.store.media")

# Kinds a record can have. "file" covers everything else (PDF, archives...) until it gets a kind.
KINDS = ("text", "image", "audio", "video", "video_frame", "file")

_MAGIC: list[tuple[bytes, int, str]] = [
    (b"\x89PNG\r\n\x1a\n", 0, "image/png"),
    (b"\xff\xd8\xff", 0, "image/jpeg"),
    (b"GIF8", 0, "image/gif"),
    (b"BM", 0, "image/bmp"),
    (b"%PDF", 0, "application/pdf"),
    (b"fLaC", 0, "audio/flac"),
    (b"OggS", 0, "audio/ogg"),
    (b"ID3", 0, "audio/mpeg"),
    (b"\x1a\x45\xdf\xa3", 0, "video/webm"),
]


def sniff_mime(head: bytes) -> str | None:
    for magic, offset, mime in _MAGIC:
        if head[offset:offset + len(magic)] == magic:
            return mime
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video/x-msvideo"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"M4A ", b"M4B "):
            return "audio/mp4"
        if brand in (b"heic", b"heix", b"mif1"):
            return "image/heic"
        if brand == b"qt  ":
            return "video/quicktime"
        return "video/mp4"
    if len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "audio/mpeg"
    return None


def resolve_mime(declared: str | None, name: str | None, head: bytes) -> str:
    """Trust the bytes first, then a specific declared type, then the file extension."""
    sniffed = sniff_mime(head)
    if sniffed:
        return sniffed
    if declared and declared not in ("application/octet-stream", ""):
        return declared.split(";")[0].strip().lower()
    if name:
        guessed, _ = mimetypes.guess_type(name)
        if guessed:
            return guessed
    try:
        head.decode("utf-8")
        return "text/plain"
    except UnicodeDecodeError:
        return "application/octet-stream"


def kind_for(mime: str, requested: str | None = None) -> str:
    if requested in KINDS:
        return requested
    major = mime.split("/")[0]
    if major in ("image", "audio", "video", "text"):
        return major
    if mime in ("application/json", "application/xml", "application/x-ndjson"):
        return "text"
    return "file"


EXT_OVERRIDES = {"image/jpeg": ".jpg", "audio/mpeg": ".mp3", "audio/wav": ".wav", "video/mp4": ".mp4",
                 "text/plain": ".txt", "audio/mp4": ".m4a", "video/quicktime": ".mov"}


def ext_for(mime: str, name: str | None) -> str:
    if name and Path(name).suffix and len(Path(name).suffix) <= 8:
        return Path(name).suffix.lower()
    return EXT_OVERRIDES.get(mime) or mimetypes.guess_extension(mime) or ".bin"


# --------------------------------------------------------------------------- blobs


class BlobWriter:
    """Streams one upload to a temp file, hashing as it goes; ``finish`` files it by content hash."""

    def __init__(self, store_dir: Path, max_bytes: int) -> None:
        self.store_dir = store_dir
        self.max_bytes = max_bytes
        tmp_dir = store_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(dir=tmp_dir, prefix="upload-")
        self.tmp = Path(path)
        self.file = os.fdopen(fd, "wb")
        self.hash = hashlib.sha256()
        self.size = 0
        self.head = b""

    def write(self, data: bytes) -> None:
        self.size += len(data)
        if self.size > self.max_bytes:
            raise ValueError(f"record is larger than CLEF_STORE_MAX_RECORD_BYTES ({self.max_bytes} bytes)")
        if len(self.head) < 64:
            self.head += data[:64 - len(self.head)]
        self.hash.update(data)
        self.file.write(data)

    def finish(self, ext: str) -> tuple[str, str, int]:
        """Returns (relative blob path, sha256, size). Identical content is stored once."""
        self.file.close()
        sha = self.hash.hexdigest()
        rel = Path("blobs") / sha[:2] / f"{sha}{ext}"
        dest = self.store_dir / rel
        if dest.exists():
            self.tmp.unlink(missing_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(self.tmp, dest)
        return rel.as_posix(), sha, self.size

    def discard(self) -> None:
        try:
            self.file.close()
        finally:
            self.tmp.unlink(missing_ok=True)


def store_bytes(store_dir: Path, data: bytes, ext: str, max_bytes: int) -> tuple[str, str, int]:
    writer = BlobWriter(store_dir, max_bytes)
    try:
        writer.write(data)
        return writer.finish(ext)
    except BaseException:
        writer.discard()
        raise


# --------------------------------------------------------------------------- video


def find_ffmpeg(configured: str | None = None) -> str | None:
    if configured:
        return configured if Path(configured).exists() or shutil.which(configured) else None
    try:
        import imageio_ffmpeg  # bundles a static ffmpeg build for Windows

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        pass
    return shutil.which("ffmpeg")


@dataclass
class Extracted:
    frames: list[tuple[Path, float]] = field(default_factory=list)  # (jpeg, seconds)
    audio: Path | None = None
    workdir: Path | None = None
    notes: list[str] = field(default_factory=list)

    def cleanup(self) -> None:
        if self.workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def extract_video(ffmpeg: str, video: Path, *, interval_s: float, max_frames: int, frames: bool,
                  audio: bool, tmp_root: Path) -> Extracted:
    """Pull stills every ``interval_s`` seconds and the soundtrack (16 kHz mono WAV)."""
    tmp_root.mkdir(parents=True, exist_ok=True)
    out = Extracted(workdir=Path(tempfile.mkdtemp(dir=tmp_root, prefix="video-")))
    if frames and max_frames > 0:
        pattern = out.workdir / "frame_%05d.jpg"
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
               # one frame at 0 s, then the first frame at least interval_s after the last one kept
               "-vf", f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval_s:g})',"
                      "scale='min(1280,iw)':-2",
               "-fps_mode", "vfr", "-frames:v", str(max_frames), "-q:v", "3", str(pattern)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=900, creationflags=_NO_WINDOW)
        if result.returncode != 0:
            out.notes.append(f"frame extraction failed: {result.stderr.strip()[-300:]}")
        files = sorted(out.workdir.glob("frame_*.jpg"))
        out.frames = [(path, round(i * interval_s, 3)) for i, path in enumerate(files)]
    if audio:
        wav = out.workdir / "audio.wav"
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video), "-vn",
               "-ac", "1", "-ar", "16000", "-f", "wav", str(wav)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=900, creationflags=_NO_WINDOW)
        if result.returncode == 0 and wav.exists() and wav.stat().st_size > 1024:
            out.audio = wav
        else:
            message = result.stderr.strip()
            if "does not contain any stream" in message or "matches no streams" in message or not message:
                out.notes.append("video has no audio track")
            else:
                out.notes.append(f"audio extraction failed: {message[-300:]}")
    return out


def image_size(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return {"width": image.width, "height": image.height}
    except Exception:  # noqa: BLE001
        return {}
