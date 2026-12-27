"""Entry point: validate by content (not extension), dispatch to the right parser."""
import io
import zipfile
import zlib

from app.config import Settings
from app.errors import CvNoText, CvUnreadable, FileTooLarge, UnsupportedMedia, ZipBomb
from app.parsing.docx_parser import parse_docx
from app.parsing.pdf import parse_pdf
from app.parsing.types import ParsedCv

MIN_TOTAL_CHARS = 80
MAX_DOCX_ENTRIES = 200  # guard against archives with excessive member counts
MAX_DOCX_ENTRY_UNCOMPRESSED = 15 * 1024 * 1024  # 15 MB per extracted XML member
MAX_DOCX_UNCOMPRESSED = 25 * 1024 * 1024  # 25 MB total extracted XML (1 GB container budget)
MAX_DOCX_RATIO = 100  # compressed archive -> uncompressed XML (bomb guard)
_CHUNK_BYTES = 64 * 1024


def _check_docx_size(z: zipfile.ZipFile, data: bytes) -> None:
    """Reject a DOCX zip bomb by counting the bytes that actually decompress, never the declared sizes.

    A central-directory `file_size` is attacker-controlled, so it cannot be trusted as a limit. Each member is
    streamed in chunks and entry count / per-entry / total caps are enforced; the read stops as soon as any cap
    is crossed, so memory stays bounded by the chunk size. A member that cannot be decompressed (bad CRC,
    corrupt deflate stream) is not a CV either and is rejected as unreadable.
    """
    infos = z.infolist()
    if len(infos) > MAX_DOCX_ENTRIES:
        raise ZipBomb(f"A DOCX with more than {MAX_DOCX_ENTRIES} archive entries cannot be a CV.")
    total = 0
    try:
        for info in infos:
            entry_total = 0
            with z.open(info) as member:
                while chunk := member.read(_CHUNK_BYTES):
                    entry_total += len(chunk)
                    total += len(chunk)
                    if entry_total > MAX_DOCX_ENTRY_UNCOMPRESSED:
                        raise ZipBomb("A single DOCX entry exceeds 15 MB of extracted content.")
                    if total > MAX_DOCX_UNCOMPRESSED:
                        raise ZipBomb("A DOCX with more than 25 MB of extracted content cannot be a CV.")
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
        raise CvUnreadable("The DOCX archive is corrupt or uses an unsupported compression method.") from exc
    if total / len(data) > MAX_DOCX_RATIO:
        raise ZipBomb("The DOCX compresses more than 100x, which is not a real CV.")


def detect_type(data: bytes) -> str:
    if b"%PDF" in data[:1024]:
        return "pdf"
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if "word/document.xml" in z.namelist():
                    _check_docx_size(z, data)  # may raise ZipBomb (zip bomb)
                    return "docx"
        except zipfile.BadZipFile:
            pass  # a zip that is not a DOCX falls through to "zip"
        except (ZipBomb, CvUnreadable):
            raise  # do not mask the bomb guard or a corrupt member as an unsupported type
        return "zip"
    if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "doc"
    return "unknown"


def parse_cv(data: bytes, settings: Settings) -> ParsedCv:
    if len(data) > settings.max_upload_bytes:
        raise FileTooLarge(f"Maximum upload size is {settings.max_upload_bytes // (1024 * 1024)} MB.")
    kind = detect_type(data)
    if kind == "doc":
        raise UnsupportedMedia("Legacy .doc files are not supported. Save the CV as PDF or DOCX.")
    if kind not in ("pdf", "docx"):
        raise UnsupportedMedia("Only PDF and DOCX files are supported.")
    parsed = parse_pdf(data, settings) if kind == "pdf" else parse_docx(data)
    if len(parsed.text.strip()) < MIN_TOTAL_CHARS:
        raise CvNoText("No readable text was found. Upload a clearer or text-based file.")
    return parsed
