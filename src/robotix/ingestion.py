"""Bounded, passive readers for the local M0 profile."""
import csv
import hashlib
import io
import os
import re
import stat
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import monotonic
from xml.etree.ElementTree import ParseError

from defusedxml.common import DefusedXmlException
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .contracts import Evidence


class ExtractedPages(list[str]):
    """Page positions match the PDF even when a page cannot be extracted."""

    def __init__(self):
        super().__init__()
        self.diagnostics: list[dict] = []
        self.focused_recovery: list[dict] = []


PAGE_ERRORS = (PyPdfError, ValueError, OSError, RecursionError, IndexError, TypeError, KeyError, OverflowError)
SHEET_ERRORS = (OSError, ValueError, zipfile.BadZipFile, DefusedXmlException, ParseError, SyntaxError,
                KeyError, IndexError, TypeError, OverflowError, RecursionError)
WORKBOOK_BYTES = 48 * 1024**2



@dataclass(frozen=True)
class LocalCorpus:
    root: Path
    max_files: int = 128
    max_bytes: int = 8 * 1024 * 1024
    max_pdf_bytes: int = 24 * 1024 * 1024
    max_pages: int = 64
    max_rows: int = 50_000
    max_workbook_expansion: int = 192 * 1024 * 1024
    max_sheets: int = 32
    layout_recovery: bool = False

    def discover(self, excluded: frozenset[str] = frozenset()) -> tuple[list[str], list[dict]]:
        paths, omissions = [], []
        entries = 0

        def visit(directory: int, prefix: str, depth: int) -> None:
            nonlocal entries
            with os.scandir(directory) as children:
                for child in children:
                    entries += 1
                    if entries > self.max_files:
                        raise ValueError("recursive article entry budget exceeded")
                    relative = prefix + child.name
                    if relative in excluded:
                        continue
                    if child.is_symlink():
                        omissions.append({"source": relative, "error": "symbolic link skipped"})
                    elif child.is_dir(follow_symlinks=False):
                        if depth >= 8:
                            raise ValueError("article directory depth budget exceeded")
                        nested = os.open(child.name, DIRECTORY_FLAGS, dir_fd=directory)
                        try:
                            visit(nested, relative + "/", depth + 1)
                        finally:
                            os.close(nested)
                    elif child.is_file(follow_symlinks=False):
                        Evidence(relative, "file", "0" * 64)
                        paths.append(relative)

        root = _open_directory(self.root)
        try:
            visit(root, "", 0)
        finally:
            os.close(root)
        return sorted(paths), sorted(omissions, key=lambda item: item["source"])

    def paths(self, suffix: str) -> list[str]:
        return [name for name in self.discover()[0] if Path(name).suffix.lower() == suffix]

    def is_pdf(self, name: str) -> bool:
        suffix = Path(name).suffix.casefold()
        if suffix:
            return suffix == ".pdf"
        try:
            with self.source(name) as source:
                return source.read(8).startswith(b"%PDF-")
        except OSError:
            return False

    @contextmanager
    def source(self, name: str):
        Evidence(name, "file", "0" * 64)
        if any(part in ("", ".", "..") for part in name.split("/")) or "\x00" in name:
            raise ValueError("invalid relative file path")
        root = _open_directory(self.root)
        try:
            for part in PurePosixPath(name).parts[:-1]:
                nested = os.open(part, DIRECTORY_FLAGS, dir_fd=root)
                os.close(root)
                root = nested
            with _open_regular(PurePosixPath(name).name, dir_fd=root) as source:
                yield source
        finally:
            os.close(root)

    def read(self, name: str, *, limit: int | None = None) -> tuple[bytes, str]:
        limit = self.max_bytes if limit is None else min(limit, self.max_bytes)
        with self.source(name) as source:
            data = source.read(limit + 1)
        if len(data) > limit:
            raise ValueError("file byte budget exceeded")
        return data, hashlib.sha256(data).hexdigest()

    def digest(self, name: str, limit: int) -> str:
        with self.source(name) as source:
            return _stream_digest(source, limit)

    def pages(self, name: str) -> tuple[ExtractedPages, str]:
        with self.source(name) as stream:
            digest = _stream_digest(stream, self.max_pdf_bytes)
            pages = self._extract_pages(stream)
            if _stream_digest(stream, self.max_pdf_bytes) != digest:
                raise ValueError("PDF changed while it was read")
        return pages, digest

    def _extract_pages(self, stream) -> ExtractedPages:
        pages = ExtractedPages()
        try:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise ValueError("encrypted PDF")
            available = len(reader.pages)
        except PAGE_ERRORS as error:
            raise ValueError(f"PDF could not be opened ({type(error).__name__})") from error
        characters = 0
        deadline = monotonic() + 25
        pages.available = available
        pages.title = None
        try:
            metadata = reader.metadata
            title = " ".join((metadata.title or "").split()) if metadata else ""
        except PAGE_ERRORS:
            title = ""
        layout_attempts = 0
        for index in range(min(available, self.max_pages)):
            state, error_type, text, strategy = "processed", None, "", "plain"
            if monotonic() > deadline:
                state, error_type = "omitted", "page_time_budget"
            else:
                try:
                    text = reader.pages[index].extract_text() or ""
                    if characters + len(text) > 512_000:
                        state, error_type, text = "omitted", "text_character_budget", ""
                    elif not text.strip():
                        state = "no_text"
                except PAGE_ERRORS as error:
                    state, error_type = "failed", type(error).__name__
                if self.layout_recovery and state in {"failed", "no_text"}:
                    if layout_attempts < 6 and characters < 512_000 and monotonic() < deadline:
                        layout_attempts += 1
                        strategy = "layout"
                        try:
                            alternate = reader.pages[index].extract_text(extraction_mode="layout") or ""
                            if alternate.strip() and monotonic() <= deadline and characters + len(alternate) <= 512_000:
                                state, error_type, text = "processed", None, alternate
                            else:
                                error_type = error_type or ("page_time_budget" if monotonic() > deadline else
                                                            "text_character_budget" if alternate.strip() else "no_embedded_text")
                        except PAGE_ERRORS as error:
                            error_type = error_type or type(error).__name__
                    elif state == "no_text":
                        error_type = "layout_retry_budget"
            characters += len(text)
            pages.append(text)
            details = {"page": index + 1, "state": state, "characters": len(text), "code": error_type}
            if self.layout_recovery:
                details["strategy"] = strategy
            pages.diagnostics.append(details)
        if self.layout_recovery and characters < 512_000 and (available > len(pages) or any(
                item["state"] != "processed" for item in pages.diagnostics)):
            self._recover_focused_pages(reader, pages, characters)
        if pages and 6 <= len(title) <= 250 and title in " ".join(pages[0].split()):
            pages.title = title
        return pages

    def _recover_focused_pages(self, reader, pages, characters):
        # Keep physical PDF page numbers even when the intervening text is unavailable.
        deadline = monotonic() + 6
        ceiling = min(pages.available, self.max_pages + 32)
        candidates = {}
        for page in pages:
            for match in re.finditer(r"\bPDF pages?\s+([0-9]{1,4})(?:\s*[-–]\s*([0-9]{1,4}))?\b", page, re.I):
                first = int(match[1])
                last = int(match[2]) if match[2] else first
                for number in range(max(first, 1), min(last, first + 3, ceiling) + 1):
                    candidates.setdefault(number, "explicit_pdf_page_reference")
        try:
            outline = list(reversed(reader.outline[:64]))
            for _ in range(64):
                if not outline or monotonic() >= deadline:
                    break
                item = outline.pop()
                if isinstance(item, list):
                    outline.extend(reversed(item[:64]))
                    continue
                if re.search(r"\b(?:methods|materials|results|supplement|table|figure|analysis)\b", getattr(item, "title", ""), re.I):
                    page = reader.get_destination_page_number(item)
                    if isinstance(page, int) and 0 <= page < ceiling:
                        candidates.setdefault(page + 1, "scientific_outline")
        except PAGE_ERRORS:
            # Bookmarks are advisory. Text locations and byte integrity remain authoritative.
            pages.focused_recovery.append({"reason": "outline_unavailable", "state": "failed"})
        selected = [(number, reason) for number, reason in candidates.items()
                    if number > len(pages) or pages.diagnostics[number - 1]["state"] != "processed"][:4]
        for number, reason in selected:
            if monotonic() >= deadline or characters >= 512_000:
                break
            diagnostic = {"page": number, "reason": reason, "state": "failed"}
            pages.focused_recovery.append(diagnostic)
            try:
                text = reader.pages[number - 1].extract_text() or ""
                mode = "plain"
                if not text.strip() and monotonic() < deadline:
                    text = reader.pages[number - 1].extract_text(extraction_mode="layout") or ""
                    mode = "layout"
            except PAGE_ERRORS as error:
                diagnostic["code"] = type(error).__name__
                continue
            if not text.strip() or characters + len(text) > 512_000 or monotonic() > deadline:
                diagnostic["code"] = "no_embedded_text" if not text.strip() else "focused_recovery_budget"
                continue
            while len(pages) < number:
                pages.append("")
                pages.diagnostics.append({"page": len(pages), "state": "omitted", "characters": 0, "code": "page_count_budget"})
            previous = pages.diagnostics[number - 1]
            pages[number - 1] = text
            characters += len(text)
            pages.diagnostics[number - 1] = {"page": number, "state": "processed", "characters": len(text), "code": None,
                                            "strategy": f"focused_{mode}", "previous": previous}
            diagnostic.update(state="processed", characters=len(text), strategy=mode)

    def rows(self, name: str) -> tuple[list[tuple[str, dict[str, str]]], str]:
        raw, digest = self.read(name)
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        fields = reader.fieldnames
        if not fields or len(set(fields)) != len(fields) or not set(COLUMNS) <= set(fields):
            raise ValueError("CSV lacks unique required columns")
        rows = []
        while True:
            start = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if len(rows) >= self.max_rows:
                raise ValueError("CSV row budget exceeded")
            if None in row or None in row.values():
                raise ValueError("CSV row does not match header")
            end = reader.line_num
            line = str(start) if start == end else f"{start}-{end}"
            rows.append((f"CSV physical row {line}", row))
        return rows, digest

    def table(self, name: str) -> tuple[list[tuple[str, dict[str, str]]], str]:
        suffix = Path(name).suffix.lower()
        if suffix == ".csv":
            return self.rows(name)
        if suffix == ".xlsx":
            return self.workbook_rows(name)
        raise ValueError("designated input must be CSV or XLSX")

    def workbook_rows(self, name: str) -> tuple[list[tuple[str, dict[str, str]]], str]:
        with self.workbook(name) as (workbook, digest):
            return self._read_worksheets(workbook), digest

    @contextmanager
    def workbook(self, name: str):
        try:
            with self.source(name) as source:
                digest = _stream_digest(source, WORKBOOK_BYTES)
                with zipfile.ZipFile(source) as archive:
                    members = archive.infolist()
                    if (
                        len(members) > 256
                        or len({member.filename.casefold() for member in members}) != len(members)
                        or sum(member.file_size for member in members) > self.max_workbook_expansion
                        or any(
                            member.flag_bits & 1
                            or "vbaproject" in member.filename.casefold()
                            or member.filename.casefold().startswith("xl/externallinks/")
                            or member.filename.startswith("/")
                            or ".." in PurePosixPath(member.filename).parts
                            or "\\" in member.filename
                            for member in members
                        )
                    ):
                        raise ValueError("workbook exceeds container policy")
                workbook = load_workbook(source, read_only=True, data_only=False, keep_links=False)
                try:
                    if len(workbook.worksheets) > self.max_sheets:
                        raise ValueError("workbook sheet budget exceeded")
                    yield workbook, digest
                finally:
                    workbook.close()
                if _stream_digest(source, WORKBOOK_BYTES) != digest:
                    raise ValueError("workbook changed while it was read")
        except ValueError:
            raise
        except (InvalidFileException, *SHEET_ERRORS) as error:
            raise ValueError(f"XLSX could not be read ({type(error).__name__})") from error

    def _read_worksheets(self, workbook) -> list[tuple[str, dict[str, str]]]:
        if len(workbook.worksheets) > self.max_sheets:
            raise ValueError("workbook sheet budget exceeded")
        rows = []
        scanned = 0
        for sheet in workbook.worksheets:
            sheet.reset_dimensions()
            cells = sheet.iter_rows(max_col=64)
            heading = next(cells, ())
            headers = [cell.value for cell in heading]
            if not set(COLUMNS) <= set(headers):
                continue
            if any(headers.count(column) != 1 for column in COLUMNS):
                raise ValueError("workbook has duplicate required columns")
            positions = {column: headers.index(column) for column in COLUMNS}
            for line, record in enumerate(cells, 2):
                scanned += 1
                if scanned > self.max_rows:
                    raise ValueError("workbook row budget exceeded")
                fields = {column: record[index] for column, index in positions.items()}
                if all(cell.value is None for cell in fields.values()):
                    continue
                if any(cell.data_type in ("f", "e") or cell.value is None for cell in fields.values()):
                    raise ValueError("workbook operand fields must be literal and complete")
                rows.append((
                    f"XLSX sheet {sheet.title!r}, row {line}",
                    {column: str(cell.value) for column, cell in fields.items()},
                ))
        return rows


def _stream_digest(source, limit: int) -> str:
    if os.fstat(source.fileno()).st_size > limit:
        raise ValueError("file byte budget exceeded")
    source.seek(0)
    digest = hashlib.sha256()
    size = 0
    while block := source.read(1024**2):
        size += len(block)
        if size > limit:
            raise ValueError("file byte budget exceeded")
        digest.update(block)
    source.seek(0)
    return digest.hexdigest()


COLUMNS = ("metric", "population", "comparison", "unit", "baseline", "follow_up")


DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _open_directory(path: Path) -> int:
    absolute = Path(os.path.abspath(path))
    fd = os.open(absolute.anchor, DIRECTORY_FLAGS)
    try:
        for part in absolute.parts[1:]:
            nested = os.open(part, DIRECTORY_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = nested
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_regular(path: str, *, dir_fd: int):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("source must be a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
