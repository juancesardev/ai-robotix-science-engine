"""Read tabular observations without assigning scientific meaning to headers."""
import csv
import io
from itertools import islice
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from openpyxl.utils import get_column_letter

from .ingestion import LocalCorpus, SHEET_ERRORS, WORKBOOK_BYTES

TABULAR_SUFFIXES = frozenset({".csv", ".xlsx", ".xls", ".rda", ".rdata", ".rds"})


@dataclass(frozen=True)
class Row:
    number: int
    locator: str
    values: tuple[str, ...]
    invalid: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Table:
    path: str
    sha256: str
    sheet: str | None
    headers: tuple[str, ...]
    rows: tuple[Row, ...]
    format: str = "csv"
    complete: bool = True
    source_rows: int | None = None
    source_columns: int | None = None
    header_rows: tuple[int, ...] = ()
    titles: tuple[str, ...] = ()
    column_types: tuple[str, ...] = ()
    diagnostic: str | None = None
    row_names_present: bool | None = None
    header_levels: tuple[tuple[str, ...], ...] = ()

    def cell(self, row: Row, index: int) -> str:
        if self.format in {"xlsx", "xls"}:
            return f"{row.locator}, cell {get_column_letter(index + 1)}{row.number}"
        return f"{row.locator}, column {index + 1} ({self.headers[index]})"


def read_tables(corpus: LocalCorpus, path: str) -> list[Table]:
    suffix = Path(path).suffix.casefold()
    if suffix == ".csv":
        return [_csv(corpus, path)]
    if suffix in TABULAR_SUFFIXES - {".csv", ".xlsx"}:
        return _optional(corpus, path, suffix)
    with corpus.workbook(path) as (workbook, digest):
        deadline = monotonic() + 40
        return [_worksheet(corpus, path, digest, sheet, deadline) for sheet in workbook.worksheets]


def _headings(preview):
    """Locate a bounded label region, retaining title and header coordinates."""
    titles = []
    for i, cells in enumerate(preview):
        populated = [(j, cell.value) for j, cell in enumerate(cells) if cell.value is not None]
        if not populated:
            continue
        if len(populated) == 1 and isinstance(populated[0][1], str):
            # A one-column dataset has observations in the same column below.
            following = next((row for row in preview[i + 1:] if any(c.value is not None for c in row)), ())
            if not following or sum(c.value is not None for c in following) != 1 or not isinstance(
                following[populated[0][0]].value, (int, float)
            ):
                titles.append(str(populated[0][1])[:200])
                continue
        if not all(isinstance(value, str) and cells[j].data_type == "s" for j, value in populated):
            break
        labels = tuple(_value(cell.value).strip() for cell in cells)
        next_row = preview[i + 1] if i + 1 < len(preview) else ()
        next_labels = tuple(_value(cell.value).strip() for cell in next_row)
        if any(next_labels[j] and not labels[j] for j in range(len(next_labels))) and all(
            cell.value is None or cell.data_type == "s" for cell in next_row
        ):
            # Sparse group labels above a denser header are useful for discovery.
            # Their structure is unconfirmed, so they cannot define operands.
            return i + 2, next_labels, tuple(titles), (i + 1, i + 2)
        return i + 1, labels, tuple(titles), (i + 1,)
    return 0, (), tuple(titles), ()


def _worksheet(corpus: LocalCorpus, path: str, digest: str, sheet, deadline: float) -> Table:
    source_rows, source_columns = sheet.max_row, sheet.max_column
    rows, headers, titles, header_rows, header_levels = [], (), (), (), ()
    diagnostic = None
    seen = 0
    try:
        if monotonic() > deadline:
            raise TimeoutError
        sheet.reset_dimensions()
        stream = sheet.iter_rows(max_col=65)
        preview = list(islice(stream, 16))
        header_end, labels, titles, header_rows = _headings(preview)
        width = max((i + 1 for i, value in enumerate(labels) if value), default=0)
        if not width:
            diagnostic = "header_not_identified" if titles or any(any(c.value is not None for c in row) for row in preview) else "empty_sheet"
        else:
            headers = labels[:width]
            if len(header_rows) > 1:
                diagnostic = "tiered_header_needs_review"
                header_levels = tuple(tuple(_value(preview[row-1][i].value).strip() for row in header_rows)
                                      for i in range(min(64, width)))
            elif width > 64 or (source_columns or 0) > 64:
                diagnostic = "column_budget"
            elif len(set(headers)) != len(headers) or not all(headers):
                diagnostic = "ambiguous_header"
            row_limit = min(24_000, corpus.max_rows)
            stored_limit = max(1, min(row_limit, 12_000, 48_000 // width))
            stored_characters = 0
            for number, record in enumerate(_remaining_rows(preview, stream, header_end), header_end + 1):
                if number > row_limit + header_end or monotonic() > deadline:
                    diagnostic = "sheet_scan_budget"
                    break
                seen = number
                if any(cell.value is not None for cell in record[width:]):
                    diagnostic = diagnostic or "irregular_region"
                if len(rows) >= stored_limit:
                    diagnostic = diagnostic or "row_sample_budget"
                    continue
                values = tuple(_value(cell.value) for cell in record[:width])
                stored_characters += sum(map(len, values))
                if stored_characters > 1_000_000:
                    diagnostic = diagnostic or "cell_text_budget"
                    break
                if any(values):
                    invalid = frozenset(i for i, cell in enumerate(record[:width]) if cell.data_type in {"f", "e"})
                    rows.append(Row(number, f"XLSX sheet {sheet.title!r}, row {number}", values, invalid))
    except SHEET_ERRORS as error:
        diagnostic = "sheet_time_budget" if isinstance(error, TimeoutError) else f"sheet_read_{type(error).__name__}"
    return Table(path, digest, sheet.title, headers, tuple(rows), "xlsx", diagnostic is None,
                 max(source_rows or 0, seen) or None, source_columns, header_rows, titles, diagnostic=diagnostic,
                 header_levels=header_levels)


def _remaining_rows(preview, stream, header_end):
    yield from preview[header_end:]
    yield from stream


def _optional(corpus: LocalCorpus, path: str, suffix: str) -> list[Table]:
    digest = corpus.digest(path, WORKBOOK_BYTES)
    with TemporaryDirectory(prefix="robotix-codec-") as working:
        source = Path(working) / f"source{suffix}"
        with corpus.source(path) as stream, source.open("wb") as output:
            remaining = WORKBOOK_BYTES
            while block := stream.read(min(1024**2, remaining + 1)):
                remaining -= len(block)
                if remaining < 0:
                    raise ValueError("optional table codec file budget exceeded")
                output.write(block)
        if LocalCorpus(source.parent).digest(source.name, WORKBOOK_BYTES) != digest:
            raise ValueError("optional table source changed while it was read")
        env = {"LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        out = Path(working) / "decoded.json"
        try:
            with out.open("wb") as stream:
                subprocess.run(
                    [sys.executable, "-I", "-m", "robotix.legacy_reader", suffix[1:], str(source), str(corpus.max_rows)],
                    stdout=stream, stderr=subprocess.DEVNULL, cwd=working, env=env,
                    timeout=18 if suffix == ".xls" else 24, check=True,
                )
            documents = json.loads(out.read_bytes())
        except subprocess.TimeoutExpired as error:
            raise ValueError("optional table codec wall-clock limit") from error
        except subprocess.CalledProcessError as error:
            states = {3: "missing optional dependency", 4: "memory limit", 5: "decode or resource failure"}
            reason = (f"terminated with signal {-error.returncode}" if error.returncode < 0
                      else states.get(error.returncode, "unexpected decoder failure"))
            raise ValueError(f"optional table codec: {reason}") from error
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("optional table codec emitted an invalid result") from error
    format_name = suffix[1:]
    tables = []
    for document in documents:
        name = document["name"]
        headers = tuple(map(str, document["headers"]))
        start = 2 if format_name == "xls" else 1
        location = f"XLS sheet {name!r}" if format_name == "xls" else f"R object {name!r}"
        rows = tuple(
            Row(number, f"{location}, row {number}", tuple(map(_value, values)))
            for number, values in enumerate(document["data"], start)
        )
        tables.append(Table(
            path, digest, name, headers, rows, format_name,
            document.get("complete", True), document.get("source_rows"), document.get("source_columns"),
            (1,) if format_name == "xls" else (), column_types=tuple(document.get("types", [])),
            diagnostic=document.get("diagnostic"), row_names_present=document.get("row_names_present"),
        ))
    return tables


def _value(value) -> str:
    return "" if value is None else str(value)


def _csv(corpus: LocalCorpus, path: str) -> Table:
    raw, digest = corpus.read(path)
    text = raw.decode("utf-8-sig")
    first = text.split("\n", 1)[0]
    if not first.strip():
        raise ValueError("CSV header missing")
    try:
        dialect = csv.Sniffer().sniff(first, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text, newline=""), dialect, strict=True)
    headers = tuple(next(reader))
    last_header_line = reader.line_num
    if not 1 <= len(headers) <= 64:
        raise ValueError("CSV header width exceeds profile")
    rows = []
    while True:
        start = reader.line_num + 1
        values = next(reader, None)
        if values is None:
            break
        if start > corpus.max_rows + 1:
            raise ValueError("CSV physical row budget exceeded")
        if not values:
            continue
        if len(values) != len(headers):
            raise ValueError("CSV row does not match header")
        end = reader.line_num
        if end > corpus.max_rows + 1:
            raise ValueError("CSV physical row budget exceeded")
        location = str(start) if end == start else f"{start}-{end}"
        rows.append(Row(start, f"CSV physical row {location}", tuple(values)))
    return Table(path, digest, None, headers, tuple(rows), header_rows=(last_header_line,))
