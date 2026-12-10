"""Bounded subprocess for optional passive XLS and R data codecs."""
import json
from itertools import islice
import resource
import sys


def _xls(path: str, rows: int) -> list[dict]:
    import xlrd

    workbook = xlrd.open_workbook(path, on_demand=True)
    if workbook.nsheets > 32:
        raise ValueError("XLS sheet budget exceeded")
    result = []
    try:
        for sheet in workbook.sheets():
            if not sheet.nrows:
                continue
            rows -= sheet.nrows - 1
            if sheet.ncols > 64 or rows < 0:
                raise ValueError("XLS row/column budget exceeded")
            result.append({
                "name": sheet.name, "headers": sheet.row_values(0),
                "data": [sheet.row_values(i) for i in range(1, sheet.nrows)],
            })
        return result
    finally:
        workbook.release_resources()


def _r(path: str, rows: int) -> list[dict]:
    import pyreadr

    contents = pyreadr.read_r(path)
    if len(contents) > 32:
        raise ValueError("R object budget exceeded")
    result = []
    remaining_chars = 2_000_000
    remaining_cells = 192_000
    # Reserve part of the budget for each remaining object, including objects
    # encountered after a large frame. Preserve decoder order and exact row numbers.
    for ordinal, (name, frame) in enumerate(contents.items()):
        remaining = len(contents) - ordinal
        columns = len(frame.columns)
        width = max(1, min(columns, 64))
        limit = min(rows, 12_000, 48_000 // width, remaining_cells // (width * remaining))
        data = []
        characters = 0
        for row in islice(frame.itertuples(index=False, name=None), limit):
            values = [str(v) if v is not None else "" for v in row[:64]]
            width_chars = sum(map(len, values))
            if characters + width_chars > min(1_000_000, remaining_chars // remaining):
                break
            characters += width_chars
            data.append(values)
        remaining_chars -= characters
        remaining_cells -= len(data) * width
        complete = len(data) == len(frame) and columns <= 64
        labels = frame.columns[:64]
        result.append({
            "name": "RDS" if name is None else str(name), "headers": [str(v) for v in labels],
            "data": data, "source_rows": len(frame), "source_columns": columns,
            "complete": complete, "diagnostic": None if complete else "object_sample_budget",
            "types": [str(dtype) for dtype in frame.dtypes[:64]],
            "row_names_present": type(frame.index).__name__ != "RangeIndex" or frame.index.name is not None,
        })
    return result


def main() -> None:
    format_name, filename, max_rows = sys.argv[1:]
    if format_name not in {"xls", "rda", "rdata", "rds"}:
        raise SystemExit(5)
    is_excel = format_name == "xls"
    _limit(resource.RLIMIT_CPU, 8 if is_excel else 14)
    _limit(resource.RLIMIT_AS, (1536 if is_excel else 2048) * 1024**2)
    _limit(resource.RLIMIT_FSIZE, 24 * 1024**2)
    handler = _xls if is_excel else _r
    try:
        print(json.dumps(handler(filename, int(max_rows)), allow_nan=False, ensure_ascii=False))
    except ImportError:
        raise SystemExit(3) from None
    except MemoryError:
        raise SystemExit(4) from None
    except (ValueError, OSError, RuntimeError, AttributeError):
        raise SystemExit(5) from None


def _limit(kind, maximum):
    _, inherited = resource.getrlimit(kind)
    ceiling = min(maximum, inherited) if inherited != resource.RLIM_INFINITY else maximum
    resource.setrlimit(kind, (ceiling, ceiling))


if __name__ == "__main__":
    main()
