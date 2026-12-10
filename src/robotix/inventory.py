"""Local source inventory and conservative cross-study matching."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from decimal import Decimal
from pathlib import Path

from .observations import TABULAR_SUFFIXES, Table
from .prose import NUMBER
from .retrieval import key

CODE = {".r", ".py", ".ipynb", ".rmd", ".qmd", ".do", ".jl", ".m", ".sas", ".sps", ".sh", ".sql"}
DOCUMENTS = {".rd", ".md", ".txt", ".docx", ".rtf", ".html", ".tex"}
DATA = TABULAR_SUFFIXES | {".tsv", ".dta", ".sav", ".parquet", ".json", ".zip", ".gz"}


def _fingerprint(table: Table) -> str | None:
    """Order-insensitive full-table identity with headers and cell strings preserved."""
    if not table.complete or not table.rows or any(row.invalid for row in table.rows) or table.format == "xls":
        return None
    headers = tuple(value.strip() for value in table.headers)
    if not all(headers) or len(set(headers)) != len(headers):
        return None
    order = sorted(range(len(headers)), key=headers.__getitem__)
    headings = [headers[i] for i in order]
    rows = sorted(tuple(row.values[i].strip() for i in order) for row in table.rows)
    payload = json.dumps([headings, rows], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _quality(table: Table) -> dict:
    identifiers = [i for i, name in enumerate(table.headers) if key(name) == "id" or key(name).endswith(" id")]
    rows = [tuple(value.strip() for value in row.values) for row in table.rows]
    ids = [row[identifiers[0]] for row in rows] if len(identifiers) == 1 else []
    validated = (
        table.complete and len(rows) >= 4 and len(rows) <= 1024 and len(table.headers) >= 3 and bool(ids)
        and all(ids) and len(set(ids)) == len(ids) and table.format != "xls"
        and not any(row.invalid for row in table.rows)
    )
    missing = {"", "na", "n/a", "nan", "missing"}
    result = {
        "missing_cells": sum(value.casefold() in missing for row in rows for value in row),
        "invalid_cells": sum(len(row.invalid) for row in table.rows),
        "duplicate_rows": len(rows) - len(set(rows)),
        "duplicate_nonempty_ids": sum(count - 1 for item, count in Counter(ids).items() if item),
    }
    outliers = {}
    if len(rows) <= 5000:
        for i, name in enumerate(table.headers):
            if i in identifiers:
                continue
            values = [row[i] for row in rows if row[i].casefold() not in missing]
            if len(values) < 8 or not all(re.fullmatch(NUMBER, value) for value in values):
                continue
            ordered = sorted(map(Decimal, values))
            q1, q3 = ordered[(len(ordered)-1)//4], ordered[3*(len(ordered)-1)//4]
            width = q3 - q1
            if width:
                count = sum(item < q1 - 3*width or item > q3 + 3*width for item in ordered)
                if count:
                    outliers[name] = count
    result["numeric_screen"] = {"status": "screened" if len(rows) <= 5000 else "row_limit", "outside_three_iqr": outliers}
    headings = tuple(key(name) for name in table.headers)
    if validated and all(headings) and len(set(headings)) == len(headings):
        idx = sorted(range(len(headings)), key=headings.__getitem__)
        schema = tuple(headings[i] for i in idx)
        result["row_overlap_profile"] = {
            "schema": hashlib.sha256(json.dumps(schema, ensure_ascii=False).encode()).hexdigest(),
            "rows": sorted({
                hashlib.sha256(json.dumps([row[i] for i in idx], ensure_ascii=False).encode()).hexdigest()
                for row in rows
            }),
        }
    return result


def describe_sources(paths: list[str], tables: list[Table], pdfs: list[str] | None = None) -> dict:
    indexed = defaultdict(list)
    for table in tables:
        indexed[table.path].append({
            "sheet": table.sheet, "rows": len(table.rows), "columns": len(table.headers),
            "source_sha256": table.sha256, "complete_table_sha256": _fingerprint(table),
            "quality": _quality(table),
            "status": "indexed" if table.complete else "partial" if table.headers else "not_indexed",
            "diagnostic": table.diagnostic, "source_rows": table.source_rows, "source_columns": table.source_columns,
            "header_rows": list(table.header_rows), "titles": list(table.titles), "column_types": list(table.column_types),
            "row_names_present": table.row_names_present,
            "formula_and_error_cells": sum(len(row.invalid) for row in table.rows),

        })
    if pdfs is None:
        pdfs = [item for item in paths if Path(item).suffix.casefold() == ".pdf"]
    return {
        "papers": pdfs,
        "documents": [{"path": item, "status": "present_not_interpreted"} for item in paths
                      if Path(item).suffix.casefold() in DOCUMENTS],
        "unclassified": [item for item in paths if item not in pdfs and Path(item).suffix.casefold() not in DATA | CODE | DOCUMENTS],

        "data": [{
            "path": item, "status": ("indexed" if all(t["status"] == "indexed" for t in indexed[item]) else
                       "partial" if any(t["status"] != "not_indexed" for t in indexed[item]) else "present_not_indexed")
                       if item in indexed else "present_not_indexed",
            "tables": indexed.get(item, []),
        } for item in paths if Path(item).suffix.casefold() in DATA],
        "code": [{"path": item, "status": "present_not_executed"}
                 for item in paths if Path(item).suffix.casefold() in CODE],
    }


def cross_study(articles: dict[str, dict]) -> dict:
    reused = defaultdict(list)
    claims = defaultdict(list)
    overlap = defaultdict(list)
    remaining_profiles = 192
    omitted_profiles = 0
    for article, report in articles.items():
        hashes = {}
        for file in report.get("inventory", {}).get("data", []):
            for table in file["tables"]:
                profile = table.get("quality", {}).get("row_overlap_profile")
                if profile:
                    if remaining_profiles:
                        overlap[profile["schema"]].append((
                            article, file["path"], table["sheet"], set(profile["rows"]),
                        ))
                        remaining_profiles -= 1
                    else:
                        omitted_profiles += 1
                if digest := table["complete_table_sha256"]:
                    locator = (file["path"], table["sheet"])
                    hashes[locator] = digest
                    reused[digest].append({
                        "article": article, "path": file["path"], "sheet": table["sheet"],
                        "source_sha256": table["source_sha256"],
                    })
        for finding in report.get("findings", []):
            calculation, claim = finding["calculation"], finding["claim"]
            if not calculation or not finding["operands"] or finding["level"] in {None, "aggregate recalculation"}:
                continue
            if calculation.get("comparison_operator", "=") != "=" or "upper" in calculation:
                continue
            inputs = {(item["path"], item["sheet"]) for item in finding["operands"] if "sheet" in item}
            if len(inputs) != 1 or (digest := hashes.get(next(iter(inputs)))) is None:
                continue
            context = tuple(claim.get(key) for key in (
                "operation", "metric", "predictor", "group", "second_group", "category", "denominator",
                "null_value", "known_sigma", "baseline", "follow_up", "aggregation", "direction", "metric_unit",
                "control", "at_time", "alternative",
            ))
            value = Decimal(claim["reported"])
            radius = Decimal(calculation["absolute_tolerance"])
            claims[(digest, context, calculation["unit"])].append((
                value - radius, value + radius,
                {"article": article, "claim": claim["text"], "citation": claim["evidence"]},
            ))
    findings = []
    for (digest, context, unit), values in claims.items():
        if len({item["article"] for _, _, item in values}) < 2:
            continue
        low, high = max(values, key=lambda item: item[0]), min(values, key=lambda item: item[1])
        if low[0] > high[1] and low[2]["article"] != high[2]["article"]:
            findings.append({"table_sha256": digest, "operation": context[0], "unit": unit,
                             "reason": "Disjoint printed values for a matching table and method context.",
                             "sources": [high[2], low[2]]})
    partial = []
    for schema, candidates in sorted(overlap.items()):
        for left, right in combinations(candidates, 2):
            if left[0] == right[0] or left[3] == right[3]:
                continue
            shared = len(left[3] & right[3])
            if shared >= 3 and shared / min(len(left[3]), len(right[3])) >= 0.20:
                partial.append({
                    "schema_sha256": schema, "shared_rows": shared,
                    "jaccard": round(shared / len(left[3] | right[3]), 6),
                    "sources": [{"article": item[0], "path": item[1], "sheet": item[2], "rows": len(item[3])}
                                for item in (left, right)],
                })
    return {
        "partial_table_overlap": partial,
        "overlap_profiles_omitted": omitted_profiles,
        "possible_data_reuse": [{"table_sha256": digest, "sources": sources} for digest, sources in sorted(reused.items())
                                if len({item["article"] for item in sources}) >= 2],
        "inconsistent_reports": findings,
        "scope": "Exact complete-table and matching-schema row fingerprints flag candidates for review. Theme similarity cannot establish reuse or misconduct.",
    }
