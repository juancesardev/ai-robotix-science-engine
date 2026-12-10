"""Discover local provenance and column declarations without trusting them as independent evidence."""
import csv
from dataclasses import asdict, dataclass, replace
from io import StringIO
from pathlib import Path, PurePosixPath
import re

from .contracts import Evidence
from .ingestion import LocalCorpus, WORKBOOK_BYTES
from .evidence_policy import exclusion_label
from .retrieval import key

KINDS = {
    "article pdf": "article", "correction pdf": "correction", "extract from publication": "published_result",
    "author workbook": "author_workbook", "processed study data": "processed",
    "corrigendum": "correction", "erratum": "correction", "correction": "correction",
    "publisher correction": "correction", "author correction": "correction",
    "retraction pdf": "retraction", "retraction notice": "retraction", "retraction": "retraction",
    "external review": "external_review", "third party evaluation": "external_review",
    "peer review report": "external_review", "external evaluation": "external_review",
    "external reanalysis": "external_reanalysis", "third party reanalysis": "external_reanalysis",
    "independent reanalysis": "external_reanalysis",
    "data documentation": "method_documentation", "author supplementary table": "supplement",
    "primary observations": "claimed_primary", "raw observations": "claimed_primary",
    "published aggregates": "published_aggregate", "aggregated data": "published_aggregate",
    "published results": "published_result", "results table": "published_result",
    "table transcription": "transcription", "figure transcription": "transcription",
    "derived results": "derived", "data dictionary": "dictionary",
    "publication derived aggregate": "published_aggregate", "publication derived aggregates": "published_aggregate",
    "published count table": "published_aggregate", "aggregate counts from publication": "published_aggregate",
    "transcribed figure data": "transcription", "transcribed table data": "transcription",
    "supplementary table": "supplement", "processed data": "processed",
    "analysis code": "code", "restricted data": "restricted", "example data": "example",
}
AGGREGATE_KINDS = {"published_aggregate", "published_result", "transcription"}
ROLES = {"event_count", "population_count", "true_positives", "false_negatives", "false_positives", "true_negatives"}
DOCUMENTS = {".md", ".txt", ".rd", ".rst"}
FILE_FIELDS = {"file", "filename", "path", "relative path", "source file", "file path"}
SHA = re.compile(r"[a-f0-9]{64}")
CATALOG = "sources.csv"
ROOT_READMES = ("README.md", "README.txt", "README.rst", "README")


@dataclass(frozen=True)
class CorpusEvidence(Evidence):
    """A coordinate relative to the collection root, separate from article paths."""

    scope: str = "corpus"


@dataclass(frozen=True)
class SourceNote:
    path: str
    kind: str
    evidence: Evidence
    integrity: str = "digest_not_declared"
    description: str = ""
    declared_sha256: str | None = None


@dataclass(frozen=True)
class ColumnNote:
    path: str
    sheet: str
    column: str
    role: str
    metric: str
    population: str
    unit: str
    standard: str
    evidence: Evidence


@dataclass(frozen=True)
class ContextNote:
    evidence: Evidence
    text: str
    target: str | None = None


@dataclass(frozen=True)
class StudyMetadata:
    sources: tuple[SourceNote, ...]
    columns: tuple[ColumnNote, ...]
    notes: tuple[ContextNote, ...]
    study_id: str = "."
    catalog: LocalCorpus | None = None
    diagnostics: tuple[dict, ...] = ()

    def verify(self, corpus, evidence):
        reader = self.catalog if isinstance(evidence, CorpusEvidence) else corpus
        return reader is not None and reader.digest(evidence.path, WORKBOOK_BYTES) == evidence.sha256

    def context_for(self, path):
        return tuple(note for note in self.notes if note.target == path)


def published_sources_ready(notes):
    return bool(notes) and all(
        note.kind in AGGREGATE_KINDS and note.integrity not in {"mismatch", "unavailable"}
        and (not isinstance(note.evidence, CorpusEvidence) or note.integrity == "match")
        for note in notes
    )


def _safe_relative(raw):
    raw = raw.strip().removeprefix("./")
    if (not raw or len(raw) > 512 or any(c in raw for c in (chr(92), ":", chr(0)))
            or any(part in {"", ".", ".."} for part in raw.split("/"))):
        return None
    return PurePosixPath(raw)


def _target(document, supplied, available):
    relative = _safe_relative(supplied.strip().strip(chr(96)))
    if relative is None:
        return None
    path = str(PurePosixPath(document).parent / relative)
    raw = str(relative)
    return path if path in available else raw if raw in available else None


def _integrity(expected, target, corpus, digests):
    if not expected:
        return "digest_not_declared"
    if not SHA.fullmatch(expected):
        return "mismatch"
    if target not in digests:
        try:
            digests[target] = corpus.digest(target, WORKBOOK_BYTES)
        except (OSError, ValueError):
            return "unavailable"
    return "match" if digests[target] == expected else "mismatch"


def _read_catalog(catalog, manifest, ancestor, study_files, corpus, digests):
    entries, paths, diagnostics = [], {}, []
    try:
        raw, digest = catalog.read(manifest, limit=512_000)
    except FileNotFoundError:
        return entries, paths, diagnostics
    except (OSError, ValueError):
        return entries, paths, [{"path": manifest, "status": "catalog_unreadable"}]
    invalid = 0
    try:
        rows = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        columns = [key(header) for header in next(rows, ())]
        file_cols = FILE_FIELDS.intersection(columns)
        if len(file_cols) != 1 or "material type" not in columns or len(set(columns)) != len(columns):
            raise ValueError("unexpected catalog header")
        file_col = columns.index(next(iter(file_cols)))
        for _ in range(1024):
            first = rows.line_num + 1
            row = next(rows, None)
            if row is None:
                break
            if len(row) != len(columns):
                raise ValueError("unexpected catalog row width")
            relative = _safe_relative(row[file_col])
            if relative is None:
                invalid += 1
                continue
            target = study_files.get(ancestor / relative)
            paths[str(relative)] = target
            if target is None:
                continue
            last = rows.line_num
            line = str(first) if first == last else f"{first}-{last}"
            declaration = CorpusEvidence(manifest, f"CSV physical row {line}", digest)
            values = dict(zip(columns, row, strict=True))
            expected = values.get("sha256", "").strip().lower()
            entries.append(SourceNote(target, KINDS.get(key(values["material type"]), "unclassified"), declaration,
                                      _integrity(expected, target, corpus, digests), values.get("description", "")[:400],
                                      expected or None))
        else:
            if next(rows, None) is not None:
                raise ValueError("catalog row budget exceeded")
    except (ValueError, UnicodeError, csv.Error):
        diagnostics.append({"path": manifest, "status": "catalog_invalid"})
        entries = [replace(note, integrity="unavailable") for note in entries]
    diagnostics.append({"path": manifest, "status": "catalog_scoped", "entries_used": len(entries),
                        "invalid_paths": invalid})
    return entries, paths, diagnostics


def _catalog_context(catalog, document, aliases):
    """Read only file-linked natural-language paragraphs for the active study."""
    raw, digest = catalog.read(document, limit=96_000)
    text = raw.decode("utf-8-sig")
    if not aliases or len(aliases) > 2048:
        return []
    pattern = _file_pattern(aliases)
    notes = []
    for span in _PARAGRAPH.finditer(text):
        paragraph = span[0]
        if len(paragraph) > 1800:
            continue
        target = _paragraph_target(paragraph, pattern, aliases)
        boundaries = [0, *(m.start() for m in _CONTEXT_BOUNDARY.finditer(paragraph)), len(paragraph)]
        excerpts = [(0, len(paragraph), target)] if target else [
            (start, end, _paragraph_target(paragraph[start:end], pattern, aliases))
            for start, end in zip(boundaries, boundaries[1:])
        ]
        for start, end, target in excerpts:
            if not target:
                continue
            body = paragraph[start:end]
            leading = len(body) - len(body.lstrip())
            first = text.count(chr(10), 0, span.start() + start + leading) + 1
            last = first + body.strip().count(chr(10))
            locator = f"document line {first}" if first == last else f"document lines {first}-{last}"
            notes.append(ContextNote(CorpusEvidence(document, locator, digest), " ".join(body.split())[:600], target))
            if len(notes) == 24:
                return notes
    return notes


def _paragraph_target(paragraph, pattern, aliases):
    references = list(pattern.finditer(paragraph))
    matched = {aliases[match[0]] for match in references}
    if len(matched) != 1 or None in matched:
        return None
    if any(not any(link.start() <= ref.start() and ref.end() <= link.end() for link in references)
           for ref in _OTHER_FILE.finditer(paragraph)):
        return None
    return next(iter(matched))



def _file_pattern(aliases):
    body = "|".join(map(re.escape, sorted(aliases, key=lambda name: (-len(name), name))))
    return re.compile(r"(?<![\w/.\-])(?:" + body + r")(?![\w/\-]|\.[\w])")


_PARAGRAPH = re.compile(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*")


_CONTEXT_BOUNDARY = re.compile(r"(?<=[.!?])(?=\s+[A-Z])|(?=\n[ \t]*[-*]\s+)")
_OTHER_FILE = re.compile(r"[\w./%+-]+\.(?:csv|tsv|xlsx?|rds|rda|rdata|pdf|json|md|txt)\b", re.I)


def catalog_fingerprint(collection_root, study_root):
    """Cache inputs for a scoped article, without accessing other article files."""
    catalog = LocalCorpus(Path(collection_root).absolute())
    study = PurePosixPath(Path(study_root).absolute().relative_to(catalog.root).as_posix())
    hashes = {}
    for ancestor in reversed(study.parents):
        for name in (CATALOG, *ROOT_READMES):
            path = str(ancestor / name)
            try:
                hashes[path] = catalog.digest(path, 512_000)
            except FileNotFoundError:
                continue
    return {"study": study.as_posix(), "files": hashes}


def _catalog_sources(root, study, corpus, available, digests):
    sources, context, diagnostics = [], [], []
    catalog = LocalCorpus(root)
    study_files = {study / path: path for path in available}
    for ancestor in (tuple(reversed(study.parents)) or (PurePosixPath("."),)):
        manifest = str(ancestor / CATALOG)
        entries, declared_paths, details = _read_catalog(catalog, manifest, ancestor, study_files, corpus, digests)
        sources.extend(entries)
        diagnostics.extend(details)
        aliases = {str(path.relative_to(ancestor)): target for path, target in study_files.items()}
        aliases.update(declared_paths)
        by_basename = {}
        for name, target in declared_paths.items():
            by_basename.setdefault(PurePosixPath(name).name, []).append(target)
        for basename, targets in by_basename.items():
            aliases.setdefault(basename, targets[0] if len(targets) == 1 else None)
        for basename in ROOT_READMES:
            document = str(ancestor / basename)
            try:
                context.extend(_catalog_context(catalog, document, aliases))
            except FileNotFoundError:
                continue
            except (OSError, ValueError, UnicodeError):
                diagnostics.append({"path": document, "status": "context_unavailable"})
    return sources, context, catalog, diagnostics


def discover_metadata(corpus, inventory, tables, *, collection_root=None):
    available = set(inventory)
    digests = {table.path: table.sha256 for table in tables}
    sources, columns, notes, diagnostics = [], [], [], []
    root = Path(collection_root).absolute() if collection_root is not None else None
    study = PurePosixPath(corpus.root.absolute().relative_to(root).as_posix()) if root is not None else PurePosixPath(".")
    for table in tables:
        if root is not None and study == PurePosixPath(".") and table.path == CATALOG:
            continue
        if table.format != "csv" or not table.complete or len(table.rows) > 512:
            continue
        headings = [key(header) for header in table.headers]
        slots = {heading: i for i, heading in enumerate(headings) if headings.count(heading) == 1}
        files = FILE_FIELDS & slots.keys()
        if len(files) != 1:
            continue
        file_slot = slots[next(iter(files))]
        kind_field = next((name for name in ("material type", "source type", "kind") if name in slots), None)
        dictionary = {"column", "role", "metric"} <= slots.keys() or {"column", "role", "variable"} <= slots.keys()
        if not kind_field and not dictionary:
            continue
        for row in table.rows:
            def value(field):
                return row.values[slots[field]].strip()[:400] if field in slots else ""

            target = _target(table.path, row.values[file_slot], available)
            if target is None or target == table.path:
                continue
            citation = Evidence(table.path, row.locator, table.sha256)
            if kind_field:
                expected = value("sha256").lower()
                integrity = _integrity(expected, target, corpus, digests)
                sources.append(SourceNote(target, KINDS.get(key(value(kind_field)), "unclassified"), citation, integrity,
                                          value("description"), expected or None))
            role = key(value("role")).replace(" ", "_")
            metric = value("metric") or value("variable")
            if dictionary and role in ROLES and metric and value("column"):
                field = slots["role"]
                columns.append(ColumnNote(target, value("sheet"), value("column"), role, metric, value("population"),
                                          value("unit"), value("reference standard"),
                                          Evidence(table.path, table.cell(row, field), table.sha256)))
    for path in [item for item in inventory if PurePosixPath(item).suffix.casefold() in DOCUMENTS][:24]:
        try:
            raw, digest = corpus.read(path, limit=96_000)
            content = raw.decode("utf-8-sig")
        except (OSError, ValueError):
            continue
        lines = content.splitlines()[:1024]
        if any(len(line.strip()) <= 180 and exclusion_label(line) for line in lines):
            continue
        for line, raw_line in enumerate(lines, 1):
            entry = raw_line.strip().lstrip("-* ").strip()
            if not entry:
                continue
            evidence = Evidence(path, f"document line {line}", digest)
            if len(notes) < 96:
                notes.append(ContextNote(evidence, entry[:380]))
            name, sep, kind = entry.partition(":")
            kind = key(kind.strip().rstrip("."))
            if sep and kind in KINDS and (target := _target(path, name, available)):
                sources.append(SourceNote(target, KINDS[kind], evidence))
    catalog = None
    if root is not None:
        global_sources, context, catalog, diagnostics = _catalog_sources(root, study, corpus, available, digests)
        sources = global_sources + sources
        notes = context + notes
    if len(sources) > 512 or len(columns) > 1024 or any(
            item["status"] in {"catalog_invalid", "catalog_unreadable"} for item in diagnostics):
        if len(sources) > 512 or len(columns) > 1024:
            diagnostics.append({"status": "metadata_budget", "source_declarations": len(sources),
                                "column_declarations": len(columns)})
        # Partial catalogs can conceal conflicts. Withhold arithmetic authorization in this study.
        sources = [replace(note, integrity="unavailable") for note in sources[:512]]
    return StudyMetadata(tuple(sources), tuple(columns[:1024]), tuple(notes[:96]),
                         study.as_posix(), catalog, tuple(diagnostics))


def note_rows(notes):
    return [asdict(note) for note in notes]
