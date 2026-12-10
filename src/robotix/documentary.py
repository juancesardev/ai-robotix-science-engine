"""Link bounded workbook and R documentation to exact variable coordinates."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
import re

from .contracts import Evidence
from .evidence_policy import exclusion_label
from .metadata import ColumnNote, FILE_FIELDS, ROLES, _target
from .profiles import header_parts
from .retrieval import key
from .scientific_shape import header_evidence

NAME = {"column", "column name", "variable", "variable name", "field", "field name", "name"}
DESCRIPTION = {"description", "explanation", "definition", "meaning", "variable description", "description of variable"}
OPTIONS = {
    "sheet": {"sheet", "worksheet", "data sheet", "table", "object"},
    "unit": {"unit", "units", "measurement unit"},
    "aliases": {"alias", "aliases", "alternate name", "synonym"},
    "type": {"type", "data type", "variable type"},
    "role": {"role", "scientific role"},
    "metric": {"metric", "outcome", "estimand"},
    "population": {"population", "cohort", "study group"},
    "standard": {"reference standard", "standard"},
    "observation_unit": {"unit of observation", "observation unit", "unit of analysis"},
}
RD_OBJECT = re.compile(r"^\s*\\(?:name|alias)\{([^{}\n]{1,160})\}\s*$", re.M)
RD_FIELD = re.compile(r"\\item\{([^{}\n]{1,100})\}\{([^{}]{1,600})\}", re.S)


@dataclass(frozen=True)
class Definition:
    source: Evidence
    token: str
    text: str
    unit: str = ""
    alternatives: tuple[str, ...] = ()
    data_type: str = ""
    role: str = ""
    metric: str = ""
    population: str = ""
    standard: str = ""
    target_sheet: str = ""
    target_file: str = ""
    observation_unit: str = ""


@dataclass(frozen=True)
class VariableLink:
    path: str
    region: str | None
    column: int
    data_evidence: Evidence
    definition: Definition


def _unique(names, options):
    found = [i for i, name in enumerate(names) if name in options]
    return found[0] if len(found) == 1 else None


def tabular_definitions(table):
    names = [header_parts(header)[0] for header in table.headers]
    label, description = _unique(names, NAME), _unique(names, DESCRIPTION)
    if table.format not in {"csv", "xlsx"} or not table.complete or label is None or description is None:
        return None
    target_file = _unique(names, FILE_FIELDS) if table.format == "csv" else None
    if table.format == "csv" and target_file is None:
        return None
    slots = {field: _unique(names, variations) for field, variations in OPTIONS.items()}
    slots["file"] = target_file
    definitions = []
    for row in table.rows[:256]:
        variable, text = (row.values[index].strip() for index in (label, description))
        if not variable or not re.search(r"[^\W\d_]", text) or {label, description}.intersection(row.invalid):
            continue

        def value(field):
            index = slots[field]
            return row.values[index].strip()[:100] if index is not None and index not in row.invalid else ""

        definitions.append(Definition(
            Evidence(table.path, table.cell(row, description), table.sha256), variable[:120],
            text[:600], value("unit"), tuple(item.strip() for item in re.split(r"[,;|]", value("aliases")) if item.strip())[:4],
            value("type"), key(value("role")).replace(" ", "_"), value("metric"), value("population"),
            value("standard"), value("sheet"), value("file"), value("observation_unit"),
        ))
    return tuple(definitions)


def _rd_documentation(corpus, paths, excluded):
    for path in [item for item in paths if item not in excluded and PurePosixPath(item).suffix.casefold() == ".rd"][:24]:
        try:
            raw, digest = corpus.read(path, limit=96_000)
            text = raw.decode("utf-8-sig")
        except (OSError, ValueError):
            continue
        if any(exclusion_label(line) for line in text.splitlines()[:32] if len(line) <= 180):
            continue
        objects = {key(match[1]) for match in RD_OBJECT.finditer(text)}
        if not objects:
            continue
        definitions = []
        for match in RD_FIELD.finditer(text):
            start, end = (text.count("\n", 0, offset) + 1 for offset in (match.start(), match.end()))
            location = f"Rd line {start}" if start == end else f"Rd lines {start}-{end}"
            definitions.append(Definition(Evidence(path, location, digest), match[1], " ".join(match[2].split())))
            if len(definitions) == 96:
                break
        yield path, objects, definitions


def link_documentation(corpus, inventory, tables, excluded, *, legacy_columns=None):
    by_file = defaultdict(list)
    dictionaries, links, diagnostics, typed = {}, [], [], []
    for table in tables:
        definitions = tabular_definitions(table)
        if definitions:
            dictionaries[table.path, table.sheet] = definitions
        else:
            by_file[table.path].append(table)

    def add(definition, candidates):
        names = {header_parts(name)[0] for name in (definition.token, *definition.alternatives)}
        hits = [(table, i) for table in candidates if not definition.target_sheet or key(table.sheet or "") == key(definition.target_sheet)
                for i, header in enumerate(table.headers) if header_parts(header)[0] in names]
        if len(hits) != 1:
            diagnostics.append({"definition": asdict(definition.source), "status": "ambiguous" if hits else "unbound",
                                "candidate_columns": len(hits)})
            return
        table, column = hits[0]
        links.append(VariableLink(table.path, table.sheet, column + 1, header_evidence(table, column), definition))

    for (path, _), definitions in dictionaries.items():
        for definition in definitions:
            if PurePosixPath(path).suffix.casefold() == ".csv":
                target = _target(path, definition.target_file, by_file.keys()) if definition.target_file else None
            else:
                target = path
            add(definition, by_file.get(target, ()))
    r_tables = [table for table in tables if table.format in {"rda", "rdata", "rds"}]
    for path, names, definitions in _rd_documentation(corpus, inventory, excluded):
        # Require a unique object match within the study. Keep per-variable conflicts visible.
        targets = [table for table in r_tables if key(table.sheet or "") in names
                   or (table.format == "rds" and key(PurePosixPath(table.path).stem) in names)]
        if len(targets) != 1:
            diagnostics.append({"path": path, "status": "rd_object_ambiguous_or_unbound", "candidates": len(targets)})
            continue
        for definition in definitions:
            add(definition, targets)
    if len(links) + len(diagnostics) > 1024:
        return [], [], [{"status": "documentary_link_budget_exceeded", "candidate_links": len(links),
                         "unresolved_definitions": len(diagnostics)}], dictionaries
    by_column = defaultdict(list)
    for link in links:
        by_column[link.path, link.region, link.column].append(link)
    admitted = []
    for location, matches in by_column.items():
        if len(matches) != 1:
            diagnostics.append({"source": location[0], "region": location[1], "column": location[2],
                                "status": "conflicting_definitions", "declarations": [asdict(item.definition.source) for item in matches]})
            continue
        link, = matches
        admitted.append(link)
        item = link.definition
        label = key(item.data_type) + " " + key(item.text)
        identifier = re.search(r"\b(?:unique|coded|pseudonymous|anonymized) (?:[a-z]+ )?identifier\b", label)
        if item.role in ROLES and item.metric and item.population and item.unit and not identifier:
            table = next(t for t in by_file[link.path] if t.sheet == link.region)
            header = table.headers[link.column - 1]
            if PurePosixPath(item.source.path).suffix.casefold() == ".csv":
                # Preserve one declaration per binding when the older strict CSV parser also found it.
                if legacy_columns is None or any(
                    note.path == link.path and note.evidence.path == item.source.path and
                    (not note.sheet or note.sheet == link.region) and note.role == item.role and
                    header_parts(note.column)[0] == header_parts(header)[0] and
                    key(note.metric) == key(item.metric) and key(note.population) == key(item.population) and
                    key(note.unit) == key(item.unit) and key(note.standard) == key(item.standard)
                    for note in legacy_columns
                ):
                    continue
            typed.append(ColumnNote(link.path, link.region or "", header, item.role,
                                    item.metric, item.population, item.unit, item.standard, item.source))
    return admitted, typed, diagnostics, dictionaries
