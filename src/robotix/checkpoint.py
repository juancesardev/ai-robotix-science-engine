"""Opt-in trusted local checkpoints for discovered article collections."""
import hashlib
import json
import platform
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .contracts import Evidence
from .dossier import validate_dossier
from .ingestion import LocalCorpus, WORKBOOK_BYTES
from .metadata import catalog_fingerprint

from .observations import TABULAR_SUFFIXES

SUFFIXES = TABULAR_SUFFIXES | {".pdf"}


def _digest(value: dict) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _installed(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def _runtime() -> dict:
    package = Path(__file__).resolve().parent
    files = sorted([*package.glob("*.py"), *package.glob("schemas/*.json")])
    return {
        "python": platform.python_version(),
        "abi": platform.machine(),
        "code": {
            str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
        "packages": {
            module: _installed(module)
            for module in ("pypdf", "openpyxl", "defusedxml", "jsonschema", "scipy", "numpy", "xlrd", "pyreadr")
        },
        "profile": "discovered-m10rc2",
    }


def snapshot(root: Path, excluded: frozenset[str], language: str = "es", *, collection_root=None) -> str | None:
    corpus = LocalCorpus(root)
    try:
        paths, omissions = corpus.discover(excluded)
        return _digest({
            "runtime": _runtime(), "language": language,
            "catalog": catalog_fingerprint(collection_root, root) if collection_root is not None else None, "excluded": sorted(excluded), "omissions": omissions,
            "present_paths": paths, "inputs": {name: corpus.digest(name, WORKBOOK_BYTES) for name in paths
                       if Path(name).suffix.casefold() in SUFFIXES | {".md", ".txt", ".rd", ".rst"} or corpus.is_pdf(name)},
        })
    except (OSError, ValueError):
        return None


def load_checkpoint(directory: Path, fingerprint: str) -> dict | None:
    try:
        raw, _ = LocalCorpus(directory, max_bytes=32 * 1024 * 1024).read(f"{fingerprint}.json")
        entry = json.loads(raw)
        if not isinstance(entry, dict) or entry.get("version") != 1 or entry.get("input") != fingerprint:
            return None
        report = entry["report"]
        if not isinstance(report, dict) or entry.get("report_sha256") != _digest(report):
            return None
        validate_dossier(report["dossier"])
        unwrapped = {key: value for key, value in report.items() if key not in {"dossier", "canonical_sha256"}}
        if report.get("profile") != "M0" or report.get("canonical_sha256") != _digest(unwrapped):
            return None
        for finding in report["findings"]:
            for citation in (finding["claim"]["evidence"], *finding["operands"]):
                Evidence(citation["path"], citation["locator"], citation["sha256"])
        return report
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def checkpoint_entry(fingerprint: str, report: dict) -> dict:
    return {"version": 1, "input": fingerprint, "report": report, "report_sha256": _digest(report)}
