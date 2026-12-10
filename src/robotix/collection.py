"""Run a bounded set of explicitly configured article audits and write reports."""
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import perf_counter

from .audit import run_audit
from .checkpoint import checkpoint_entry, load_checkpoint, snapshot
from .ingestion import LocalCorpus


def run_collection(manifest: Path, *, language: str = "es") -> dict:
    if manifest.stat().st_size > 32 * 1024:
        raise ValueError("manifest byte budget exceeded")
    with manifest.open("rb") as source:
        raw = source.read(32 * 1024 + 1)
    if len(raw) > 32 * 1024:
        raise ValueError("manifest byte budget exceeded")
    articles = json.loads(raw)
    if not isinstance(articles, dict) or not 1 <= len(articles) <= 64:
        raise ValueError("manifest must map 1 to 64 article directories to CSV names")
    for name, files in articles.items():
        if (
            not _local_name(name)
            or not isinstance(files, list)
            or len(files) > 16
            or not all(_table_name(file) for file in files)
        ):
            raise ValueError("manifest entries require local directory and CSV/XLSX names")

    results = {}
    start = perf_counter()
    for name, files in sorted(articles.items()):
        root = manifest.parent / name
        try:
            if root.is_symlink():
                raise ValueError("symlink article paths are unsupported")
            csv_files = tuple(file for file in files if Path(file).suffix.lower() == ".csv")
            workbooks = tuple(file for file in files if Path(file).suffix.lower() == ".xlsx")
            results[name] = run_audit(root, csv_files, independent_xlsx=workbooks, language=language,
                                      collection_root=manifest.parent)
        except (OSError, ValueError) as error:
            results[name] = {"status": "failed", "reason": type(error).__name__}
    return _collection(results, start)


def run_discovered_collection(root: Path, checkpoint_directory: Path | None = None, *, language: str = "es") -> dict:
    """Audit each folder containing a PDF as a separate article scope."""
    start = perf_counter()
    corpus = LocalCorpus(root, max_files=512)
    inventory, omissions = corpus.discover()
    if checkpoint_directory is not None:
        target = checkpoint_directory.resolve()
        if target == root.resolve() or root.resolve() in target.parents:
            raise ValueError("checkpoint directory must be outside the collection")
        checkpoint_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if checkpoint_directory.is_symlink():
            raise ValueError("checkpoint directory must not be a symbolic link")
    scopes = sorted({PurePosixPath(name).parent for name in inventory if corpus.is_pdf(name)})
    if not 1 <= len(scopes) <= 64:
        raise ValueError("collection requires 1 to 64 folders containing PDFs")
    results = {}
    hits, warnings = [], []
    for scope in scopes:
        excluded = frozenset(
            str(child.relative_to(scope)) for child in scopes if scope in child.parents
        )
        try:
            directory = root / scope
            fingerprint = snapshot(directory, excluded, language, collection_root=root) if checkpoint_directory is not None else None
            if fingerprint is not None:
                cached = load_checkpoint(checkpoint_directory, fingerprint)
                if cached is not None and snapshot(directory, excluded, language, collection_root=root) == fingerprint:
                    results[str(scope)] = cached
                    hits.append(str(scope))
                    continue
            report = run_audit(directory, excluded_subtrees=excluded, language=language, collection_root=root)
            results[str(scope)] = report
            if fingerprint is not None and snapshot(directory, excluded, language, collection_root=root) == fingerprint:
                try:
                    write_json_atomic(checkpoint_directory / f"{fingerprint}.json", checkpoint_entry(fingerprint, report))
                except OSError:
                    warnings.append({"article": str(scope), "reason": "checkpoint could not be saved"})
        except (OSError, ValueError) as error:
            results[str(scope)] = {"status": "failed", "reason": type(error).__name__}
    return dict(_collection(results, start), discovery_omissions=omissions, checkpoint_hits=hits, checkpoint_warnings=warnings)


def _collection(results: dict, start: float) -> dict:
    return {
        "schema_version": "0.3",
        "profile": "M0",
        "articles": results,
        "runtime_seconds": perf_counter() - start,
        "api_cost_usd": 0,
    }


def _local_name(value) -> bool:
    return isinstance(value, str) and value not in ("", ".", "..") and not any(
        character in value for character in ("/", "\\", ":", "\0")
    )


def _table_name(value) -> bool:
    return _local_name(value) and Path(value).suffix.lower() in {".csv", ".xlsx"}


def write_json_atomic(destination: Path, result: dict) -> None:
    write_text_atomic(destination, json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def write_text_atomic(destination: Path, text: str) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, mode="w", encoding="utf-8", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
