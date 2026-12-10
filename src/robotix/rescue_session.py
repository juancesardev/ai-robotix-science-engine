"""One offline private run through the installed collection service."""
from hashlib import file_digest, sha256
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from .collection import write_json_atomic, write_text_atomic
from .corpus import run_corpus
from .kaggle_session import network_guard
from .release import runtime
from .release_session import prepare_release


def run_private_session(source, work, *, profile, commit, offline, manifest_directory, previous_manifests=None,
                        attest=False, progress=None):
    if not offline:
        raise PermissionError("Confirm Internet Off for this private run.")
    if runtime()["source_commit"] != commit:
        raise ValueError("The installed wheel belongs to another source commit.")
    work = Path(work).resolve()
    source = Path(source)
    if source.is_symlink():
        raise ValueError("The corpus entry point must not be a symbolic link.")
    source = source.resolve(strict=True)
    if source == work or source in work.parents:
        raise ValueError("Use a separate report directory outside the authorized corpus.")
    announce = progress or (lambda _event: None)
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = perf_counter()
    with network_guard():
        announce({"stage": "prepare_local_models", "profile": profile})
        options, models, configuration = prepare_release(profile, manifest_directory, attest=attest, existing=previous_manifests)
        prepared = perf_counter()
        # The controller runs one operational preflight and verifies the same mounted snapshots before loading.
        result = run_corpus(source, work / "reports", hybrid=options, models=models, progress=announce)
    collection_time = perf_counter() - prepared
    preflight = result.get("model_preflight_seconds", 0)
    phases = {"adapter_setup_seconds": prepared - started, "operational_preflight_seconds": preflight,
              "collection_seconds_including_preflight": collection_time,
              "collection_seconds_excluding_preflight": max(0.0, collection_time - preflight),
              "elapsed_seconds_before_archive": perf_counter() - started}
    write_json_atomic(work / "execution.json", {"release": runtime(), "offline_attested": True, "requested_profile": profile,
                      "runtime_phases": phases, "models": configuration, "review": result["collection_review"],
                      "study_count": len(result["articles"]), "failed_studies": sum(row["status"] == "failed" for row in result["articles"]),
                      "summary": result["summary"], "api_cost_usd": result["api_cost_usd"]})
    announce({"stage": "archive_private_evidence", "studies": len(result["articles"])})
    archive = _private_archive(work)
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    write_text_atomic(archive.with_suffix(".zip.sha256"), f"{digest}  {archive.name}\n")
    return {"archive": str(archive), "sha256": digest, "summary": result["summary"], "elapsed_seconds": perf_counter() - started,
            "collection_review": result["collection_review"]}


def _private_archive(work):
    archive = work / "private-evidence.zip"
    manifest = []
    files = [work / "execution.json", *(item for item in sorted((work / "reports").rglob("*")) if item.is_file())]
    with open(archive, "xb", opener=_private_open) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as bundle:
        for item in files:
            if item.is_symlink() or not item.resolve().is_relative_to(work):
                raise ValueError("Unexpected file in the private output directory.")
            relative = item.relative_to(work).as_posix()
            data = item.read_bytes()
            bundle.writestr(relative, data)
            manifest.append(f"{sha256(data).hexdigest()}  {relative}\n")
        bundle.writestr("SHA256SUMS", "".join(manifest))
    return archive


def _private_open(path, flags):
    return os.open(path, flags, 0o600)
