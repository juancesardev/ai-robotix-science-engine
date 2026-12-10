"""Run private corpus evaluation over unchanged article directories."""
import argparse
import csv
import hashlib
import json
import os
import resource
import signal
import stat
import zipfile
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

from .adaptive import (GENERATION_PROFILES, GENERATORS, GroupedModels, ProposalBudget, ProposalStability, StudyAssistance,
                       assist, capability_enabled, classify_domain, select_route)
from .audit import _link_descriptive, report_hash, run_audit
from .aifirst import Investigator, RESEARCH_CAPABILITIES
from .aifirst_contract import CAPABILITIES, EXTRACT, METHOD, PLAN, REVIEW, SELECT
from .router import evidence_graph
from .collection import write_json_atomic, write_text_atomic
from .contracts import Verdict
from .dossier import build_dossier, complete_competition_dossier, markdown
from .evidence_policy import excluded_pdf, exclusion_label
from .ingestion import LocalCorpus, _open_directory, _open_regular
from .inventory import CODE, DATA, cross_study
from .metadata import CATALOG, StudyMetadata
from .proposal_contract import SELECTION_CAPABILITY
from .release import runtime
from .hybrid import HybridOptions


def _scopes(root: Path) -> list[Path]:
    corpus = LocalCorpus(root, max_files=4096)
    inventory, _ = corpus.discover()
    pdfs = [PurePosixPath(name) for name in inventory if corpus.is_pdf(name)]
    if not pdfs:
        raise ValueError("No PDF found within the corpus discovery limits")
    if any(len(path.parts) == 1 for path in pdfs):
        return [root]
    roots = [root / name for name in sorted({path.parts[0] for path in pdfs})]
    if len(roots) == 1:
        child = roots[0].name
        if any(PurePosixPath(name).parts[0] != child and Path(name).suffix.casefold() in DATA | CODE and PurePosixPath(name).name != CATALOG
               for name in inventory):
            return [root]
        return _scopes(roots[0])
    # A collection may contain wrappers (for example batches of multiple articles).
    # A wrapper with distinct paper-bearing children must not share their study evidence.
    if len(roots) > 64:
        raise ValueError("Corpus contains more than 64 article folders")
    scopes = []
    for folder in roots:
        scopes.extend(_scopes(folder))
        if len(scopes) > 64:
            raise ValueError("Corpus contains more than 64 article folders")
    return scopes


def _worker(root: Path, language: str, output: Path, timeout: int, collection_root: Path, rc4_fallback: bool,
            progress=False) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
    memory = 2 * 1024**3
    output_limit = 32 * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (output_limit, output_limit))
    began = perf_counter()
    options = HybridOptions(investigation=True) if rc4_fallback else None
    report = run_audit(root, language=language, max_source_entries=1024, telemetry=True, collection_root=collection_root,
                       hybrid=options, progress=(lambda stage: print(stage, flush=True)) if progress else None)
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    report["resource_usage"] = {
        "wall_seconds": round(perf_counter() - began, 6),
        "cpu_seconds": round(own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime, 6),
        "peak_rss_kib_largest_process": max(own.ru_maxrss, children.ru_maxrss),
        "api_cost_usd": 0,
    }
    write_json_atomic(output, report)


def _unpack(archive: Path, destination: Path) -> None:
    fd = _open_directory(archive.parent)
    try:
        stream = _open_regular(archive.name, dir_fd=fd)
    finally:
        os.close(fd)
    deadline = perf_counter() + 120
    with stream:
        if os.fstat(stream.fileno()).st_size > 512 * 1024**2:
            raise ValueError("Compressed corpus exceeds the byte budget")
        with zipfile.ZipFile(stream) as zip_source:
            _extract_members(zip_source, destination, deadline)


def _extract_members(zip_source: zipfile.ZipFile, destination: Path, deadline: float) -> None:
    entries = zip_source.infolist()
    if len(entries) > 4096 or sum(item.file_size for item in entries) > 2 * 1024**3:
        raise ValueError("ZIP corpus expansion budget exceeded")
    files = set()
    for item in entries:
        if perf_counter() > deadline:
            raise ValueError("ZIP corpus extraction time budget exceeded")
        name = item.filename.rstrip("/")
        relative = PurePosixPath(name)
        if (
            relative.is_absolute() or not name or any(piece in {"", ".", ".."} for piece in name.split("/"))
            or "\\" in name or ":" in name or item.flag_bits & 1
            or stat.S_IFMT(item.external_attr >> 16) not in {0, stat.S_IFREG, stat.S_IFDIR}
            or item.file_size > 512 * 1024**2 or name.casefold() in files
        ):
            raise ValueError("ZIP corpus contains an unsafe or duplicate member")
        files.add(name.casefold())
        target = destination / name
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zip_source.open(item) as source, target.open("xb") as output:
            remaining = item.file_size
            while block := source.read(1024 * 1024):
                if perf_counter() > deadline:
                    raise ValueError("ZIP corpus extraction time budget exceeded")
                remaining -= len(block)
                if remaining < 0:
                    raise ValueError("ZIP member exceeded its declared size")
                output.write(block)
            if remaining:
                raise ValueError("ZIP member differs from declared size")


def _run_worker(folder: Path, output: Path, language: str, timeout: int, collection_root: Path, rc4_fallback: bool,
                progress=None) -> None:
    command = [
        sys.executable, "-I", "-m", "robotix.corpus", str(folder), str(output),
        "--worker", "--language", language, "--timeout", str(timeout), "--collection-root", str(collection_root),
    ]
    if rc4_fallback:
        command.append("--rc4-fallback")
    if progress:
        command.append("--progress")
    # The worker invokes audited parsers only. This bounds resources and cleans
    # subprocess descendants on timeout; it is not a sandbox for arbitrary code.
    environment = {"LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with subprocess.Popen(command, env=environment, start_new_session=True, text=True,
                          stdout=subprocess.PIPE if progress else subprocess.DEVNULL, stderr=subprocess.DEVNULL) as worker:
        def relay():
            for line in worker.stdout:
                stage = line.rstrip()
                if stage in {"inventory_and_tables", "read_and_extract", "investigate_authorize_and_compare", "forensics_and_dossier"}:
                    progress(stage)

        thread = Thread(target=relay, daemon=True) if progress else None
        if thread:
            thread.start()
        try:
            exit_code = worker.wait(timeout=timeout + 3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            worker.wait()
            raise
        finally:
            if thread:
                thread.join(timeout=1)
        if exit_code:
            raise subprocess.CalledProcessError(exit_code, command)


def run_corpus(root: Path, output: Path, *, language: str = "en",
               timeout: int = 120, usd_per_cpu_hour: float | None = None,
               hybrid: HybridOptions | None = None, models: GroupedModels | None = None,
               rc4_fallback: bool = False, progress=None) -> dict:
    run_started = perf_counter()
    root, output = Path(os.path.abspath(root)), output.resolve()
    if root.is_symlink():
        raise ValueError("Corpus root must not be a symbolic link")
    if not root.exists():
        raise FileNotFoundError(root)
    if root == output or root in output.parents:
        raise ValueError("Reports must be written outside the corpus")
    if not 1 <= timeout <= 900 or (usd_per_cpu_hour is not None and not 0 <= usd_per_cpu_hour <= 1000):
        raise ValueError("Invalid timeout or compute rate")
    if rc4_fallback and hybrid is not None and hybrid.requested not in {"M0", "M1"}:
        raise ValueError("RC4 deterministic fallback supports M0 or M1")
    if root.is_file() and root.suffix.casefold() == ".zip":
        with TemporaryDirectory(prefix="robotix-authorized-corpus-") as directory:
            extracted = Path(directory)
            _unpack(root, extracted)
            unpacked = perf_counter()
            result = run_corpus(extracted, output, language=language, timeout=timeout,
                                usd_per_cpu_hour=usd_per_cpu_hour, hybrid=hybrid, models=models, rc4_fallback=rc4_fallback,
                                progress=progress)
        result.update(input_unpack_seconds=unpacked - run_started, runtime_seconds=perf_counter() - run_started)
        write_json_atomic(output / "index.json", result)
        return result
    scopes = _scopes(root)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    articles, summary = {}, []
    remaining_evidence = Counter()
    requested = hybrid.requested if hybrid else "M0"
    grouped = requested in GENERATION_PROFILES and (models is not None or requested != "M2" or hybrid.generator is None)
    if grouped:
        if hybrid.generator is not None:
            raise ValueError("grouped execution needs model factories without resident LLMs")
        models = models or GroupedModels({}, None)
        audit_options = replace(hybrid, requested="M1")
    else:
        audit_options = hybrid
    ai_first = grouped and models.protocol == "rc5"
    if ai_first:
        audit_options = replace(audit_options, investigation=True, contextual_investigation=True)
    elif rc4_fallback and audit_options is not None:
        audit_options = replace(audit_options, investigation=True, contextual_investigation=False)
    first_group_event = len(models.events) if grouped else 0
    with TemporaryDirectory(prefix="robotix-corpus-") as work:
        pending = {}

        def audit_one(folder, investigator=None, route=None, *, record=True):
            name = folder.relative_to(root).as_posix()
            slug = hashlib.sha256(name.encode()).hexdigest()[:16]
            path = Path(work) / f"{slug}.json"
            started = perf_counter()
            if progress:
                progress({"study": name, "stage": "started" if record else "independent_followup"})
            def stage_progress(stage):
                progress({"study": name, "stage": stage})

            callback = stage_progress if progress else None
            study = StudyAssistance(protocol=models.protocol) if grouped and not ai_first else None
            try:
                if hybrid is None or hybrid.requested == "M0":
                    _run_worker(folder, path, language, timeout, root, rc4_fallback, progress=callback)
                    report = json.loads(path.read_text(encoding="utf-8"))
                else:
                    initial = resource.getrusage(resource.RUSAGE_SELF)
                    report = run_audit(folder, language=language, max_source_entries=1024, telemetry=True,
                                       hybrid=audit_options, collection_root=root, assistance=study, investigator=investigator,
                                       progress=callback)
                    final = resource.getrusage(resource.RUSAGE_SELF)
                    report["resource_usage"] = {
                        "wall_seconds": round(perf_counter() - started, 6),
                        "cpu_seconds": round(final.ru_utime + final.ru_stime - initial.ru_utime - initial.ru_stime, 6),
                        "peak_rss_kib_session": final.ru_maxrss, "api_cost_usd": 0,
                        "isolation": "trusted private process for optional local inference",
                    }
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                report = {"status": "failed", "error": type(error).__name__, "findings": [],
                          "resource_usage": {"wall_seconds": round(perf_counter() - started, 6), "api_cost_usd": 0}}
            if ai_first and "ai_first" in report:
                applied = report["execution_profile"]
                applied["requested"] = requested
                route = dict(route or {})
                used = report["ai_first"]["calls"] > 0
                route.update(used=investigator.name if used else "NONE", underlying_profile=applied["effective"])
                if used:
                    applied["effective"] = "M2" if investigator.name == "MEDGEMMA" else "M3"
                if "perfil_cientifico" in report["dossier"]:
                    report["dossier"]["perfil_cientifico"] = applied
                report["ai_first"]["route"] = route
                _stamp_report(report)
            if record:
                write_json_atomic(path, report)
                pending[folder] = (name, slug, path, study if report["status"] != "failed" else None)
            if progress:
                progress({"study": name, "stage": "audited" if record else "followup_completed", "status": report["status"],
                          "timings": report.get("stage_wall_seconds", {})})
            return report

        if ai_first:
            _run_ai_first(scopes, models, requested, audit_one, pending)
            if requested == "M4" and not models.blocked:
                _cross_investigate(pending, models, audit_one)
                _cross_review(pending, models, language)
        else:
            for folder in scopes:
                audit_one(folder)
            if grouped:
                _process_groups(pending.values(), requested, models)
        for folder in scopes:
            name, slug, path, _ = pending[folder]
            report = json.loads(path.read_text(encoding="utf-8"))
            usage = report["resource_usage"]
            cpu = usage.get("cpu_seconds")
            usage["estimated_compute_cost_usd"] = (
                round(cpu * usd_per_cpu_hour / 3600, 9)
                if cpu is not None and usd_per_cpu_hour is not None else None
            )
            usage["estimate_rate_usd_per_cpu_hour"] = usd_per_cpu_hour
            if "dossier" not in report:
                report["dossier_language"] = language
                report["dossier"] = build_dossier([], [], [{"source": name, "error": report["error"]}],
                                                 report_hash(report), [], language, title=folder.name)
            complete_competition_dossier(report, models.readiness.items() if grouped else ())
            write_json_atomic(output / f"{slug}.json", report)
            if "dossier" in report:
                write_text_atomic(output / f"{slug}.md", markdown(report["dossier"], language))
            if progress:
                progress({"study": name, "stage": "exported", "status": report["status"]})
            articles[name] = {
                "inventory": report.get("inventory", {}),
                "findings": [
                    dict(finding, operands=list({
                        (item["path"], item.get("sheet")): item for item in finding["operands"]
                    }.values()))
                    for finding in report["findings"]
                ],
            }
            counts = Counter(item["verdict"] for item in report["findings"])
            scoped_counts = Counter(item["veredicto"] for item in report["dossier"]["afirmaciones"])
            remaining_evidence.update(report.get("investigation", {}).get("abstention_causes", {}))
            summary.append({
                "article": name, "report": f"{slug}.json", "status": report["status"],
                "claims_detected": report.get("claim_coverage", {}).get("detected", len(report["findings"])), "verified": counts[Verdict.VERIFIED],
                "contradicted": counts[Verdict.CONTRADICTED], "not_assessable": counts[Verdict.UNKNOWN],
                "claims_verified_at_evidence_scope": scoped_counts[Verdict.VERIFIED],
                "claims_contradicted_at_evidence_scope": scoped_counts[Verdict.CONTRADICTED],
                "claims_unassessed_at_evidence_scope": scoped_counts[Verdict.UNKNOWN],
                "operations_executed": len([item for item in report["findings"] if item["calculation"]]),
                "tabular_results": len(report.get("reported_results", [])),
                "arithmetic_executed": report.get("stages", {}).get("arithmetic_executed", 0),
                "descriptive_arithmetic_executed": report.get("stages", {}).get("descriptive_arithmetic_executed", 0),
                "opportunities_discovered": report.get("stages", {}).get("opportunities_discovered", 0),
                "descriptive_admissible_operands": report.get("stages", {}).get("descriptive_admissible_operands", 0),
                "pooled_tabulated_totals_executed": report.get("stages", {}).get("pooled_tabulated_totals_executed", 0),
                "scientific_shapes_recognized": sum(shape["status"] == "recognized_candidate"
                                                    for shape in report.get("scientific_shapes", [])),
                "catalog_digests_matched": sum(note["integrity"] == "match" and note["evidence"].get("scope") == "corpus"
                                               for note in report.get("declared_sources", [])),
                "effective_profile": report.get("execution_profile", {}).get("effective", "unavailable"),
                **_model_rollup(report),
                "contextual_tasks": len(report.get("ai_first", {}).get("contextual_tasks", ())),
                "excluded_sources": len(report.get("inventory", {}).get("excluded", [])),
                "data_files": len(report.get("inventory", {}).get("data", [])),
                "code_files": len(report.get("inventory", {}).get("code", [])),
                "limitations": len(report.get("dossier", {}).get("informacion_faltante", [])),
                **report.get("stage_wall_seconds", {}),
                **{name: report.get("stages", {}).get(name) for name in
                   ("files_found", "pages_available", "pages_processed", "pages_empty", "pages_failed", "pages_omitted",
                    "pages_layout_recovered", "pages_focused_recovered", "table_regions_indexed", "table_regions_partial_or_unindexed",
                    "evidence_relevant", "evidence_admissible", "contextual_recoveries", "contextual_sources_examined",
                    "contextual_candidates_located", "contextual_methods_confirmed", "contextual_operands_validated",
                    "plans_authorized", "primary_kernels_executed", "level_A_claim_procedures", "level_B_verified_claims",
                    "level_B_contradicted_claims")},
                **{name: report.get("investigation", {}).get("funnel", {}).get(name, 0)
                   for name in ("document_searches", "deterministic_document_searches", "document_searches_with_verified_evidence",
                                "deterministic_recoveries", "documentary_anomalies", "independent_full_reproductions")},
                **usage,
            })
    result = {"profile": requested, "release": runtime(), "layout": "original_article_directories", "articles": summary,
              "cross_study": cross_study(articles), "api_cost_usd": 0,
              "runtime_seconds": perf_counter() - run_started,
              "accumulated_study_seconds": sum(article["wall_seconds"] for article in summary),
              "compute_cost_basis": "CPU rate supplied by operator" if usd_per_cpu_hour is not None else "unknown"}
    result["investigation_protocol"] = "rc4_deterministic" if rc4_fallback else models.protocol if grouped else "deterministic"
    result["summary"] = _collection_summary(summary, language)
    result["collection_review"] = {
        "common_findings": {field: sum(row.get(field) or 0 for row in summary) for field in
                            ("claims_verified_at_evidence_scope", "claims_contradicted_at_evidence_scope",
                             "claims_unassessed_at_evidence_scope", "level_A_claim_procedures",
                             "level_B_verified_claims", "level_B_contradicted_claims")},
        "evidence_needed": dict(remaining_evidence),
        "limitations": {field: sum(row.get(field) or 0 for row in summary) for field in
                        ("pages_omitted", "pages_failed", "table_regions_partial_or_unindexed")},
        "matching_scope_contradictions": result["cross_study"]["inconsistent_reports"],
        "possible_shared_data": result["cross_study"]["possible_data_reuse"],
        "resources": {"wall_seconds": result["runtime_seconds"], "api_cost_usd": result["api_cost_usd"],
                      "cpu_seconds": sum(row.get("cpu_seconds", 0) for row in summary)},
    }
    if grouped:
        result["model_preflight"] = models.readiness
        result["model_group_events"] = models.events
        active_events = models.events[first_group_event:]
        result["model_setup_seconds"] = sum(event.get("seconds", 0) for event in active_events if event["event"] == "loaded")
        result["model_preflight_seconds"] = sum(event.get("seconds", 0) for event in active_events if event["event"] == "preflight_result")
    write_json_atomic(output / "index.json", result)
    fields = list(dict.fromkeys(key for entry in summary for key in entry))
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({
                key: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value
                for key, value in row.items()
            })
    return result


def _study_domain(folder):
    corpus = LocalCorpus(folder, max_files=1024, max_pages=1)
    try:
        paths, _ = corpus.discover()
        snippets = []
        for path in [name for name in paths if corpus.is_pdf(name) and not exclusion_label(PurePosixPath(name).stem)][:2]:
            pages, _ = corpus.pages(path)
            if not excluded_pdf(pages.title, pages):
                snippets.append(" ".join(pages)[:8_000])
    except (OSError, ValueError):
        snippets = []
    return classify_domain(" ".join(snippets))


def _run_ai_first(scopes, models, requested, audit_one, pending):
    readiness = models.preflight(requested)
    eligible = {name: tuple(capability for capability in CAPABILITIES if capability_enabled(state, capability))
                for name, state in readiness.items()}
    routes = {}
    for folder in scopes:
        domain = _study_domain(folder) if requested == "M4" and any(eligible.values()) else classify_domain("")
        preferred = "MEDGEMMA" if requested == "M2" or domain["label"] == "biomedical" else "QWEN"
        order = sorted((name for name, capabilities in eligible.items() if capabilities),
                       key=lambda name: (not (set(eligible[name]) & (RESEARCH_CAPABILITIES | {EXTRACT})),
                                         EXTRACT not in eligible[name], name != preferred, -len(eligible[name])))
        routes[folder] = {"domain": domain, "preferred": preferred, "eligible": list(order),
                          "reason": "SCOPED_CAPABILITY_ROUTE" if order else "NO_ELIGIBLE_CAPABILITIES"}
    # A fresh exclusive lease is reused for studies assigned to that model.
    for name in sorted(GENERATORS, key=lambda model: -sum(route["eligible"][:1] == [model] for route in routes.values())):
        batch = [folder for folder, route in routes.items() if folder not in pending and route["eligible"][:1] == [name]]
        if not batch:
            continue

        def consume(adapter):
            for folder in batch:
                investigator = Investigator(adapter, name, eligible[name], models.budget, folder.name)
                audit_one(folder, investigator, dict(routes[folder], selected=name))
                if investigator.suspended:
                    return {"status": "failed", "reason": investigator.suspended}
            return {"status": "complete"}

        result = models.run(name, consume, capability=eligible[name][0])
        if result["status"] != "complete":
            for folder in batch:
                if folder not in pending:
                    routes[folder]["eligible"].remove(name)
                    routes[folder]["reason"] = result["reason"]
    for folder in scopes:
        if folder not in pending:
            audit_one(folder, route=dict(routes[folder], selected="NONE"))


def _collection_summary(rows, language):
    totals = {key: sum(row.get(key, 0) for row in rows) for key in ("claims_detected", "arithmetic_executed", "llm_calls")}
    verified = sum(row["claims_verified_at_evidence_scope"] for row in rows)
    contradicted = sum(row["claims_contradicted_at_evidence_scope"] for row in rows)
    unassessed = sum(row["claims_unassessed_at_evidence_scope"] for row in rows)
    failed = sum(row["status"] == "failed" for row in rows)
    if language == "es":
        return (f"Se procesaron {len(rows)} estudios con {failed} fallos de procesamiento. Se detectaron "
                f"{totals['claims_detected']} afirmaciones y se verificaron {verified} en el alcance de su evidencia. "
                f"Se contradijeron {contradicted} y quedaron {unassessed} sin evaluar. "
                f"Se ejecutaron {totals['arithmetic_executed']} recálculos publicados y {totals['llm_calls']} "
                "consultas generativas locales. Costo de API comercial USD 0.")
    return (f"Processed {len(rows)} studies with {failed} processing failures. Detected {totals['claims_detected']} "
            f"claims, verified {verified} within their evidence scope, contradicted {contradicted} and left "
            f"{unassessed} unassessed. Ran {totals['arithmetic_executed']} published-data "
            f"recalculations and {totals['llm_calls']} local generation calls. Commercial API cost USD 0.")


def _stamp_report(report):
    digest = report_hash(report)
    dossier = report["dossier"]
    prefix = dossier["ejecucion_id"].rsplit("-", 1)[0]
    dossier["ejecucion_id"] = dossier["articulo"]["id"] = f"{prefix}-{digest[:16]}"
    report["canonical_sha256"] = digest


def _assessed(report):
    primary = {item["claim"].get("claim_id", item["claim"]["evidence"]["locator"]): item["calculation"]
               for item in report["findings"] if item["calculation"] is not None}
    aggregate = {row["claim_id"]: row["calculation"] for row in report.get("published_arithmetic", ()) if row["calculation"]}
    return {(level, claim): result for level, results in (("A", primary), ("B", aggregate)) for claim, result in results.items()}


def _claim_origins(report):
    return {(claim.get("claim_id"), claim["evidence"]["path"], claim["evidence"]["locator"], claim["evidence"]["sha256"])
            for entry in report["findings"] if (claim := entry["claim"])}


def _cross_investigate(pending, models, audit_one):
    """A second eligible researcher can investigate a documented, still-open gap."""
    for name in GENERATORS:
        allowed = {cap for cap in (METHOD, PLAN, SELECT) if capability_enabled(models.readiness.get(name, {}), cap)}
        if not allowed:
            continue
        batch = []
        for folder, (_, _, path, _) in pending.items():
            report = json.loads(path.read_bytes())
            ai, usage = report.get("ai_first", {}), report.get("model_usage", {})
            selected = ai.get("route", {}).get("selected", "NONE")
            remaining = allowed - set(ai.get("eligible_capabilities", ()))
            if selected not in GENERATORS or selected == name or not remaining or ai.get("suspension") or ai.get("cross_investigation"):
                continue
            missing = []
            for stage in report.get("investigation", {}).get("claims", ()):
                recovery = stage["document_research"] or {}
                if (SELECT in remaining and recovery.get("reason") == "NO_NEW_ADMISSIBLE_EVIDENCE" and
                        len(recovery.get("searches", ())) == 1 and recovery["searches"][0].get("candidate_pool")):
                    missing.append((stage["claim_id"], SELECT))
            for task in ai.get("contextual_tasks", ()):
                evidence = task.get("scope_binding", {})
                if ((METHOD in remaining or PLAN in remaining) and evidence.get("reason") == "NO_VERIFIED_METHOD_AND_OPERANDS"
                        and evidence.get("method_mentions", 0) and evidence.get("examined_column_count", 0) and task["evidence"]):
                    missing.append((task["claim_id"], METHOD if METHOD in remaining else PLAN))
            if not missing:
                continue
            calls = models.budget.calls - len(usage.get("attempts", ()))
            tokens = models.budget.tokens - usage.get("input_tokens", 0) - usage.get("output_tokens", 0)
            seconds = int(models.budget.seconds - report["resource_usage"]["wall_seconds"])
            if calls > 0 and tokens >= 256 and seconds > 0:
                batch.append((folder, path, missing[:2], ProposalBudget(min(calls, 2), seconds, tokens)))
        if not batch:
            continue

        def consume(adapter):
            for folder, path, tasks, budget in batch:
                before = json.loads(path.read_bytes())
                route = before["ai_first"]["route"]
                second = Investigator(adapter, name, {cap for _, cap in tasks}, budget, folder.name,
                                      focus=(claim for claim, _ in tasks))
                after = audit_one(folder, second, dict(route, selected=name), record=False)
                initial, later = _assessed(before), _assessed(after)
                snapshots_match = before["inventory"] == after.get("inventory") and (
                    [doc.get("sha256") for doc in before["document_diagnostics"]] ==
                    [doc.get("sha256") for doc in after.get("document_diagnostics", ())])
                preserves_claims = _claim_origins(before) <= _claim_origins(after)
                accept = snapshots_match and preserves_claims and initial.items() <= later.items() and len(later) > len(initial)
                result, other = (after, before) if accept else (before, after)
                result["ai_first"]["cross_investigation"] = {"model": name, "primary_model_used": route.get("used", "NONE"),
                    "accepted_new_result": accept,
                    "focused_claims": [claim for claim, _ in tasks], "calls": len(second.attempts), "suspension": second.suspended,
                    "findings": [{"claim_id": item["claim"].get("claim_id"), "reason": item["reason"],
                                  "investigation": item.get("contextual_task")} for item in after["findings"]
                                 if item["claim"].get("claim_id") in second.focus]}
                result.setdefault("model_usage", {})["other_investigator"] = other.get("model_usage", {})
                for metric in ("wall_seconds", "cpu_seconds"):
                    result["resource_usage"][metric] = result["resource_usage"].get(metric, 0) + other["resource_usage"].get(metric, 0)
                _stamp_report(result)
                write_json_atomic(path, result)
                if second.suspended:
                    break
            return {"status": "complete"}

        models.run(name, consume, capability=batch[0][2][0][1])


def _cross_review(pending, models, language):
    # A second exclusive lease is warranted only to review a resolved finding when the investigator lacked this capability.
    for name in GENERATORS:
        if not capability_enabled(models.readiness.get(name, {}), REVIEW):
            continue
        batch = []
        for folder, (_, _, path, _) in pending.items():
            report = json.loads(path.read_bytes())
            ai, usage = report.get("ai_first", {}), report.get("model_usage", {})
            used = ai.get("route", {}).get("used", "NONE")
            if (used not in GENERATORS or name == used or ai.get("suspension") or REVIEW in ai["eligible_capabilities"]
                    or ai.get("cross_investigation")
                    or not any(item["verdict"] != Verdict.UNKNOWN for item in report["findings"])
                    or ai["calls"] >= models.budget.calls):
                continue
            tokens = models.budget.tokens - usage["input_tokens"] - usage["output_tokens"]
            seconds = int(models.budget.seconds - report["resource_usage"]["wall_seconds"])
            if tokens >= 256 and seconds >= 1:
                batch.append((folder, path, tokens, seconds))
        if not batch:
            continue

        def consume(adapter):
            for folder, path, tokens, seconds in batch:
                start = perf_counter()
                report = json.loads(path.read_bytes())
                reviewer = Investigator(adapter, name, (REVIEW,), ProposalBudget(1, seconds, tokens), folder.name)
                accepted = reviewer.review(report["dossier"], LocalCorpus(folder), StudyMetadata((), (), ()), language,
                                           report["findings"])
                report["ai_first"]["cross_review"] = {"model": name, "accepted": bool(accepted), **reviewer.report()}
                report["model_usage"]["cross_review"] = reviewer.usage()
                report["resource_usage"]["wall_seconds"] += perf_counter() - start
                _stamp_report(report)
                write_json_atomic(path, report)
                if reviewer.suspended:
                    break
            return {"status": "complete"}

        models.run(name, consume, capability=REVIEW)


def _process_groups(pending, requested, models):
    capability = SELECTION_CAPABILITY if models.protocol == "rc4" else None
    if capability:
        for _, _, _, study in pending:
            if study and not study.search_credit:
                for task in study.tasks:
                    study.skip(task.proposal.claim_id, "STUDY_RESEARCH_BUDGET")
                study.tasks.clear()
    readiness = models.preflight(requested) if any(study and study.tasks for _, _, _, study in pending) else models.readiness
    grouped = defaultdict(list)
    for _, _, path, study in pending:
        if study is None:
            continue
        route = select_route(requested, study.domain, len(study.tasks), readiness, capability=capability)
        if route["selected"] == "NONE":
            if study.documentary:
                for task in study.tasks:
                    study.skip(task.proposal.claim_id, route["reason"])
            _attach_assistance(path, requested, route, study)
        else:
            grouped[route["selected"]].append((path, study, route))

    for name in GENERATORS:
        entries = grouped.get(name)
        if not entries:
            continue
        updated = set()

        def consume(model):
            numeric_failure = False
            stability = ProposalStability()
            for path, study, route in entries:
                if numeric_failure or stability.suspended:
                    route["failure"] = stability.suspended or "MODEL_DISABLED_AFTER_NUMERICAL_FAILURE"
                    if study.documentary:
                        for task in study.tasks:
                            study.skip(task.proposal.claim_id, "MODEL_SUSPENDED")
                    _attach_assistance(path, requested, route, study)
                else:
                    before = resource.getrusage(resource.RUSAGE_SELF)
                    outcomes, metrics = assist(study, model, budget=models.budget, stability=stability,
                                               model_name=name)
                    final = resource.getrusage(resource.RUSAGE_SELF)
                    metrics["cpu_seconds"] = final.ru_utime + final.ru_stime - before.ru_utime - before.ru_stime
                    metrics["peak_rss_kib"] = final.ru_maxrss
                    numeric_failure = any(item["reason"] in {"NONFINITE_RAW_LOGITS", "RAW_LOGITS_UNAVAILABLE"}
                                          for item in outcomes.values())
                    _attach_assistance(path, requested, route, study, model.metadata, outcomes, metrics)
                updated.add(path)
            return {"status": "completed"}

        end = models.run(name, consume, capability=capability) if capability else models.run(name, consume)
        for path, study, route in entries:
            if path not in updated:
                route["failure"] = end.get("reason", "MODEL_GROUP_INTERRUPTED")
                if study.documentary:
                    for task in study.tasks:
                        study.skip(task.proposal.claim_id, route["failure"])
                _attach_assistance(path, requested, route, study)


def _attach_assistance(path, requested, route, study, model=None, outcomes=None, metrics=None):
    report = json.loads(path.read_text(encoding="utf-8"))
    outcomes, metrics = outcomes or {}, metrics or {}
    execution = report["execution_profile"]
    execution["requested"] = requested
    route["calls"] = metrics.get("calls", 0)
    route["used"] = route["selected"] if route["calls"] else "NONE"
    route["skipped"] = dict(study.skipped)
    if study.documentary:
        route["claim_decisions"] = study.decisions
        route["searches"] = sum(len(item.get("searches", [])) for item in outcomes.values())
        requests = [call for outcome in outcomes.values() for call in outcome["attempts"]]
        route["model_responses"] = sum("raw_response" in call for call in requests)
        route["invalid_responses"] = sum(call["status"] == "rejected" for call in requests)
        route["accepted_local_queries"] = sum(call["status"] == "search_requested" for call in requests)
        route["new_documented_bindings"] = sum(item.get("new_bindings", 0) for item in outcomes.values())
        route["deterministic_operations_after_discovery"] = len(study.scientific_rechecks)
        if study.protocol in {"rc3", "rc4"}:
            route["response_categories"] = dict(Counter(call["category"] for call in requests))
            route["model_responses"] = sum("response_sha256" in call for call in requests)
            route["invalid_responses"] = route["response_categories"].get("contract_invalid", 0)
            trace = [search for outcome in outcomes.values() for search in outcome["searches"]]
            route["successful_searches"] = sum(search["reason"] == "NEW_DOCUMENTED_ROLE" for search in trace)
            route["failed_searches"] = len(trace) - route["successful_searches"]
            route["incomplete_contained"] = route["response_categories"].get("incomplete_contained", 0)
        if metrics.get("suspension"):
            route["suspension"] = metrics["suspension"]
    route["proposals_received"] = sum(not item.get("inference_failed", False) for item in outcomes.values())
    route["proposals_admitted"] = sum(item["status"] == "candidate_only" for item in outcomes.values())
    route["proposals_rejected"] = sum(item["status"] == "rejected" for item in outcomes.values())
    if route["proposals_admitted"] or study.scientific_rechecks:
        execution["effective"] = "M2" if route["used"] == "MEDGEMMA" else "M3"
    if route["calls"]:
        execution["components_used"].append("generator")
        execution["model_candidate_proposals"] = route["proposals_admitted"]
        execution["proposals_valid"] = sum(item["status"] in {"candidate_only", "abstained"} for item in outcomes.values())
        execution["generations_completed"] = route["proposals_received"]
    if model is not None:
        execution["models"]["generator"] = model
        execution["components_initialized"].append("generator")
    if route.get("failure"):
        execution["errors"].append(route["failure"])
    report["adaptive_route"] = route
    report["model_usage"] = metrics
    if study.scientific_rechecks:
        updated = []
        for check in report["published_arithmetic"]:
            replacement = study.scientific_rechecks.get(check["claim_id"])
            if replacement is not None and "deterministic_investigation" in check["route"]:
                replacement["route"]["deterministic_investigation"] = check["route"]["deterministic_investigation"]
            updated.append(replacement if replacement is not None else check)
        report["published_arithmetic"] = _link_descriptive(updated, report["descriptive_opportunities"])
        report["evidence_graph"] = evidence_graph(report["findings"], report["published_arithmetic"],
                                                  report["descriptive_opportunities"])
        stages = report["stages"]
        stages["arithmetic_executed"] = sum(item["calculation"] is not None for item in report["published_arithmetic"])
        stages["arithmetic_blocked"] = len(report["published_arithmetic"]) - stages["arithmetic_executed"]
        stages["arithmetic_links_to_claims"] = sum("linked_descriptive_results" in item for item in report["published_arithmetic"])
        report["validation_by_level"]["B"]["published_arithmetic_executed"] = stages["arithmetic_executed"]
    checks = {check["claim_id"]: check for check in report["published_arithmetic"]}
    if study.protocol == "rc4" and "investigation" in report:
        investigation = report["investigation"]
        investigation["assistance"] = {"capability": SELECTION_CAPABILITY, "model": route["used"],
                                       "reason": route.get("failure", route["reason"]), "attempts": route["calls"],
                                       "decisions": dict(Counter(outcome.get("decision", "invalid")
                                                                 for outcome in outcomes.values())),
                                       "limitations": dict(study.skipped)}
        route["selected_candidate_proposals"] = sum(
            outcome["status"] == "selection_only" for outcome in outcomes.values())
        funnel = investigation["funnel"]
        funnel["model_followup_searches"] = route["searches"]
        funnel["model_associated_recoveries"] = len(study.scientific_rechecks)
        funnel["published_recalculations"] = report["stages"]["arithmetic_executed"]
        report["stages"]["scientific_investigation"] = funnel
        for row in investigation["claims"]:
            claim_id = row["claim_id"]
            if claim_id in outcomes:
                row["model_outcome"] = outcomes[claim_id]["research_result"]
            if claim_id in study.scientific_rechecks:
                old = row["cause"]
                investigation["abstention_causes"][old] -= 1
                row.update(disposition="published_level_B", cause="independent_reproduction_not_established",
                           detail=checks[claim_id]["reason"])
                count = investigation["abstention_causes"]
                count[row["cause"]] = count.get(row["cause"], 0) + 1
    for finding in report["findings"]:
        claim_id = finding["claim"].get("claim_id")
        if claim_id in outcomes:
            if claim_id in checks:
                checks[claim_id]["route"]["model_proposal"] = outcomes[claim_id]
            else:
                finding["proposed_by_model"] = outcomes[claim_id]
    usage = report["resource_usage"]
    if metrics:
        usage["wall_seconds"] += metrics.get("phase_seconds", metrics["inference_seconds"])
        usage["cpu_seconds"] += metrics["cpu_seconds"]
        usage["peak_rss_kib_session"] = max(usage["peak_rss_kib_session"], metrics["peak_rss_kib"])
    digest = report_hash(report)
    report["canonical_sha256"] = digest
    previous = report["dossier"]
    report["dossier"] = build_dossier(
        report["findings"], report["inventory"]["papers"], report["errors"], digest, report["forensic_checks"],
        report["dossier_language"], title=previous["articulo"]["titulo"] if previous["diagnostico"]["titulo_verificado"] else None,
        coverage=report["stages"], arithmetic=report["published_arithmetic"], opportunities=report["descriptive_opportunities"],
        shapes=report["scientific_shapes"], execution_profile=execution,
    )
    write_json_atomic(path, report)


def _model_rollup(report):
    profile = report.get("execution_profile", {})
    investigation = report.get("investigation", {}).get("funnel", {})
    searches = report.get("stages", {}).get("contextual_recoveries", 0) + investigation.get("document_searches", 0)
    if route := report.get("ai_first", {}).get("route"):
        ai, usage = report["ai_first"], report.get("model_usage", {})
        review = usage.get("cross_review", {})
        phases = (usage, review, usage.get("other_investigator", {}))
        attempts = [attempt for phase in phases for attempt in phase.get("attempts", ())]
        return {"requested_profile": profile.get("requested"), "domain": route["domain"]["label"],
                "model_selected": route["selected"], "model_used": route["used"],
                "model_reason": ai.get("suspension") or route["reason"],
                "llm_calls": len(attempts), "llm_input_tokens": sum(phase.get("input_tokens", 0) for phase in phases),
                "llm_output_tokens": sum(phase.get("output_tokens", 0) for phase in phases),
                "llm_seconds": sum(phase.get("inference_seconds", 0) for phase in phases),
                "llm_proposals_admitted": sum(row["status"] == "candidate_only" for row in attempts),
                "llm_proposals_rejected": sum(row["status"] == "rejected" for row in attempts),
                "cross_reviewer": ai.get("cross_review", {}).get("model", "NONE"),
                "requested_capabilities": ",".join(ai.get("requested_capabilities", CAPABILITIES)),
                "eligible_capabilities": ",".join(ai.get("eligible_capabilities", ())),
                "used_capabilities": ",".join(sorted({attempt["capability"] for attempt in attempts})),
                "local_searches": searches,
                "new_documented_bindings": investigation.get("documented_bindings", 0),
                "deterministic_operations_after_discovery": ai.get("deterministic_recalculations_after_selection", 0)}
    route = report.get("adaptive_route", {})
    hybrid_usage = report.get("hybrid_usage", {})
    legacy_metrics = hybrid_usage.get("models", {}).get("generator", {})
    usage = report.get("model_usage", legacy_metrics)
    medgemma_selected = profile.get("requested") == "M2" and "generator" in profile.get("components_initialized", ())
    medgemma_used = medgemma_selected and "generator" in profile.get("components_used", ())
    reason = "LEGACY_MEDGEMMA_ADAPTER" if medgemma_selected else "PROFILE_WITHOUT_LLM" if profile else "AUDIT_FAILED"
    return {"requested_profile": profile.get("requested"),
            "domain": route.get("domain", {}).get("label"),
            "model_selected": route.get("selected", "MEDGEMMA" if medgemma_selected else "NONE"),
            "model_used": route.get("used", "MEDGEMMA" if medgemma_used else "NONE"),
            "model_reason": route.get("failure", route.get("reason", reason)),
            "llm_calls": route.get("calls", hybrid_usage.get("llm_requests", 0)), "llm_input_tokens": usage.get("input_tokens", 0),
            "llm_output_tokens": usage.get("output_tokens", 0),
            "llm_proposals_admitted": route.get("proposals_admitted", profile.get("model_candidate_proposals", 0)),
            "llm_proposals_rejected": route.get("proposals_rejected", 0),
            "llm_seconds": usage.get("inference_seconds", hybrid_usage.get("generation_wall_seconds", 0)),
            "local_searches": searches if "ai_first" in report else route.get("searches", 0),
            "new_documented_bindings": investigation.get("documented_bindings", 0) if "ai_first" in report else route.get("new_documented_bindings", 0),
            "successful_searches": route.get("successful_searches", 0), "failed_searches": route.get("failed_searches", 0),
            "incomplete_contained": route.get("incomplete_contained", 0),
            "deterministic_operations_after_discovery": route.get("deterministic_operations_after_discovery", 0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--language", choices=["en", "es"], default="en")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--usd-per-cpu-hour", type=float)
    parser.add_argument("--profile", choices=["M0", "M1", "M2", "M3", "M4"], default="M0")
    parser.add_argument("--model-manifests", type=Path, help="directory of operator-approved local model manifests")
    parser.add_argument("--rc4-fallback", action="store_true", help="use the RC4 deterministic route with M0 or M1")
    parser.add_argument("--attest-existing-models", action="store_true", help="attest mounted revisions already verified by the operator")
    parser.add_argument("--collection-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--progress", action="store_true", help="emit study and stage progress as JSON lines")
    args = parser.parse_args()
    if args.worker:
        _worker(args.root, args.language, args.output, args.timeout, args.collection_root or args.root, args.rc4_fallback,
                progress=args.progress)
    else:
        callback = (lambda event: print(json.dumps(event, ensure_ascii=False), flush=True)) if args.progress else None
        if args.profile == "M0":
            result = run_corpus(args.root, args.output, language=args.language, timeout=args.timeout,
                                usd_per_cpu_hour=args.usd_per_cpu_hour, rc4_fallback=args.rc4_fallback, progress=callback)
        else:
            from .release_session import network_guard, prepare_release
            directory = args.model_manifests or args.output.parent / "robotix-model-manifests"
            with network_guard():
                options, models, diagnostics = prepare_release(args.profile, directory, attest=args.attest_existing_models)
                result = run_corpus(args.root, args.output, language=args.language, timeout=args.timeout,
                                    usd_per_cpu_hour=args.usd_per_cpu_hour, hybrid=options, models=models,
                                    rc4_fallback=args.rc4_fallback, progress=callback)
            write_json_atomic(args.output / "model-environment.json", diagnostics)
        print(json.dumps({"articles": len(result["articles"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
