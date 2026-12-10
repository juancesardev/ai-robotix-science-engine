"""Generate and verify a dossier against the inherited V1 schema."""
import json
import re
from functools import lru_cache
from hashlib import sha256
from html import escape
from importlib.resources import files
from pathlib import PurePosixPath

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .contracts import Verdict


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(files("robotix").joinpath("schemas/contratos.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/expediente"})


def _location(source: dict) -> dict:
    locator = source["locator"]
    pdf = re.match(r"page ([0-9]+),", locator)
    if pdf:
        return {"tipo": "pdf", "pagina_pdf": int(pdf[1]), "referencia": locator}
    csv = re.fullmatch(r"CSV physical row ([0-9]+)(?:-([0-9]+))?, column (.+)", locator)
    if csv:
        first = int(csv[1])
        last = int(csv[2]) if csv[2] else first
        return {"tipo": "csv", "filas": list(range(first, last + 1)), "columnas": [csv[3]]}
    excel = re.search(r", cell ([A-Z]+[0-9]+)$", locator)
    if excel and source.get("sheet"):
        return {"tipo": "excel", "hoja": source["sheet"], "rango": excel[1], "referencia": locator}
    return {"tipo": "documento", "referencia": locator}


def build_dossier(
    findings: list[dict], pdf_paths: list[str], errors: list[dict], fingerprint: str,
    forensic: list[dict], language: str = "es", *, title: str | None = None, coverage: dict | None = None,
    arithmetic=(), opportunities=(), shapes=(), execution_profile=None,
) -> dict:
    if language not in {"en", "es"}:
        raise ValueError("dossier language must be en or es")
    english = language == "en"
    statements, checks, evidence, problems, gaps, questions = [], [], [], [], [], []
    arithmetic = tuple(arithmetic)
    published = {row["claim_id"]: row for row in arithmetic}

    def cite(source: dict, role: str, fragment: str | None = None, verified: bool = False) -> str:
        evidence_id = f"E{len(evidence) + 1}"
        provenance = source.get("provenance", "article statement" if english else "declaración del artículo")
        evidence.append({
            "id": evidence_id, "archivo": source["path"], "origen": "carpeta_articulo",
            "ubicacion": _location(source), "funcion": role,
            "auditoria": {
                "estado": "valida" if verified else "no_evaluable",
                "detalle": f"SHA-256 {source['sha256']}. " + (f"Provenance: {provenance}." if english else f"Procedencia: {provenance}."),
            },
        })
        if fragment:
            evidence[-1]["fragmento"] = fragment
        return evidence_id

    for ordinal, finding in enumerate(findings, 1):
        claim, calculation = finding["claim"], finding["calculation"]
        claim_id = f"A{ordinal}"
        ids = [cite(claim["evidence"], "afirmacion_publicada", claim.get("original", claim["text"]), True)]
        input_ids = []
        for key in ("source_declaration", "method_declaration", "design_declaration"):
            if source := finding.get(key):
                input_ids.append(cite(source, "insumo_comprobacion", source["text"], True))
        for value in finding["operands"]:
            input_ids.append(cite(value, "insumo_comprobacion", value["value"], True))
        ids.extend(input_ids)
        for hit in finding.get("candidates", []):
            ids.append(cite(hit, "candidato_comprobacion"))
        scoped = finding.get("scoped_assessment", {})
        verdict = scoped.get("verdict", finding["verdict"])
        route = published.get(claim.get("claim_id"), {})
        reason = finding["reason"]
        verification = []
        if calculation:
            check_id = f"C{len(checks) + 1}"
            verification.append(check_id)
            checks.append({
                "id": check_id, "afirmacion_ids": [claim_id], "evidencia_ids": input_ids,
                "nivel": "reproduccion" if scoped.get("level") == "A" else "recalculo",
                "estado": "discrepancia" if verdict == Verdict.CONTRADICTED else "completado",
                "metodo": calculation["formula"], "detalle": finding["reason"],
                "publicado": f"{claim['reported']} to {calculation['published_upper']}" if "published_upper" in calculation else (
                    f"{claim['comparison_operator']} {claim['reported']}"
                    if claim.get("comparison_operator") not in {None, "="} else claim["reported"]
                ),
                "calculado": f"{calculation['signed_value']} to {calculation['upper']}" if "upper" in calculation else calculation["signed_value"],
                "unidad": calculation["unit"] or ("dimensionless" if english else "adimensional"),
                "criterio_numerico": (
                    f"Absolute tolerance {calculation['absolute_tolerance']}."
                    if english else f"Tolerancia absoluta de {calculation['absolute_tolerance']}."
                ),
            })
        elif scoped.get("level") == "B" and (aggregate := route.get("calculation")):
            label = "Published aggregates · Level B" if english else "Agregados publicados · Nivel B"
            reason = f"{label}. {route['reason']}"
            input_ids.extend(cite(item, "insumo_comprobacion", str(item["value"]), True) for item in route["operands"])
            input_ids.extend(cite(item, "insumo_comprobacion", verified=True) for item in route["source_declarations"])
            ids.extend(input_ids)
            check_id = f"C{len(checks) + 1}"
            verification.append(check_id)
            checks.append({
                "id": check_id, "afirmacion_ids": [claim_id], "evidencia_ids": input_ids,
                "nivel": "recalculo", "estado": "discrepancia" if verdict == Verdict.CONTRADICTED else "completado",
                "metodo": route["route"]["formula"], "detalle": reason, "publicado": aggregate["reported"],
                "calculado": aggregate["signed_value"], "unidad": aggregate["unit"],
            })
        if verdict == Verdict.CONTRADICTED:
            problems.append({"detalle": f"{claim_id} · {reason}", "evidencia_ids": [ids[0], *input_ids]})
        elif verdict == Verdict.UNKNOWN:
            gaps.append(f"{claim_id}: {finding['reason']}")
            research = route.get("route", {}).get("deterministic_investigation", {})
            roles = ", ".join(role.replace("_", " ") for role in research.get("missing_roles", ()))
            if route.get("calculation") and "claim_type" in finding:
                question = ("Which primary observations and study protocol support independent replication?" if english else
                            "¿Qué observaciones primarias y protocolo permiten una reproducción independiente?")
            elif roles:
                question = (f"Which documented columns define {roles} for this population, with what units and provenance?"
                            if english else f"¿Qué columnas documentan {roles} para esta población y con qué unidades y procedencia?")
            elif finding.get("claim_type") == "causal":
                question = ("Which design, treatment assignments and confounder controls justify the causal claim?"
                            if english else "¿Qué diseño, asignaciones de tratamiento y controles de confusión justifican la afirmación causal?")
            else:
                question = ("Which source, population and method define the reported calculation?"
                            if english else "¿Qué archivo, población y método definen el cálculo publicado?")
            questions.append(f"{claim_id} · {question}")
        statements.append({
            "id": claim_id, "texto": claim["text"],
            "veredicto": verdict,
            "respaldo": {
                Verdict.VERIFIED: "parcial",
                Verdict.CONTRADICTED: "sin_respaldo",
                Verdict.UNKNOWN: "indeterminado",
            }[verdict],
            "justificacion": reason, "evidencia_ids": ids, "comprobacion_ids": verification,
        })
    for check in forensic:
        if check["state"] == "inconsistent":
            ids = [cite(cell, "candidato_comprobacion", cell.get("value"), True) for cell in check["evidence"]]
            problems.append({
                "detalle": f"{check['result']}: {check['detail']}",
                "evidencia_ids": ids,
            })
        elif check["state"] == "not_assessable":
            gaps.append(check["detail"])
    if not statements:
        gaps.append(
            "No claims matching the supported patterns were extracted."
            if english else "No se extrajeron afirmaciones compatibles con los patrones actuales."
        )
    gaps.extend(f"{error['source']}: {error['error']}" for error in errors)
    gaps.append(
        "Full scientific reproduction and complete article coverage were not established."
        if english else "No se estableció la reproducción científica completa ni la cobertura integral del artículo."
    )
    decision = "Insufficient evidence for an editorial recommendation"
    if english:
        notes = "Human review and additional evidence are required. This audit has limited scientific coverage."
        if problems:
            notes += " Review the documented discrepancies."
        summary = f"Extracted {len(statements)} claims and recalculated {len(checks)}. Documented {len(problems)} discrepancies. Conclusions are limited to the locally auditable scope."
    else:
        notes = "Se requieren revisión humana y evidencia adicional. La cobertura científica de la auditoría es limitada."
        if problems:
            notes += " Revisar las discrepancias documentadas."
        summary = f"Se extrajeron {len(statements)} afirmaciones y se recalcularon {len(checks)}. Se documentaron {len(problems)} discrepancias. Las conclusiones se limitan al alcance auditable localmente."
    prefix = "m10rc4" if "scientific_investigation" in (coverage or {}) else "m10rc2"
    dossier = {
        "tipo": "expediente", "version_esquema": "1.0", "ejecucion_id": f"{prefix}-{fingerprint[:16]}",
        "articulo": {
            "id": f"{prefix}-{fingerprint[:16]}",
            "titulo": title or ", ".join(PurePosixPath(path).stem for path in pdf_paths) or ("Input without PDF" if english else "Entrada sin PDF"),
        },
        "resumen": summary,
        "afirmaciones": statements, "evidencias": evidence,
        "comprobaciones": checks, "problemas_documentados": problems,
        "informacion_faltante": gaps, "preguntas_autores": questions,
        "recomendacion": {"decision": decision, "confianza": "baja", "justificacion": notes},
        "diagnostico": {
            "revision_humana": True, "titulo_verificado": bool(title), "metricas": coverage or {},
            "abstenciones": [{"afirmacion_id": f"A{i}", **item["abstention"]}
                             for i, item in enumerate(findings, 1) if "abstention" in item],
        },
    }
    if execution_profile:
        dossier["perfil_cientifico"] = execution_profile
    if arithmetic:
        dossier["verificaciones_aritmeticas"] = list(arithmetic)
    if opportunities:
        dossier["oportunidades_descriptivas"] = list(opportunities)
    if shapes:
        dossier["formas_cientificas"] = [
            {key: shape[key] for key in ("source", "region", "kind", "status", "candidate_methods")} for shape in shapes
        ]
    validate_dossier(dossier)
    return dossier


def complete_competition_dossier(report, model_readiness=()):
    """Attach measured operational fields after collection output is finalized."""
    dossier = report["dossier"]
    english = report.get("dossier_language", "en") == "en"
    files = [{"path": doc["source"], "sha256": doc["sha256"]} for doc in report.get("document_diagnostics", ())
             if doc.get("sha256") and doc.get("status") != "excluded"]
    identities = sorted(item["sha256"] for item in files)
    scope = report.get("stages", {})
    data = report.get("inventory", {}).get("data", ())
    scripts = report.get("inventory", {}).get("code", ())
    audit = report.get("ai_first", {})
    used = audit.get("route", {}).get("used", "NONE")
    models = {used} if used != "NONE" else set()
    for task in ("cross_investigation", "cross_review"):
        if record := audit.get(task):
            if record.get("calls"):
                models.add(record["model"])
            if record.get("primary_model_used") in {"QWEN", "MEDGEMMA"}:
                models.add(record["primary_model_used"])
    configured = dict(report.get("execution_profile", {}).get("models", {}))
    for name, readiness in model_readiness:
        if name in models and readiness.get("configuration"):
            configured[name] = readiness["configuration"]
    dossier["ejecucion_cientifica"] = {
        "identidad_fuente_sha256": sha256("\n".join(identities).encode()).hexdigest() if identities else None,
        "documentos": files, "recursos": report["resource_usage"],
        "proveedor_api": None, "costo_api_comercial_usd": report["resource_usage"].get("api_cost_usd", 0),
        "modelos_locales_usados": sorted(models), "modelos_configurados": configured, "runtime": report.get("release", {}),
        "datos": {"archivos_encontrados": len(data), "regiones_indexadas": scope.get("table_regions_indexed", 0),
                  "regiones_parciales": scope.get("table_regions_partial_or_unindexed", 0),
                  "operandos_primarios_usados": any(item.get("evidence_level") == "primary_observation_recalculation"
                                                  for item in report["findings"])},
        "codigo": {"archivos_encontrados": len(scripts), "inspeccion_estatica": report.get("code_inspection", []), "ejecutado": False},
        "errores": report.get("errors", []) + ([{"source": ".", "error": report["error"]}] if report.get("error") else []),
        "niveles_por_afirmacion": [{"afirmacion_id": item["id"], **finding.get("scoped_assessment", {
            "level": "C", "verdict": finding["verdict"]})} for item, finding in zip(dossier["afirmaciones"], report["findings"], strict=True)],
        "reproduccion_del_estudio": report.get("scientific_reproduction", {"status": "not_assessed"}),
    }
    assessed = sum(item["veredicto"] != Verdict.UNKNOWN.value for item in dossier["afirmaciones"])
    uncertain = len(dossier["afirmaciones"]) - assessed
    material = bool(dossier["problemas_documentados"] or uncertain or not assessed or report["status"] == "failed"
                    or scope.get("pages_omitted") or scope.get("pages_failed") or scope.get("table_regions_partial_or_unindexed"))
    if material:
        recommendation = ("Address the documented discrepancies and unresolved evidence before an editorial decision."
                          if english else "Resolver las discrepancias y los vacíos de evidencia antes de decidir la publicación.")
    else:
        recommendation = ("The evaluated claims support the stated scope. Request clarification of study-wide reproducibility."
                          if english else "Las afirmaciones evaluadas respaldan su alcance. Solicitar aclaraciones sobre la reproducibilidad integral.")
    dossier["recomendacion"] = {"decision": "Major revision" if material else "Minor revision",
                               "confianza": "baja" if material else "media", "justificacion": recommendation}
    validate_dossier(dossier)


def validate_dossier(dossier: dict) -> None:
    try:
        _validator().validate(dossier)
    except ValidationError as error:
        raise ValueError(f"Invalid dossier at {error.json_path}") from error
    if len(dossier["resumen"].split()) > 150:
        raise ValueError("Dossier summary exceeds 150 words")
    references = {}
    for name in ("afirmaciones", "evidencias", "comprobaciones"):
        ids = {entry["id"] for entry in dossier[name]}
        if len(ids) != len(dossier[name]):
            raise ValueError("Duplicate dossier identifiers")
        references[name] = ids
    for section in ("afirmaciones", "comprobaciones", "problemas_documentados"):
        for row in dossier[section]:
            for key, target in (("evidencia_ids", "evidencias"), ("afirmacion_ids", "afirmaciones"), ("comprobacion_ids", "comprobaciones")):
                if not set(row.get(key, [])) <= references[target]:
                    raise ValueError("Broken dossier reference")


def _plain(value: str) -> str:
    return re.sub(r"([\\\x60*_\[\]{}#!|()])", r"\\\1", escape(" ".join(value.split())))


def markdown(dossier: dict, language: str = "es") -> str:
    english = language == "en"
    lines = [f"# {_plain(dossier['articulo']['titulo'])}", "", _plain(dossier["resumen"])]
    for section, es, en in (
        ("afirmaciones", "Afirmaciones", "Claims"), ("comprobaciones", "Comprobaciones", "Checks"),
        ("evidencias", "Evidencias", "Evidence"), ("problemas_documentados", "Problemas documentados", "Documented issues"),
        ("informacion_faltante", "Información faltante", "Gaps"), ("preguntas_autores", "Preguntas a autores", "Questions for authors"),
    ):
        lines.extend(["", f"## {en if english else es}", ""])
        for entry in dossier[section]:
            if isinstance(entry, str):
                parts = [entry]
            elif section == "afirmaciones":
                parts = [entry["id"], entry["texto"], entry["veredicto"], entry["justificacion"], *entry["evidencia_ids"]]
            elif section == "comprobaciones":
                parts = [entry["id"], entry["metodo"], entry["detalle"], f"{'Reported' if english else 'Publicado'} {entry['publicado']}", f"{'Calculated' if english else 'Calculado'} {entry['calculado']} {entry['unidad']}", *entry["evidencia_ids"]]
            elif section == "evidencias":
                location = entry["ubicacion"]
                description = location.get("referencia") or f"filas {location['filas']}; columnas {location['columnas']}"
                parts = [entry["id"], entry["archivo"], description, entry.get("fragmento", ""), entry["auditoria"]["detalle"]]
            else:
                parts = [entry["detalle"], *entry["evidencia_ids"]]
            lines.append("- " + " · ".join(_plain(part) for part in filter(None, parts)))
    if diagnostics := dossier.get("diagnostico", {}).get("abstenciones"):
        lines.extend(["", "## Abstentions" if english else "## Abstenciones", ""])
        lines.extend("- " + " · ".join(_plain(item[key]) for key in ("afirmacion_id", "code", "action"))
                     for item in diagnostics)
    if profile := dossier.get("perfil_cientifico"):
        lines.extend(["", "## Execution profile" if english else "## Perfil de ejecución", "",
                      _plain(f"{profile['requested']} → {profile['effective']}")])
    if arithmetic := dossier.get("verificaciones_aritmeticas"):
        lines.extend(["", "## Published arithmetic · Level B" if english else "## Aritmética publicada · Nivel B", ""])
        for entry in arithmetic:
            route = entry["route"]
            line = [route["method_id"], entry["status"], entry["reason"]]
            if result := entry["calculation"]:
                line.extend([route["formula"], f"{result['reported']} → {result['signed_value']}", result["unit"]])
                line.extend(f"{item['path']} · {item['locator']} · {item['value']}" for item in entry["operands"])
            lines.append("- " + " · ".join(_plain(part) for part in line))
            if trace := route.get("deterministic_investigation"):
                label = "Independent documentary research" if english else "Investigación documental independiente"
                lines.append("  - " + _plain(f"{label} · {trace['reason']}"))
                roles = ", ".join(trace["missing_roles"])
                if roles and not entry["calculation"]:
                    label = "Document the missing roles" if english else "Documentar los roles faltantes"
                    lines.append("  - " + _plain(f"{label} · {roles}"))
                for search in trace["searches"]:
                    locations = [f"{item['path']} · {item['locator']}" for item in search["new_verified_definitions"]]
                    lines.append("    - " + " · ".join(_plain(part) for part in [search["role"], search["reason"], *locations]))
            if trace := route.get("model_proposal"):
                if "scientific_decision" not in trace:
                    continue
                label = "Local research" if english else "Investigación local"
                lines.append("  - " + _plain(f"{label} · {trace['research_result']}"))
                for search in trace["searches"]:
                    details = [search["role"], search["reason"]]
                    details.extend(f"{item['path']} · {item['locator']}" for item in search["new_verified_definitions"])
                    lines.append("    - " + " · ".join(_plain(part) for part in details))
    if shapes := dossier.get("formas_cientificas"):
        lines.extend(["", "## Scientific shapes" if english else "## Formas científicas", ""])
        for shape in shapes:
            items = [shape["source"], shape["region"], shape["kind"], *shape["candidate_methods"]]
            lines.append("- " + " · ".join(_plain(item) for item in items if item))
    if opportunities := dossier.get("oportunidades_descriptivas"):
        lines.extend(["", "## Descriptive calculations · Level B" if english else "## Cálculos descriptivos · Nivel B", ""])
        for entry in opportunities:
            lines.append("- " + " · ".join(_plain(str(item)) for item in (entry["source"], entry["status"], entry.get("reason", ""))))
            for result in entry["results"]:
                operands = [f"{item['locator']} = {item['value']}" for item in result["operands"]]
                anchors = [item["locator"] for item in result.get("group_locations", [result["group_location"]])]
                lines.append("  - " + " · ".join(_plain(item) for item in
                                                 [result["group"], result["exact_fraction"], *anchors, *operands]))
            for source in entry["source_declarations"]:
                lines.append("  - " + _plain(f"{source['path']} · {source['locator']}"))
            if total := entry.get("pooled_tabulated_totals"):
                label = "Sum of tabulated strata" if english else "Suma de los estratos tabulados"
                lines.append(f"  - {label} · {total['event_count']}/{total['population_count']} = {total['exact_fraction']}")
    rec = dossier["recomendacion"]
    confidence = {"baja": "low confidence", "media": "moderate confidence", "alta": "high confidence"}[rec["confianza"]] if english else f"confianza {rec['confianza']}"
    lines.extend(["", "## Recommendation" if english else "## Recomendación", "", _plain(f"{rec['decision']} ({confidence}). {rec['justificacion']}")])
    if execution := dossier.get("ejecucion_cientifica"):
        lines.extend(["", "## Scientific execution" if english else "## Ejecución científica", ""])
        keys = ("identidad_fuente_sha256", "niveles_por_afirmacion", "datos", "codigo", "errores", "recursos",
                "modelos_locales_usados", "modelos_configurados", "proveedor_api", "costo_api_comercial_usd")
        lines.extend("- " + _plain(f"{key} · {json.dumps(execution[key], ensure_ascii=False, sort_keys=True)}") for key in keys)
    return "\n".join(lines) + "\n"
