"""Experimental starter-collection adapters; no automatic scientific verdicts.

Run after the RC6 corpus audit, inside the authorized offline environment.
No expected numeric answers are embedded. All outputs remain local.
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
from statistics import median

from .ingestion import LocalCorpus
from .observations import read_tables


def norm(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def missing(value):
    return str(value).strip().casefold() in {"", "na", "n/a", "nan", "none", "null"}


def numeric(value):
    d = Decimal(str(value).strip())
    if not d.is_finite():
        raise ValueError("Nonfinite operand")
    return Fraction(d)


def count(value):
    n = numeric(value)
    if n < 0 or n.denominator != 1:
        raise ValueError("Invalid count")
    return int(n)


SCHEMAS = {
    "incidence": ("genotype_score_min", "genotype_score_max",
                  "participants_at_risk", "incident_diabetes_cases"),
    "discrimination": ("model", "c_statistic_without_score", "c_statistic_with_score"),
    "diagnostic": ("Patient ID #", "Primary tumor sample ID #", "Tumor type",
                   "AJCC Stage", "CancerSEEK Test Result"),
    "survival": ("idh1_status", "n_in_survival_analysis", "median_overall_survival_years"),
    "nuclei": ("low-quality nuclei", "total nuclei"),
    "allele": ("allele", "familial_alzheimers_frequency",
               "study_controls_frequency", "reference_20_controls_frequency"),
}
CONTROL_LABELS = {"healthy", "healthy control", "healthy controls", "control", "controls",
                  "normal", "normal control", "normal controls", "no cancer", "non cancer",
                  "healthy subjects"}
NOTE = re.compile(r"^\s*(?:[*†‡§]+|notes?\s*[:.]|abbreviations?\s*[:.]|footnotes?\s*[:.])", re.I)
DEFINITION = re.compile(r"[:=;]|\b(?:means|indicates|represents|denotes|defined as|not applicable|"
                        r"not available|abbreviation|refer to|see table)\b", re.I)
CONTROL_N = re.compile(r"(\d[\d,]*)\s+(?:apparently\s+)?healthy\s+(?:controls?|individuals?|subjects?)", re.I)
CANCER_N = re.compile(r"(\d[\d,]*)\s+(?:cancer patients|patients with [^.;]{0,100}?\bcancers?\b)", re.I)
CONTROL_POS = re.compile(r"(\d[\d,]*)\s+(?:of|out of)\s+(?:the\s+)?(\d[\d,]*)\s+"
                         r"(?:apparently\s+)?healthy\s+controls?\s+(?:were\s+)?"
                         r"(?:scored\s+positive|tested\s+positive|positive)", re.I)
SPEC = re.compile(r"\bspecificity\b[^.;]{0,100}?(>|≥|greater than|more than|at least)\s*(\d+(?:\.\d+)?)\s*%", re.I)
MED = re.compile(r"(?:tests?\s+were\s+positive\s+in\s+a\s+median\s+of|median\s+sensitivity\s+of)"
                 r"\s+(\d+(?:\.\d+)?)\s*%\s+(?:of|across|for)\s+(?:the\s+)?"
                 r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+cancer\s+types", re.I)
WORDS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))


def inspect_table(study, table, schema, report, corpus):
    h = [norm(x) for x in table.headers]
    def pos(name):
        return h.index(norm(name))
    def read(row, name):
        i = pos(name)
        if i in row.invalid:
            raise ValueError("Invalid operand cell")
        return row.values[i]
    def loc(row, *names):
        return [table.cell(row, pos(n)) for n in names]
    out, checks = [], []
    def emit(metric, value, locations, **extra):
        out.append(dict(study=study, metric=metric, value=float(value), exact_value=str(value),
                        source=table.path, region=table.sheet, sha256=table.sha256,
                        operand_locations=locations, claim_verified=False,
                        scope="descriptive_recalculation", **extra))

    if schema == "incidence":
        for r in table.rows:
            n = count(read(r, "participants_at_risk"))
            e = count(read(r, "incident_diabetes_cases"))
            if not 0 <= e <= n or n == 0:
                raise ValueError("Invalid nested counts")
            emit("genotype_group_incidence", Fraction(e, n), loc(r, *SCHEMAS[schema]))
    elif schema == "discrimination":
        for r in table.rows:
            a = numeric(read(r, "c_statistic_without_score"))
            b = numeric(read(r, "c_statistic_with_score"))
            if not (0 <= a <= 1 and 0 <= b <= 1):
                raise ValueError("Invalid C statistic")
            emit("c_statistic_absolute_improvement", b-a, loc(r, *SCHEMAS[schema]))
    elif schema == "survival":
        if len(table.rows) != 2:
            raise ValueError("Expected two groups")
        if len({read(r, "idh1_status") for r in table.rows}) != 2:
            raise ValueError("Ambiguous survival groups")
        values = [numeric(read(r, "median_overall_survival_years")) for r in table.rows]
        if min(values) < 0:
            raise ValueError("Invalid survival duration")
        cells = [c for r in table.rows for c in loc(r, *SCHEMAS[schema])]
        emit("absolute_difference_survival_medians", abs(values[0]-values[1]), cells,
             unit="years", limitation="Not a log-rank test")
        if min(values) > 0:
            emit("ratio_of_survival_medians", max(values)/min(values), cells, limitation="Not a hazard ratio")
    elif schema == "nuclei":
        a = b = 0
        for r in table.rows:
            low = count(read(r, "low-quality nuclei"))
            total = count(read(r, "total nuclei"))
            if low > total:
                raise ValueError("Invalid nested counts")
            a += low
            b += total
        if not b:
            raise ValueError("Zero denominator")
        emit("pooled_low_quality_nuclei_fraction", Fraction(a,b),
             [c for r in table.rows for c in loc(r, *SCHEMAS[schema])],
             limitation="Tabulated pooled fraction; not subject-level inference")
    elif schema == "allele":
        for field in SCHEMAS[schema][1:]:
            values = [numeric(read(r, field)) for r in table.rows]
            if min(values) < 0:
                raise ValueError("Invalid allele frequency")
            emit("sum_of_reported_allele_frequencies", sum(values),
                 [c for r in table.rows for c in loc(r, "allele", field)],
                 population=field, limitation="Original frequency scale; no inferred counts")
    elif schema == "diagnostic":
        p,t,s,o = map(pos, ("Patient ID #","Tumor type","AJCC Stage","CancerSEEK Test Result"))
        patients = set()
        groups, stages = defaultdict(Counter), defaultdict(Counter)
        group_cells, stage_cells = defaultdict(list), defaultdict(list)
        excluded, assigned_rows = [], []
        for r in table.rows:
            if {p,t} & r.invalid or missing(r.values[p]) or missing(r.values[t]):
                excluded.append(r)
                continue
            patient = str(r.values[p]).strip()
            if patient in patients:
                raise ValueError("Repeated patient; scope review required")
            patients.add(patient)
            assigned_rows.append(r)
            tumor, stage = norm(r.values[t]), norm(r.values[s])
            raw = str(r.values[o]).strip().casefold()
            status = raw if o not in r.invalid and raw in {"positive","negative"} else "unknown"
            groups[tumor][status] += 1
            group_cells[tumor].extend(loc(r, "Tumor type", "CancerSEEK Test Result"))
            if s not in r.invalid and stage and not missing(r.values[s]):
                stages[stage][status] += 1
                stage_cells[stage].extend(loc(r, "AJCC Stage", "CancerSEEK Test Result"))
        if not assigned_rows:
            raise ValueError("No assigned records")
        for dimension, bins, cells in (("tumor_type",groups,group_cells), ("stage",stages,stage_cells)):
            for name, c in bins.items():
                a,b,u = c["positive"], c["negative"], c["unknown"]
                n = a+b+u
                if a+b:
                    emit("recorded_positive_fraction", Fraction(a,a+b), cells[name], dimension=dimension,
                         group=name, positive=a, negative=b, unknown=u,
                         coverage=float(Fraction(a+b,n)),
                         minimum=float(Fraction(a,n)), maximum=float(Fraction(a+u,n)))
        resolution = []
        last = max(r.number for r in assigned_rows)
        for r in excluded:
            populated = [(i,str(v).strip()) for i,v in enumerate(r.values) if not missing(v)]
            status = "UNRESOLVED"
            if not populated and not r.invalid:
                status = "EMPTY_ROW"
            elif len(populated) == 1:
                i, text = populated[0]
                if (r.number > last and i not in r.invalid and missing(r.values[t])
                    and str(r.values[o]).strip().casefold() not in {"positive","negative"}
                    and (NOTE.search(text) or (len(re.findall(r"[A-Za-z]{2,}",text)) >= 5 and DEFINITION.search(text)))):
                    status = "DOCUMENTED_FOOTNOTE"
            resolution.append(dict(row=r.number, location=r.locator, classification=status))
        remaining = sum(r["classification"] == "UNRESOLVED" for r in resolution)
        controls = [name for name in groups if name in CONTROL_LABELS]
        if len(controls) == 1 and not any(c["unknown"] for c in groups.values()):
            control = groups[controls[0]]
            cancer = [c for name,c in groups.items() if name not in controls]
            hn, cn = sum(control.values()), sum(sum(c.values()) for c in cancer)
            if hn and cn:
                fp, tn = control["positive"],control["negative"]
                spec = Fraction(tn,hn)*100
                med = median([Fraction(c["positive"],sum(c.values())) for c in cancer])*100
                pooled = Fraction(sum(c["positive"] for c in cancer),cn)*100
                papers = [n for n in report.get("declared_sources",[]) if n.get("kind")=="article"
                          and n["path"].lower().endswith(".pdf")]
                if len(papers) == 1:
                    paper = papers[0]
                    pages,digest = corpus.pages(paper["path"])
                    if paper.get("declared_sha256") and paper["declared_sha256"] != digest:
                        raise ValueError("Article digest mismatch")
                    docs = [(i+1,re.sub(r"\s+"," ",v.replace("\u00ad","")).strip())
                            for i,v in enumerate(pages)]
                    integer = lambda v: int(v.replace(",",""))
                    hc = [(page,m.group(0)) for page,txt in docs for m in CONTROL_N.finditer(txt) if integer(m[1])==hn]
                    cc = [(page,m.group(0)) for page,txt in docs for m in CANCER_N.finditer(txt) if integer(m[1])==cn]
                    def compare(metric,reported,calculated,agrees,page,m,extra=None):
                        checks.append(dict(study=study,metric=metric,reported=reported,
                                           calculated=float(calculated),numeric_agreement=bool(agrees),
                                           status="SCOPE_CONFIRMATION_REQUIRED",claim_verified=False,
                                           article=paper["path"],page=page,article_sha256=digest,
                                           claim_evidence=m.group(0),workbook=table.path,sheet=table.sheet,
                                           workbook_sha256=table.sha256,cohort_counts_match=bool(hc and cc),
                                           control_cohort=hc,cancer_cohort=cc,
                                           unresolved_rows=remaining,row_resolution=resolution,
                                           group_counts={k:dict(v) for k,v in groups.items()},
                                           operand_locations=[c for cells in group_cells.values() for c in cells],
                                           independent_reproduction=False,**(extra or {})))
                    for page,txt in docs:
                        for m in CONTROL_POS.finditer(txt):
                            compare("positive_healthy_controls",integer(m[1]),fp,
                                    integer(m[1])==fp and integer(m[2])==hn,page,m)
                        for m in SPEC.finditer(txt):
                            op, threshold = m[1].lower(),Fraction(m[2])
                            agrees = spec>=threshold if op in {"≥","at least"} else spec>threshold
                            compare("specificity_threshold",m[1]+" "+m[2]+"%",spec,agrees,page,m)
                        for m in MED.finditer(txt):
                            label=m[2].lower()
                            n=int(label) if label.isdigit() else WORDS[label]
                            printed=Fraction(m[1])
                            decimals=len(m[1].split(".")[1]) if "." in m[1] else 0
                            agrees=abs(med-printed)<=Fraction(1,2*10**decimals) and n==len(cancer)
                            compare("median_sensitivity",float(printed),med,agrees,page,m,
                                    {"reported_groups":n,"calculated_groups":len(cancer)})
                # These are clinical metric candidates, not verified claims.
                for metric,value in (("specificity_candidate_pct",spec),
                                     ("pooled_sensitivity_candidate_pct",pooled),
                                     ("median_sensitivity_candidate_pct",med)):
                    emit(metric,value,[c for cells in group_cells.values() for c in cells],
                         unresolved_rows=remaining,limitation="Cohort and reference standard scope pending")
    return out, checks


def run(root, reports, output):
    root, reports, output = map(Path,(root,reports,output))
    if output.resolve() == reports.resolve() or reports.resolve() in output.resolve().parents:
        raise ValueError("Use a separate output directory outside original reports")
    index=json.loads((reports/"index.json").read_text())
    results, comparisons, summary = [], [], []
    for article in index["articles"]:
        study=article["article"]
        if Path(study).name != study:
            raise ValueError("Unexpected study identifier")
        matches=list(reports.rglob(article["report"]))
        if len(matches)!=1:
            raise ValueError("Ambiguous report")
        report=json.loads(matches[0].read_text())
        corpus=LocalCorpus(root/study)
        cached, blocked, adapters = {}, Counter(), Counter()
        before=len(results)
        for profile in report.get("column_profiles",[]):
            if not profile.get("complete"):
                continue
            headers=[norm(c.get("column","")) for c in profile.get("columns",[])]
            schemas=[name for name,fields in SCHEMAS.items()
                     if all(headers.count(norm(f))==1 for f in fields)]
            if not schemas:
                continue
            path=profile["path"]
            notes=[n for n in report.get("declared_sources",[]) if n.get("path")==path]
            if not notes or any(n.get("integrity") in {"mismatch","unavailable"}
                                or n.get("kind") in {"correction","retraction"} for n in notes):
                blocked["source_not_eligible"]+=1
                continue
            try:
                if path not in cached:
                    cached[path]=read_tables(corpus,path)
                candidates=[t for t in cached[path] if t.sheet==profile.get("sheet") and t.complete]
                if len(candidates)!=1:
                    raise ValueError("Ambiguous table")
                table=candidates[0]
                if [norm(x) for x in table.headers]!=headers:
                    raise ValueError("Schema mismatch")
                if any(n.get("declared_sha256") and n["declared_sha256"]!=table.sha256 for n in notes):
                    raise ValueError("Source digest mismatch")
                for schema in schemas:
                    r,c=inspect_table(study,table,schema,report,corpus)
                    results.extend(r)
                    comparisons.extend(c)
                    adapters[schema]+=len(r)
            except Exception as exc:
                blocked[type(exc).__name__]+=1
        row=dict(study=study,calculations=len(results)-before,adapters=dict(adapters),blocked=dict(blocked))
        summary.append(row)
        print(json.dumps(row),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    for filename,data in (("calculations.json",results),("comparisons.json",comparisons),("summary.json",summary)):
        (output/filename).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    metrics=dict(studies=len(summary),descriptive_calculations=len(results),
                 comparisons=len(comparisons),numeric_agreements=sum(c["numeric_agreement"] for c in comparisons),
                 distinct_agreements=len({(c["study"],c["metric"]) for c in comparisons if c["numeric_agreement"]}),
                 verified_claims=0,independent_reproductions=0)
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",type=Path)
    p.add_argument("reports",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.corpus,a.reports,a.output)


if __name__=="__main__":
    main()
