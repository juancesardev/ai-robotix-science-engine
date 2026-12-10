"""Run a four-study synthetic rescue control with an independent numerical reference."""
import argparse
from fractions import Fraction
from hashlib import sha256
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

from robotix.audit import run_audit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_m0 import write_pdf


def seed(base):
    design = "The observations in the two groups were independent.\n"
    fisher = "A two-sided Fisher exact test compared fault status failed between the coated group and the untreated group.\n"
    chi = "An uncorrected Pearson chi-square test compared fault status failed between coated group and untreated group.\n"
    for name in ("primary", "ambiguous"):
        study = base / name
        study.mkdir(parents=True)
        write_pdf(study / "paper.pdf", "The original observations are available in readings.csv.\n" + design + "Methods\n"
                  + fisher + (chi if name == "ambiguous" else "")
                  + "Results\nFor fault status failed, the coated group differed from the untreated group (p = 0.02301).")
        rows = (f"{cohort}{i},{cohort},{'failed' if i < failures else 'passed'}"
                for cohort, failures in (("coated", 8), ("untreated", 2)) for i in range(10))
        (study / "readings.csv").write_text("unit id,group,fault status\n" + "\n".join(rows) + "\n", encoding="utf-8")
    study = base / "aggregate"
    study.mkdir()
    write_pdf(study / "paper.pdf", "In the validation results, sensitivity in the eligible cohort was 0.80.")
    (study / "counts.csv").write_text("cohort,outcome,hits,misses\neligible cohort,sensitivity,9,3\n", encoding="utf-8")
    (study / "notes.md").write_text("counts.csv: published results\n", encoding="utf-8")
    (study / "roles.csv").write_text("file,column,role,metric,population,unit,reference standard\n"
        "counts.csv,hits,true_positives,sensitivity,eligible cohort,count,reference screen\n"
        "counts.csv,misses,false_negatives,sensitivity,eligible cohort,count,reference screen\n", encoding="utf-8")
    study = base / "documentary"
    study.mkdir()
    write_pdf(study / "paper.pdf", "Results\nThe two-sided z = 2.0, raw p = 0.80.")


def reference():
    fisher = 2 * sum(Fraction(comb(10, n) * comb(10, 10 - n), comb(20, 10)) for n in (8, 9, 10))
    return {"fisher_two_sided": float(fisher), "published_diagnostic": str(Fraction(9, 12))}


def evaluate(base):
    outcomes = {}
    for study in sorted(base.iterdir()):
        report = run_audit(study)
        outcomes[study.name] = {
            "findings": [{"verdict": item.get("scoped_assessment", {}).get("verdict", item["verdict"]),
                          "scope": item.get("scientific_level", item.get("scoped_assessment", {}).get("level", "C")),
                          "calculation": item["calculation"], "citation": item["claim"]["evidence"],
                          "method": item.get("method_declaration")}
                         for item in report["findings"]],
            "arithmetic": [{"status": item["status"], "calculation": item["calculation"]}
                           for item in report["published_arithmetic"]],
            "documentary": report["forensic_checks"],
            "plan_counts": {field: report["stages"].get(field) for field in (
                "operations_executed", "arithmetic_executed", "plans_authorized", "primary_kernels_executed")},
        }
    return {"data_kind": "authored_synthetic",
            "input_sha256": {p.relative_to(base).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(base.glob("*/*"))},
            "independent_reference": reference(), "outcomes": outcomes}


def verify(result):
    outcomes = result["outcomes"]
    primary, = outcomes["primary"]["findings"]
    assert (primary["scope"], primary["verdict"]) == ("A", "Verified")
    assert abs(float(primary["calculation"]["signed_value"]) - result["independent_reference"]["fisher_two_sided"]) < 1e-12
    assert outcomes["primary"]["plan_counts"]["primary_kernels_executed"] == 1
    aggregate, = outcomes["aggregate"]["findings"]
    assert (aggregate["scope"], aggregate["verdict"]) == ("B", "Contradicted")
    arithmetic, = outcomes["aggregate"]["arithmetic"]
    assert arithmetic["calculation"]["signed_value"] == result["independent_reference"]["published_diagnostic"]
    ambiguous, = outcomes["ambiguous"]["findings"]
    assert ambiguous["verdict"] == "Cannot be assessed" and outcomes["ambiguous"]["plan_counts"]["plans_authorized"] == 0
    documentary, = outcomes["documentary"]["documentary"]
    assert documentary["state"] == "inconsistent" and outcomes["documentary"]["plan_counts"]["operations_executed"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="apply the RC6 acceptance gate")
    options = parser.parse_args()
    with TemporaryDirectory(prefix="robotix-rc6-vertical-") as directory:
        root = Path(directory)
        seed(root)
        result = evaluate(root)
    if options.verify:
        verify(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
