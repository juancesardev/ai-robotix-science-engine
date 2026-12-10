"""Vertical checks for a reported probability and a published diagnostic fraction."""
import json
from math import comb
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pypdf import PdfReader, PdfWriter

from robotix.adaptive import GroupedModels, ProposalBudget, invoke
from robotix.aifirst_contract import EXTRACT, SELECT, InvestigationRequest, RequestScope
from robotix.audit import run_audit
from robotix.corpus import run_corpus
from robotix.hybrid import HybridOptions, StudyRetrieval
from robotix.ingestion import LocalCorpus
from robotix import prose_audit
from robotix.research import ROLE_QUERY
from test_m0 import write_pdf
from test_rc2_regression import Replay


class RescueAuditTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def make_comparison(self, *, second_method="", reported="0.02301"):
        study = self.root / "study"
        study.mkdir()
        write_pdf(study / "paper.pdf", "The original observations are available in readings.csv.\n"
                  "The observations in the two groups were independent.\nMethods\n"
                  "A two-sided Fisher exact test compared fault status failed between the coated group and the untreated group.\n"
                  f"{second_method}Results\nFor fault status failed, the coated group differed from the untreated group (p = {reported}).")
        with (study / "readings.csv").open("w", encoding="utf-8") as stream:
            stream.write("unit id,group,fault status\n")
            for group, failures in (("coated", 8), ("untreated", 2)):
                stream.writelines(f"{group}{i},{group},{'failed' if i < failures else 'passed'}\n" for i in range(10))
        return study

    def test_corpus_rebinds_a_probability_and_compares_a_reproduced_procedure(self):
        self.make_comparison()
        output = self.root / "reports"
        result = run_corpus(self.root / "study", output)
        article, = result["articles"]
        report = json.loads((output / article["report"]).read_bytes())
        finding, = report["findings"]
        # Two-sided hypergeometric tail for an 8/2 versus 2/8 table, independent of SciPy.
        probability = 2 * sum(Fraction(comb(10, n) * comb(10, 10 - n), comb(20, 10)) for n in (8, 9, 10))
        self.assertAlmostEqual(float(finding["calculation"]["signed_value"]), float(probability), 12)
        self.assertEqual((finding["claim"]["original_operation"], finding["verdict"], finding["scientific_level"]),
                         ("reported_p", "Verified", "A"))
        self.assertTrue(finding["contextual_task"]["scope_binding"]["method_location"]["locator"].startswith("page 1,"))
        self.assertEqual(report["stages"]["plans_authorized"], 1)
        self.assertTrue(finding["binding"]["executed"])

    def test_competing_methods_cannot_execute(self):
        second = "An uncorrected Pearson chi-square test compared fault status failed between coated group and untreated group.\n"
        study = self.make_comparison(second_method=second)
        with patch.object(prose_audit, "contingency", wraps=prose_audit.contingency) as kernel:
            finding, = run_audit(study)["findings"]
            self.assertEqual(finding["contextual_task"]["scope_binding"]["reason"], "COMPETING_METHODS_OR_SCOPE")
            kernel.assert_not_called()

    def test_source_revalidation_precedes_the_kernel(self):
        study = self.make_comparison()
        original = LocalCorpus.pages
        opens = 0

        def changed(corpus, name):
            nonlocal opens
            pages, digest = original(corpus, name)
            opens += 1
            return pages, digest if opens == 1 else "0" * 64

        with patch.object(LocalCorpus, "pages", changed), patch.object(prose_audit, "contingency") as kernel:
            finding, = run_audit(study)["findings"]
            self.assertIn("changed", finding["reason"])
            self.assertFalse(finding["binding"]["authorized"])
            kernel.assert_not_called()

    def test_published_diagnostic_claim_reaches_the_aggregate_router(self):
        write_pdf(self.root / "paper.pdf", "In the validation results, sensitivity in the eligible cohort was 0.80.")
        (self.root / "counts.csv").write_text("cohort,outcome,hits,misses\neligible cohort,sensitivity,9,3\n", encoding="utf-8")
        (self.root / "notes.md").write_text("counts.csv: published results\n", encoding="utf-8")
        (self.root / "roles.csv").write_text(
            "file,column,role,metric,population,unit,reference standard\n"
            "counts.csv,hits,true_positives,sensitivity,eligible cohort,count,reference screen\n"
            "counts.csv,misses,false_negatives,sensitivity,eligible cohort,count,reference screen\n", encoding="utf-8")
        report = run_audit(self.root)
        calculation, = report["published_arithmetic"]
        self.assertEqual((calculation["scope"], calculation["status"], calculation["calculation"]["signed_value"]),
                         ("B", "inconsistent", "3/4"))
        finding, = report["findings"]
        self.assertEqual(finding["scoped_assessment"]["verdict"], "Contradicted")
        self.assertEqual(finding["verdict"], "Cannot be assessed")
        self.assertEqual(report["stages"]["level_A_claim_procedures"], 0)

    def test_page_reference_recovers_only_the_requested_physical_page(self):
        write_pdf(self.root / "first.pdf", "See the sample design in PDF page 65.")
        write_pdf(self.root / "target.pdf", "The observations in the two groups were independent.")
        writer = PdfWriter()
        writer.append(PdfReader(self.root / "first.pdf"))
        for _ in range(63):
            writer.add_blank_page(120, 120)
        writer.append(PdfReader(self.root / "target.pdf"))
        writer.write(self.root / "study.pdf")
        pages, _ = LocalCorpus(self.root, max_pages=64, layout_recovery=True).pages("study.pdf")
        self.assertEqual(len(pages), 65)
        self.assertIn("independent", pages[64])
        self.assertEqual(pages.diagnostics[63]["state"], "no_text")
        self.assertEqual(pages.focused_recovery[0]["page"], 65)
        self.assertEqual(pages.focused_recovery[0]["state"], "processed")

    def test_complete_json_at_token_limit_and_truncated_json_remain_distinct(self):
        class AtLimit(Replay):
            def generate_bounded(self, prompt, **options):
                result = super().generate_bounded(prompt, **options)
                self.last_generation["stop_reason"] = "output_limit"
                return result if complete else result[:-1]

        request = InvestigationRequest(EXTRACT, RequestScope("private", "fixture"), ())
        for complete in (True, False):
            with self.subTest(complete=complete):
                result = invoke(AtLimit([{"results": None}], []), request, lambda _: True, model_name="QWEN")
                self.assertEqual(result["status"], "abstained" if complete else "rejected")
                self.assertEqual(result["stop_reason"], "output_limit")
                self.assertFalse(result["scientifically_authorized"])

    def test_second_model_follows_an_open_claim_using_an_exclusive_lease(self):
        article = self.root / "example"
        article.mkdir()
        write_pdf(article / "paper.pdf", "The published proportion of trial completion in evening sessions was 0.40.")
        (article / "table.csv").write_text("Cohort,Outcome,Events,stock list,safety time\nevening sessions,trial completion,10,25,7\n")
        (article / "origin.md").write_text("table.csv: published results\n")
        (article / "terms.csv").write_text("File,Column,Definition,Unit,Metric,Population\n"
            "table.csv,stock list,Number of eligible observations,count,trial completion,evening sessions\n"
            "table.csv,safety time,Average minutes,count,trial completion,evening sessions\n")
        primary_history, secondary_history = [], []
        capabilities = {"QWEN": EXTRACT, "MEDGEMMA": SELECT}

        def readiness(name, _adapter):
            return {"status": "proposal_only", "capabilities": {capabilities[name]: {"decision": "eligible"}}}

        models = GroupedModels({"QWEN": lambda: Replay([{"results": []}], primary_history),
                                "MEDGEMMA": lambda: Replay([{"decision": "relevant", "candidate": "E001"}], secondary_history)},
                               readiness, budget=ProposalBudget(calls=2), protocol="rc5",
                               memory=lambda **_: {"observed": True, "allocated_bytes": [0, 0], "reserved_bytes": [0, 0]})
        recover = StudyRetrieval.recover

        def cutoff(retrieval, query, fragments):
            selected, ranking = recover(retrieval, query, fragments)
            if query.text == ROLE_QUERY["population_count"]:
                definition = next(item for item in fragments if "stock list" in item.text)
                ranking["candidate_pool"] = [definition.id]
                selected = [item for item in selected if item.id != definition.id]
            return selected, ranking

        output = self.root / "reports"
        with patch.object(StudyRetrieval, "recover", cutoff):
            collection = run_corpus(article, output, hybrid=HybridOptions("M4", classifier=False), models=models)
        row, = collection["articles"]
        report = json.loads((output / row["report"]).read_bytes())
        followup = report["ai_first"]["cross_investigation"]
        self.assertTrue(followup["accepted_new_result"])
        self.assertEqual((followup["primary_model_used"], followup["model"]), ("QWEN", "MEDGEMMA"))
        self.assertEqual((len(primary_history), len(secondary_history), row["llm_calls"]), (1, 1, 2))
        self.assertEqual(report["published_arithmetic"][0]["calculation"]["signed_value"], "2/5")
        self.assertEqual(report["dossier"]["ejecucion_cientifica"]["modelos_locales_usados"], ["MEDGEMMA", "QWEN"])
