import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from robotix.audit import run_audit
from robotix.ingestion import COLUMNS, LocalCorpus


def write_pdf(path, text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=900, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    lines = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in text.splitlines()
    ]
    commands = " T* ".join(f"({line}) Tj" for line in lines)
    stream.set_data(f"BT /F1 11 Tf 12 TL 10 150 Td {commands} ET".encode("ascii"))
    page.replace_contents(stream)
    writer.write(path)


class AuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.article = Path(directory.name)
        self.csv = "data.csv"

    def claim(self, magnitude="20", direction="decreased", prefix="", unit="minutes", change_unit="%"):
        write_pdf(
            self.article / "unseen-study.pdf",
            f"{prefix}Aggregate result: Median wait for library visitors ({unit}) {direction} "
            f"by {magnitude}{change_unit} from baseline to follow-up.",
        )

    def data(self, baseline="10", after="8", population="library visitors", duplicate=False, unit="minutes"):
        with (self.article / self.csv).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            row = ["Median wait", population, "baseline to follow-up", unit, baseline, after]
            writer.writerow(row)
            if duplicate:
                writer.writerow(row)

    def finding(self):
        return run_audit(self.article, (self.csv,))["findings"][0]

    def test_three_verdicts_and_provenance(self):
        self.data()
        for percent, expected in (("20", "Verified"), ("25", "Contradicted")):
            with self.subTest(percent=percent):
                self.claim(percent)
                result = self.finding()
                self.assertEqual(result["verdict"], expected)
                self.assertEqual(result["level"], "aggregate recalculation")
                self.assertEqual(result["calculation"]["signed_value"], "-20")
                self.assertEqual(result["operands"][0]["locator"], "CSV physical row 2, column baseline")
        self.data(baseline="0")
        self.assertEqual(self.finding()["verdict"], "Cannot be assessed")
        self.assertIsNone(self.finding()["calculation"])

    def test_mismatch_circularity_and_duplicate(self):
        self.claim()
        self.data()
        self.assertEqual(run_audit(self.article)["findings"][0]["verdict"], "Cannot be assessed")
        self.data(population="staff")
        self.assertEqual(self.finding()["verdict"], "Cannot be assessed")
        self.data(duplicate=True)
        self.assertIn("Multiple", self.finding()["reason"])

    def test_precision_and_direction(self):
        self.data(baseline="99", after="79")
        self.claim("20")
        self.assertEqual(self.finding()["verdict"], "Verified")
        self.claim("20.0")
        self.assertEqual(self.finding()["verdict"], "Contradicted")
        self.claim("20", direction="increased")
        self.assertEqual(self.finding()["verdict"], "Contradicted")

    def test_absolute_and_percentage_point_change(self):
        self.claim("2", change_unit=" minutes")
        self.data()
        self.assertEqual(self.finding()["calculation"]["operation_id"], "O02.absolute_change")
        self.assertEqual(self.finding()["verdict"], "Verified")
        self.claim("20", unit="percent", change_unit=" percentage points")
        self.data(baseline="50", after="30", unit="percent")
        self.assertEqual(self.finding()["calculation"]["unit"], "percentage points")
        self.assertEqual(self.finding()["verdict"], "Verified")
        self.claim("20", unit="percent")
        self.assertEqual(self.finding()["verdict"], "Contradicted")
        self.claim("20", change_unit=" percentage points")
        self.data()
        self.assertEqual(self.finding()["verdict"], "Cannot be assessed")

    def test_non_claims_and_malformed_data(self):
        self.claim(prefix="It is false that ")
        self.data()
        self.assertEqual(run_audit(self.article, (self.csv,))["findings"], [])
        self.claim()
        self.data(after="NaN")
        self.assertEqual(self.finding()["verdict"], "Cannot be assessed")
        (self.article / self.csv).write_text("wrong,headers\n10,8\n")
        self.assertEqual(self.finding()["verdict"], "Cannot be assessed")

    def test_changed_source_abstains(self):
        self.claim()
        self.data()
        original = LocalCorpus.rows
        reads = 0

        def rows(corpus, name):
            nonlocal reads
            reads += 1
            if reads == 2:
                self.data(after="7")
            return original(corpus, name)

        with patch.object(LocalCorpus, "rows", rows):
            self.assertEqual(self.finding()["verdict"], "Cannot be assessed")

    def test_symlink_and_budget(self):
        self.claim()
        self.data()
        link = self.article / "linked.csv"
        link.symlink_to(self.article / self.csv)
        self.assertEqual(run_audit(self.article, (link.name,))["status"], "partial")
        with self.assertRaisesRegex(ValueError, "byte budget"):
            LocalCorpus(self.article, max_bytes=2).rows(self.csv)

    def test_later_workbook_sheet_and_formula_abstention(self):
        self.claim()
        workbook = Workbook()
        workbook.active.append(["Notes", "No data on the first sheet"])
        sheet = workbook.create_sheet("Actual data")
        sheet.append(COLUMNS)
        sheet.append(["Median wait", "library visitors", "baseline to follow-up", "minutes", 10, 8])
        name = "independent.xlsx"
        target = self.article / name
        workbook.save(target)
        result = run_audit(self.article, independent_xlsx=(name,))["findings"][0]
        self.assertEqual(result["verdict"], "Verified")
        self.assertEqual(result["operands"][0]["locator"], "XLSX sheet 'Actual data', row 2, column baseline")
        sheet["F2"] = "=4+4"
        workbook.save(target)
        result = run_audit(self.article, independent_xlsx=(name,))["findings"][0]
        self.assertEqual(result["verdict"], "Cannot be assessed")
        self.assertIn("could not be audited", result["reason"])
        with self.assertRaisesRegex(ValueError, "container policy"):
            LocalCorpus(self.article, max_workbook_expansion=1).workbook_rows(name)

    def test_cli_and_location_independence(self):
        self.claim()
        self.data()
        result = subprocess.run(
            [sys.executable, "-m", "robotix", str(self.article), "--independent-csv", self.csv],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(result.stdout)
        renamed = self.article / "renamed"
        renamed.mkdir()
        for name in ("unseen-study.pdf", self.csv):
            (self.article / name).rename(renamed / name)
        self.assertEqual(report, run_audit(renamed, (self.csv,)))

class CollectionTests(unittest.TestCase):
    def test_failure_isolated_and_report_atomically_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "empty").mkdir()
            manifest = root / "batch.json"
            manifest.write_text('{"missing": [], "empty": []}')
            output = root / "result.json"
            subprocess.run(
                [sys.executable, "-m", "robotix", "--manifest", str(manifest), "--output", str(output)],
                check=True, capture_output=True, text=True,
            )
            articles = json.loads(output.read_text())["articles"]
            self.assertEqual(articles["missing"]["status"], "failed")
            self.assertEqual(articles["empty"]["status"], "partial")
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["batch.json", "empty", "result.json"])

    def test_manifest_rejects_nonlocal_input(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "batch.json"
            manifest.write_text('{"../outside": []}')
            result = subprocess.run(
                [sys.executable, "-m", "robotix", "--manifest", str(manifest)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("local directory", result.stderr)
