"""Competition scope for disallowed review, correction and reanalysis material."""
from pathlib import PurePosixPath
import re

from .retrieval import key

EXCLUDED = {"correction", "retraction", "external_review", "external_reanalysis", "restricted"}
MARKER = re.compile(
    r"^(?:correction(?: pdf| notice| to .+)?|(?:author|publisher) correction(?: to .+)?|"
    r"erratum(?: to .+)?|corrigendum(?: to .+)?|retraction(?: notice| of .+)?|"
    r"peer review report|reviewer report|(?:third party|external|independent) "
    r"(?:review|evaluation|assessment|reanalysis|re analysis)(?: of .+)?)$"
)


def exclusion_label(value):
    return bool(MARKER.fullmatch(key(value)[:180]))


def inventory_exclusions(inventory, metadata):
    result = {name: {"path": name, "reason": "EXCLUDED_DOCUMENT_LABEL"}
              for name in inventory if exclusion_label(PurePosixPath(name).stem)}
    for note in metadata.sources:
        if note.kind in EXCLUDED:
            result[note.path] = {"path": note.path, "reason": "EXCLUDED_DECLARED_MATERIAL",
                                 "material": note.kind, "policy": "excluded_from_science_and_recovery"}
    return result


def excluded_pdf(title, pages):
    if title and exclusion_label(title):
        return True
    for page in pages:
        for line in page.splitlines():
            if len(line.strip()) <= 180 and exclusion_label(line.strip()):
                return True
    return False
