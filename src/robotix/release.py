"""Identify the packaged code and runtime without reading Git or the network."""
import json
import platform
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files

MILESTONE = "M1.0 RC6 Scientific Rescue"
DISTRIBUTION_VERSION = "0.2.0rc6"


@lru_cache(maxsize=1)
def runtime() -> dict:
    stamp = files("robotix").joinpath("schemas/build_revision.json")
    source_commit = json.loads(stamp.read_text(encoding="utf-8"))["source_commit"] if stamp.is_file() else None
    packages = {}
    for name in ("pypdf", "openpyxl", "defusedxml", "numpy", "scipy", "pandas", "jsonschema", "rpds-py", "xlrd", "pyreadr"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"milestone": MILESTONE, "version": DISTRIBUTION_VERSION, "source_commit": source_commit,
            "python": platform.python_version(), "architecture": platform.machine(), "dependencies": packages}
