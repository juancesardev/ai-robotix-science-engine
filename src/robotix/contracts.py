"""Minimal typed contracts; full dossier schema is a later milestone."""
from dataclasses import dataclass
from enum import Enum

class Verdict(str, Enum):
    VERIFIED = "Verified"
    CONTRADICTED = "Contradicted"
    UNKNOWN = "Cannot be assessed"

@dataclass(frozen=True)
class Evidence:
    path: str
    locator: str
    sha256: str

    def __post_init__(self):
        from pathlib import PurePosixPath
        p = PurePosixPath(self.path)
        if not self.path or p.is_absolute() or ".." in p.parts or "\\" in self.path or ":" in self.path:
            raise ValueError("relative evidence path required")
        if not self.locator.strip():
            raise ValueError("locator required")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("SHA-256 required")
