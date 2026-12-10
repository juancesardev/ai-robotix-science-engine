"""Prepare already downloaded or resident models for a trusted Kaggle notebook."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import sys

from .hybrid import HybridOptions
from .hybrid_models import BGE, MEDGEMMA, attest_snapshot, load_bge, load_medgemma


def _configured(variable, fallback):
    return Path(os.environ.get(variable, str(fallback)))


def prepare_session(profile, manifest_directory, *, model=None, processor=None, embedding_model=None,
                    attest=False, existing_manifests=None):
    if profile == "M0":
        return HybridOptions()
    if profile not in {"M1", "M2"}:
        raise ValueError("profile must be M0, M1 or M2")
    output = Path(manifest_directory)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    errors = []
    encoder = generator = None

    def get_manifest(name, location, identity):
        default = (existing_manifests or {}).get(name, output / f"{name}.json")
        manifest = _configured(f"ROBOTIX_{name.upper()}_MANIFEST", default)
        if not manifest.exists() and attest:
            attest_snapshot(location, identity, manifest)
        return manifest

    bge_path = _configured("ROBOTIX_EMBEDDING_PATH", "/kaggle/working/models/bge-small-en-v1.5")
    try:
        encoder = load_bge(bge_path, get_manifest("embedding", bge_path, BGE), model=embedding_model)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, AttributeError) as error:
        errors.append(f"embedding_unavailable_{type(error).__name__}")
    if profile == "M2":
        medgemma_path = _configured("ROBOTIX_MEDGEMMA_PATH", "/kaggle/working/models/medgemma2")
        try:
            generator = load_medgemma(medgemma_path, get_manifest("medgemma", medgemma_path, MEDGEMMA),
                                      model=model, processor=processor)
        except (ImportError, OSError, ValueError, RuntimeError, TypeError, AttributeError) as error:
            errors.append(f"medgemma_unavailable_{type(error).__name__}")
    return HybridOptions(profile, encoder, generator, startup_errors=tuple(errors))


@contextmanager
def network_guard():
    """Reject Python sockets while running trusted notebook code for private inputs."""
    token = _PRIVATE.set(True)
    try:
        yield
    finally:
        _PRIVATE.reset(token)


_PRIVATE = ContextVar("robotix_private_network_blocked", default=False)


def _reject_socket(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.gethostbyname"} and _PRIVATE.get():
        raise RuntimeError("network access rejected by private audit policy")


sys.addaudithook(_reject_socket)
