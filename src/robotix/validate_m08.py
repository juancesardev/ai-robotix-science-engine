"""Short local adapter probes, run before any private corpus audit."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .contracts import Evidence
from .hybrid import StudyRetrieval, fragment
from .prose import extract, sentences
from .release import runtime


def validate_adapters(options, *, generation_probe=None):
    result = {"release": runtime(), "profile_requested": options.requested, "startup_errors": list(options.startup_errors)}
    bge, med = options.encoder, options.generator
    if bge is not None:
        try:
            result["BGE"] = _embedding_probe(bge)
        except (AttributeError, ValueError, RuntimeError, OSError, TypeError) as error:
            result["BGE"] = {"status": "failed", "reason": getattr(error, "code", type(error).__name__)}
    else:
        result["BGE"] = {"status": "unavailable" if options.requested != "M0" else "not_requested"}
    if med is not None:
        try:
            result["MedGemma"] = (generation_probe or _generation_probe)(med)
        except (AttributeError, ValueError, RuntimeError, OSError, TypeError) as error:
            result["MedGemma"] = {"status": "failed", "reason": getattr(error, "code", type(error).__name__)}
    else:
        result["MedGemma"] = {"status": "unavailable" if options.requested == "M2" else "not_requested"}
    errors = list(options.startup_errors)
    if result["BGE"]["status"] != "passed":
        bge = None
        if options.requested != "M0":
            errors.append("BGE_PREFLIGHT_UNAVAILABLE_OR_FAILED")
    if result["MedGemma"]["status"] not in {"passed", "proposal_only"}:
        med = None
        if options.requested == "M2":
            errors.append("MEDGEMMA_PREFLIGHT_UNAVAILABLE_OR_FAILED")
    result["components_available_after_probe"] = [name for name, obj in (("BGE", bge), ("MedGemma", med)) if obj]
    return replace(options, encoder=bge, generator=med, startup_errors=tuple(errors)), result


def _embedding_probe(encoder):
    import numpy as np

    start = perf_counter()
    short = ["Root mass after irrigation", "A sample of 42 regions", "Temperatura del suelo µ"]
    direct = encoder.model.encode(short, normalize_embeddings=True, batch_size=16,
                                  show_progress_bar=False, convert_to_numpy=True)
    study = StudyRetrieval(encoder=encoder)
    vectors = study._embeddings(short)
    partial = study._embeddings([short[2], short[0], "A new observation", short[2]])
    if not np.allclose(vectors, direct, atol=2e-5, rtol=1e-4) or partial[0] != vectors[2] or partial[-1] != partial[0]:
        raise ValueError("embedding cache differs from direct inference")
    long = "leaf " * 750
    inputs = ["short", "x"*512, "x"*513, "x"*976, long, *(f"sample {i}" for i in range(195))]
    output = np.asarray(encoder.embed(inputs))
    spans = encoder.last_segments[sha256(long.encode()).hexdigest()]
    if (output.shape != (len(inputs), 384) or not np.isfinite(output).all() or
        not np.allclose(np.linalg.norm(output, axis=1), 1, atol=1e-5) or
        len(spans) < 2 or spans[0][0] != 0 or spans[-1][1] != len(long) or
        any(left[1] != right[0] for left, right in zip(spans, spans[1:]))):
        raise ValueError("embedding finite, shape or coverage contract failed")
    try:
        encoder.embed([b"bytes are not scientific text"])
    except ValueError:
        pass
    else:
        raise ValueError("embedding accepted bytes")
    return {"status": "passed", "seconds": perf_counter()-start, "dimension": 384,
            "mixed_batch_size": len(inputs), "long_input_segments": len(spans),
            "cache": study.cache_counts, "revision": encoder.metadata["revision"]}


def _generation_probe(generator):
    study = StudyRetrieval(generator=generator)
    claim, = extract(sentences("synthetic.pdf", ["The published sensitivity for inspection in reference positive samples was 0.75."], "0" * 64))
    candidates = [
        fragment(Evidence("synthetic.csv", "row 2, true positives", "1"*64), "dictionary", "nine true positives",
                 role="true_positives", population=claim.group, unit="count"),
        fragment(Evidence("synthetic.csv", "row 3, false negatives", "1"*64), "dictionary", "three false negatives",
                 role="false_negatives", population=claim.group, unit="count"),
    ]
    before = dict(generator.metrics)
    result = study.propose(claim, candidates, trigger="synthetic_adapter_probe", retry_missing=False)
    accepted = result and result["status"] == "candidate_only" and result["method_id"] == claim.operation and (
        {item["role"] for item in result["operands"]} == {"true_positives", "false_negatives"}
    )
    return {"status": "passed" if accepted else "failed", "proposal": result,
            "runtime": {name: value - before.get(name, 0) if isinstance(value, (int, float)) else value
                        for name, value in generator.metrics.items()},
            "last_generation": generator.last_generation, "revision": generator.metadata["revision"]}


def directed_demonstration(root: Path):
    """Return one fully traceable calculation from a bundled synthetic study."""
    from .audit import run_audit

    report = run_audit(root, language="en", telemetry=True)
    entries = report["descriptive_opportunities"]
    calculations = [result for entry in entries for result in entry["results"]]
    if not calculations or calculations[0]["exact_fraction"] != "1/4" or report["stages"]["operations_executed"] != 0:
        raise ValueError("independent synthetic arithmetic control failed")
    return report
