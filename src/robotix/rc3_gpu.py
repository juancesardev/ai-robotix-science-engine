"""Evaluate RC3 prompts on authorized local snapshots without opening a corpus."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from .collection import write_json_atomic
from .release import runtime
from .release_session import network_guard, prepare_release


def reviewed_report(path, digest, commit):
    raw = path.read_bytes()
    if not digest or sha256(raw).hexdigest() != digest:
        raise PermissionError("Review the current synthetic benchmark before opening the authorized collection.")
    report = json.loads(raw)
    if (report["release"]["source_commit"] != commit or report["evaluation_mode"] != "synthetic_gpu_experiment"):
        raise ValueError("The reviewed synthetic report belongs to another release or evaluation.")
    return report


def focused_preflight(profile, manifests, *, attest=False, existing=None, embedding_model=None):
    started = perf_counter()
    with network_guard():
        _, models, report = prepare_release(profile, manifests, attest=attest, existing=existing,
                                            embedding_model=embedding_model, focal=True, protocol="rc3")
        report["generators"] = models.preflight(profile) if models else {}
        report["group_events"] = list(models.events) if models else []
    generators = report["generators"]
    candidates = [name for name, state in generators.items()
                  if state.get("operational_gate", {}).get("decision") == "eligible"]
    report.update(release=runtime(), requested_profile=profile, phase_wall_seconds=perf_counter() - started,
                  cases_executed=sum(len(state.get("results", ())) for state in generators.values()),
                  candidate_generators_after_benchmark=candidates, evaluation_mode="synthetic_gpu_experiment",
                  operational_preflight_required=True, api_cost_usd=0)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("M2", "M3", "M4"), default="M4")
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--attest-existing-models", action="store_true")
    parser.add_argument("--offline-confirmed", action="store_true", help="confirm Internet Off on the execution host")
    args = parser.parse_args()
    if not args.offline_confirmed and os.getenv("ROBOTIX_PRIVATE_OFFLINE_CONFIRMED") != "1":
        parser.error("Confirm Internet Off with --offline-confirmed before probing mounted models.")
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = focused_preflight(args.profile, args.manifests or args.output.parent / "model-manifests",
                               attest=args.attest_existing_models)
    write_json_atomic(args.output, report)
    print(f"Executed {report['cases_executed']} benchmark cases. See {args.output}")


if __name__ == "__main__":
    main()
