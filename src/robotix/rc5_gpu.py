"""Evaluate and review local RC5 capability controls before processing a corpus."""
import argparse
from pathlib import Path
from time import perf_counter

from .adaptive import capability_enabled
from .aifirst_contract import CAPABILITIES
from .collection import write_json_atomic
from .rc3_gpu import reviewed_report
from .release import DISTRIBUTION_VERSION, runtime
from .release_session import network_guard, prepare_release


def focused_preflight(profile, manifests, *, attest=False, existing=None, embedding_model=None):
    started = perf_counter()
    with network_guard():
        options, models, report = prepare_release(profile, manifests, attest=attest, existing=existing,
                                                  embedding_model=embedding_model, focal=True, protocol="rc5")
        generators = models.preflight(profile) if models else {}
    eligible = {name: [capability for capability in CAPABILITIES
                       if state.get("capabilities", {}).get(capability, {}).get("decision") == "eligible"]
                for name, state in generators.items() if state.get("gpu_release_verified") and not models.blocked}
    report.update(release=runtime(), requested_profile=profile, phase_wall_seconds=perf_counter() - started,
                  generators=generators, group_events=list(models.events) if models else [],
                  cases_executed=sum(len(state.get("results", ())) for state in generators.values()),
                  candidate_capabilities_after_benchmark={name: values for name, values in eligible.items() if values},
                  protocol="rc5", evaluation_mode="synthetic_gpu_experiment", operational_preflight_required=True,
                  api_cost_usd=0)
    return options.encoder, report


def apply_reviewed_capabilities(models, profile, path, digest, commit):
    reviewed = reviewed_report(path, digest, commit)
    if reviewed.get("protocol") != "rc5" or reviewed["release"]["version"] != DISTRIBUTION_VERSION:
        raise PermissionError("Review the RC5 focal results before opening the corpus.")
    candidates = reviewed["candidate_capabilities_after_benchmark"]
    models.loaders = {name: loader for name, loader in models.loaders.items() if candidates.get(name)}
    readiness = models.preflight(profile)
    for name, state in readiness.items():
        for capability, gate in state.get("capabilities", {}).items():
            if capability not in candidates.get(name, ()) and capability_enabled(state, capability):
                gate["decision"] = "disabled"
                gate["reasons"].append("NOT_ELIGIBLE_IN_REVIEWED_FOCAL_REPORT")
        if not any(capability_enabled(state, capability) for capability in CAPABILITIES) and state.get("status") == "proposal_only":
            state.update(status="failed", reason="NO_REVIEWED_OPERATIONAL_CAPABILITY", mode="disabled")
            state["operational_gate"]["decision"] = "disabled"
            state["operational_gate"]["reasons"].append("NO_REVIEWED_OPERATIONAL_CAPABILITY")
    return readiness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("M2", "M3", "M4"), default="M4")
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--attest-existing-models", action="store_true")
    parser.add_argument("--offline-confirmed", action="store_true", required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _, report = focused_preflight(args.profile, args.manifests or args.output.parent / "model-manifests",
                                  attest=args.attest_existing_models)
    write_json_atomic(args.output, report)
    print(f"Executed {report['cases_executed']} local generator controls. See {args.output}")


if __name__ == "__main__":
    main()
