"""Compare candidate selection and V3 free discovery on local authorized snapshots."""
import argparse
import os
from pathlib import Path
from time import perf_counter

from .collection import write_json_atomic
from .proposal_contract import SELECTION_CAPABILITY
from .release import runtime
from .release_session import network_guard, prepare_release


def focused_preflight(profile, manifests, *, attest=False, existing=None):
    started = perf_counter()
    with network_guard():
        options, models, report = prepare_release(profile, manifests, attest=attest, existing=existing, focal=True, protocol="rc4")
        report["generators"] = models.preflight(profile) if models else {}
        report["group_events"] = list(models.events) if models else []
    generators = report["generators"]
    eligible = {name: [SELECTION_CAPABILITY] for name, state in generators.items()
                if state.get("gpu_release_verified") and not models.blocked
                and state.get("capabilities", {}).get(SELECTION_CAPABILITY, {}).get("decision") == "eligible"}
    report.update(release=runtime(), requested_profile=profile, phase_wall_seconds=perf_counter() - started,
                  cases_executed=sum(len(state.get("results", ())) + len(state.get("baseline_free_search", ()))
                                     for state in generators.values()),
                  candidate_capabilities_after_benchmark=eligible, evaluation_mode="synthetic_gpu_experiment",
                  operational_preflight_required=True, api_cost_usd=0)
    return options.encoder, report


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
    _, report = focused_preflight(args.profile, args.manifests or args.output.parent / "model-manifests",
                                  attest=args.attest_existing_models)
    write_json_atomic(args.output, report)
    print(f"Executed {report['cases_executed']} benchmark cases. See {args.output}")


if __name__ == "__main__":
    main()
