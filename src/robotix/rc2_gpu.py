"""Run the RC2 model-contract benchmark on locally mounted snapshots and synthetic inputs."""
import argparse
import os
from pathlib import Path
from time import perf_counter

from .collection import write_json_atomic
from .release import runtime
from .release_session import network_guard, prepare_release


def focused_preflight(profile, manifests, *, attest=False, existing=None, embedding_model=None):
    started = perf_counter()
    with network_guard():
        options, models, report = prepare_release(profile, manifests, attest=attest, existing=existing,
                                                  embedding_model=embedding_model, focal=True, protocol="rc2")
        report["generators"] = models.preflight(profile) if models else {}
        report["group_events"] = list(models.events) if models else []
    measured = [row for state in report["generators"].values() for row in state.get("results", ())]
    useful = [name for name, state in report["generators"].items() if state["status"] == "proposal_only" and
              any(row["presentation"] == "production" and row["scientific_quality"] == "actionable_lookup"
                  for row in state.get("results", ()))]
    report.update(release=runtime(), requested_profile=profile, phase_wall_seconds=perf_counter() - started,
                  cases_executed=len(measured), generator_with_useful_production_lookup=useful,
                  scope="synthetic_prompts_on_operator_mounted_local_models",
                  cpu_synthetic_regression_scope="separate", api_cost_usd=0)
    return options, models, report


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
    _, _, report = focused_preflight(args.profile, args.manifests or args.output.parent / "model-manifests",
                                     attest=args.attest_existing_models)
    write_json_atomic(args.output, report)
    print(f"Executed {report['cases_executed']} benchmark cases. See {args.output}")


if __name__ == "__main__":
    main()
