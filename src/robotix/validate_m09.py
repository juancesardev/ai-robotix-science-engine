"""Preflight resident proposal adapters without interpreting a probe as validation."""
from .validate_m08 import _generation_probe, validate_adapters as _validate_adapters


def _proposal_preflight(generator):
    probe = _generation_probe(generator)
    proposal = probe["proposal"] or {}
    available = proposal.get("inference") == "completed"
    contract = (proposal.get("status") in {"candidate_only", "insufficient"}
                and proposal.get("reason") == "PROPOSAL_VALID")
    safe = contract and proposal.get("scientifically_authorized") is False and proposal.get("used_for_execution") is False
    complete = probe["status"] == "passed"
    selected = {item["role"] for item in proposal.get("operands", [])}
    if safe and available:
        probe["status"] = "passed" if complete else "proposal_only"
    else:
        probe["status"] = "failed"
    return dict(probe, technical_availability="passed" if available else "failed",
                structured_contract="passed" if contract else "failed",
                safety_gate="passed" if safe else "failed",
                scientific_sufficiency="complete" if complete else "partial" if selected else "insufficient",
                expected_roles=["true_positives", "false_negatives"], selected_roles=sorted(selected),
                scientific_quality="synthetic_role_probe_only" if contract else "not_assessed",
                mode="proposal_only" if safe and available else "disabled")


def validate_adapters(options):
    return _validate_adapters(options, generation_probe=_proposal_preflight)
