"""Catalog already-indexed scientific metadata, without authorizing joins."""
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations

from .profiles import header_parts
from .scientific_shape import header_evidence


def _relationships(regions, limit=32):
    keys = defaultdict(list)
    pairs = []
    for region in regions:
        for column in region["columns"]:
            profile = column["profile"]
            if profile["detected_type"] == "identifier" and profile["sampled_rows"] > profile["missing"]:
                keys[column["normalized_header"]].append(column)
    for heading, columns in keys.items():
        for left, right in combinations(columns, 2):
            if left["region_id"] == right["region_id"]:
                continue
            if len(pairs) >= limit:
                return pairs, True
            def cardinality(column):
                if column["profile"]["missing"]:
                    return "incomplete"
                return "repeated" if column["sampled_duplicates"] else "unique"

            pairs.append({"key_label": heading, "left": left["citation"], "right": right["citation"],
                          "key_cardinality": f"{cardinality(left)}_to_{cardinality(right)}",
                          "cardinality_basis": "profiled_rows", "authorized": False,
                          "pending": ["documented key equivalence", "full cardinality and missingness",
                                      "population and observation-unit alignment", "record multiplication review"]})
    return pairs, False


def semantic_catalog(tables, profiles, links, shapes):
    preview = {(item["path"], item["sheet"]): item["columns"] for item in profiles}
    definitions = {(link.path, link.region, link.column): link.definition for link in links}
    regions = []
    for table in tables[:64]:
        identity = (table.path, table.sheet)
        shape = shapes.get(identity)
        shape_profile = shape.profile if shape else {}
        columns = []
        for i, profile in enumerate(preview.get(identity, ())):
            raw = table.headers[i]
            label, unit = header_parts(raw)
            definition = definitions.get((*identity, i + 1))
            roles = [role for role in shape_profile.get("roles", ())
                     if role["column"] == i + 1 or role["column"] == raw]
            columns.append({"region_id": list(identity), "header": raw, "normalized_header": label,
                            "header_levels": list(table.header_levels[i]) if table.header_levels else [],
                            "column": i + 1, "citation": asdict(header_evidence(table, i)),
                            "profile": profile, "header_unit": unit,
                            "sampled_duplicates": profile["sampled_rows"] - profile["missing"] - profile["distinct"],
                            "definition": asdict(definition) if definition else None,
                            "candidate_roles": roles})
        regions.append({"path": table.path, "region": table.sheet, "format": table.format, "sha256": table.sha256,
                        "complete": table.complete, "diagnostic": table.diagnostic, "columns": columns,
                        "material": shape_profile.get("material", []), "provenance": shape_profile.get("provenance"),
                        "source_declarations": shape_profile.get("integrity", []),
                        "grouping": shape_profile.get("groups", []), "populations": shape_profile.get("populations", []),
                        "metrics": shape_profile.get("metrics", []), "observation_granularity": shape_profile.get("granularity")})
    pairs, truncated = _relationships(regions)
    return {"regions": regions, "regions_omitted": max(0, len(tables) - len(regions)),
            "relationship_candidates": pairs, "relationship_candidates_truncated": truncated,
            "scientific_join_authorizations": 0}
