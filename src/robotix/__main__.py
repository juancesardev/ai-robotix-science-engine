"""Command-line entry point for local M0 audits."""
import argparse
import json
from pathlib import Path

from .audit import run_audit
from .collection import run_collection, run_discovered_collection, write_json_atomic, write_text_atomic
from .dossier import markdown
from .release import DISTRIBUTION_VERSION, MILESTONE


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a local article folder in offline M0.")
    parser.add_argument("--version", action="version", version=f"AI ROBOTIX {MILESTONE} ({DISTRIBUTION_VERSION})")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("article", type=Path, nargs="?")
    source.add_argument("--manifest", type=Path, help="Audit article folders listed in a JSON manifest.")
    source.add_argument("--collection", type=Path, help="Discover article folders recursively.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Reuse trusted local article checkpoints for --collection.")
    parser.add_argument("--language", choices=["en", "es"], default="es", help="Dossier language.")
    parser.add_argument("--dossier-only", action="store_true", help="Emit only the validated single-article dossier.")
    parser.add_argument("--markdown", type=Path, help="Also write a single-article dossier as Markdown.")
    parser.add_argument("--output", type=Path, help="Write the JSON report atomically.")
    parser.add_argument(
        "--independent-csv", action="append", default=[], metavar="FILENAME",
        help="Attest that this CSV contains independent, exact aggregates.",
    )
    parser.add_argument(
        "--independent-xlsx", action="append", default=[], metavar="FILENAME",
        help="Attest that this XLSX contains independent, exact aggregates.",
    )
    args = parser.parse_args()
    if (args.manifest or args.collection) and (args.independent_csv or args.independent_xlsx):
        parser.error("explicit source flags require a single article")
    if args.checkpoint_dir and not args.collection:
        parser.error("--checkpoint-dir requires --collection")
    if (args.dossier_only or args.markdown) and args.article is None:
        parser.error("dossier output requires a single article")
    if args.markdown and args.output and args.markdown.resolve() == args.output.resolve():
        parser.error("JSON and Markdown outputs require different paths")
    try:
        if args.manifest:
            result = run_collection(args.manifest, language=args.language)
        elif args.collection:
            result = run_discovered_collection(args.collection, args.checkpoint_dir, language=args.language)
        else:
            result = run_audit(
                args.article, tuple(args.independent_csv), independent_xlsx=tuple(args.independent_xlsx), language=args.language
            )
            if args.markdown:
                write_text_atomic(args.markdown, markdown(result["dossier"], args.language))
            if args.dossier_only:
                result = result["dossier"]
        if args.output:
            write_json_atomic(args.output, result)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Audit could not start: {error}\n")


if __name__ == "__main__":
    main()
