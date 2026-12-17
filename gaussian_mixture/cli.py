"""CLI for Gaussian Mixture Clusterer."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .core import DataValidationError, cluster_report, load_values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cluster numeric observations with a Gaussian mixture model.")
    parser.add_argument("--data", required=True, help="CSV input path")
    parser.add_argument("--value-column", default="value")
    parser.add_argument("--components", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        rendered = json.dumps(cluster_report(load_values(args.data, args.value_column), args.components, args.iterations), indent=2) + "\n"
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        return 0
    except DataValidationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
