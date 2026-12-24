"""One DICOM study -> result.json."""

from __future__ import annotations

import argparse
from pathlib import Path

from lumbarlens import LumbarLens
from lumbarlens.utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="folder {study}/{series}/*.dcm")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, default=Path("result.json"))
    parser.add_argument("--series-roles", type=Path, help='JSON {"<series id>": "sag_t1 | sag_t2 | ax_t2"}')
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    args = parser.parse_args()
    series_roles = load_json(args.series_roles) if args.series_roles else None
    result = LumbarLens(args.weights, args.device).predict(args.study, series_roles)
    save_json(result, args.out)
    print(f"abstain: {result['abstain']['value']}, seconds: {result['timing_s']} -> {args.out}")


if __name__ == "__main__":
    main()
