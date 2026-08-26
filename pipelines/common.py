from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ensure_phase1_dirs


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    description: str
    notebook_sections: Sequence[str]
    inputs: Sequence[Path]
    outputs: Sequence[Path]


def _print_paths(label: str, paths: Sequence[Path]) -> None:
    print(label)
    if not paths:
        print("  - (none)")
        return
    for path in paths:
        print(f"  - {path}")


def build_parser(spec: PipelineSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{spec.name}: {spec.description}",
    )
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Show the mapped legacy notebook sections, inputs, and outputs.",
    )
    parser.add_argument(
        "--strict-inputs",
        action="store_true",
        help="Exit with code 1 when declared inputs are missing.",
    )
    return parser


def missing_inputs(spec: PipelineSpec) -> list[Path]:
    return [path for path in spec.inputs if not path.exists()]


def ensure_output_parents(spec: PipelineSpec) -> None:
    for output in spec.outputs:
        output.parent.mkdir(parents=True, exist_ok=True)


def print_spec(spec: PipelineSpec) -> None:
    print(f"[{spec.name}] {spec.description}")
    print("Legacy notebook mapping:")
    for section in spec.notebook_sections:
        print(f"  - {section}")
    _print_paths("Declared inputs:", spec.inputs)
    _print_paths("Declared outputs:", spec.outputs)


def scaffold_main(spec: PipelineSpec, argv: Sequence[str] | None = None) -> int:
    ensure_phase1_dirs()
    ensure_output_parents(spec)
    parser = build_parser(spec)
    args = parser.parse_args(argv)

    print_spec(spec)
    missing = missing_inputs(spec)

    if args.describe:
        return 0

    if missing:
        print("Missing inputs:")
        for path in missing:
            print(f"  - {path}")
        print("This Phase 1 scaffold is ready for logic porting once the inputs exist.")
        return 1 if args.strict_inputs else 0

    print("All declared inputs exist. This scaffold can now be filled with migrated logic.")
    return 0
