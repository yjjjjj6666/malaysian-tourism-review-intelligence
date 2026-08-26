from __future__ import annotations

import argparse
import os
from pathlib import Path


REQUIRED_MARKERS = (
    "README_upgrade_plan.md",
    "config.py",
    "pipelines/05_finetune_transformers.py",
    "pipelines/06_theme_mining.py",
)


def _is_repo_root(path: Path) -> bool:
    return all((path / marker).exists() for marker in REQUIRED_MARKERS)


def find_repo_root(search_root: Path, max_depth: int = 5) -> Path | None:
    search_root = search_root.resolve()
    if _is_repo_root(search_root):
        return search_root

    root_depth = len(search_root.parts)
    for current_root, dirnames, _filenames in os.walk(search_root):
        current_path = Path(current_root)
        if len(current_path.parts) - root_depth > max_depth:
            dirnames[:] = []
            continue
        if _is_repo_root(current_path):
            return current_path
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Locate the thesis repo root in Colab and print the exact commands to run.")
    parser.add_argument(
        "--search-root",
        default="/content/drive/MyDrive",
        help="Base path to search inside Google Drive.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Maximum folder depth to search.",
    )
    args = parser.parse_args()

    search_root = Path(args.search_root)
    if not search_root.exists():
        print(f"Search root does not exist: {search_root}")
        return 1

    repo_root = find_repo_root(search_root, max_depth=args.max_depth)
    if repo_root is None:
        print("Could not find the project root automatically.")
        print("Make sure your whole malaysia_tourism_demo folder is uploaded into Google Drive.")
        print(f"Searched under: {search_root}")
        return 1

    print(f"Detected repo root: {repo_root}")
    print("")
    print("Run these commands next in Colab:")
    print(f"%cd {repo_root}")
    print("!python pipelines/15_build_language_balanced_train.py")
    print("!python pipelines/05_finetune_transformers.py --use-language-balanced-train --train-xlmr --train-mbert --predict-dashboard")
    print("!python pipelines/06_theme_mining.py --use-bertopic")
    print("!python pipelines/07_complaint_state.py")
    print("!python pipelines/08_time_intelligence.py")
    print("!python pipelines/09_export_app_assets.py")
    print("")
    print("If you only want XLM-R first, run:")
    print("!python pipelines/15_build_language_balanced_train.py")
    print("!python pipelines/05_finetune_transformers.py --use-language-balanced-train --train-xlmr --predict-dashboard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
