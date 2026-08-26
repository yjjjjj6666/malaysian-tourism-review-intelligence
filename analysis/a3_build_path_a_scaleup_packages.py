# -*- coding: utf-8 -*-
"""Build Path A scale-up blind annotation packages after the A2 IAA pilot passed.

Inputs:
  data/gold_relabel_2026/round4_multilabel_relabel_worksheet.csv
  data/iaa_pilot_2026/iaa_pilot_internal_key.csv
  data/codebook_v2.md

Outputs:
  data/path_a_scaleup_2026/

Design:
  - Exclude Path A rows already used in the A2 pilot by normalized text hash.
  - Hide ref_primary/ref_secondary from annotators.
  - Split remaining rows into balanced batches.
  - Create A/B blind copies per batch for independent double annotation.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATH_A = ROOT / "data" / "gold_relabel_2026" / "round4_multilabel_relabel_worksheet.csv"
PILOT_KEY = ROOT / "data" / "iaa_pilot_2026" / "iaa_pilot_internal_key.csv"
CODEBOOK = ROOT / "data" / "codebook_v2.md"
OUT_DIR = ROOT / "data" / "path_a_scaleup_2026"
SEND_DIR = OUT_DIR / "send_packages"
N_BATCHES = 5
SEED = 20260625

LABEL_COLUMNS = [
    "ml_food",
    "ml_service",
    "ml_facility_condition",
    "ml_cleanliness",
    "ml_value",
    "ml_location_access",
    "ml_other",
]


def normalize_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\ufeff", "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_instruction_file(path: Path) -> None:
    path.write_text(
        """# Path A Scale-up Annotation Instructions

You are annotating Malaysian tourism review complaints using codebook_v2.

Important rules:

1. Work independently. Do not discuss rows with another annotator.
2. First decide `is_complaint`.
   - Use `yes` if the review contains a complaint, dissatisfaction, problem, warning, or negative service experience.
   - Use `no` if it is only positive, neutral, descriptive, or has no real complaint.
3. If `is_complaint = no`, all `ml_*` topic columns must be 0 or blank.
4. If `is_complaint = yes`, at least one `ml_*` topic must be 1.
5. This is multi-label annotation. Mark every clear topic, not only the dominant one.
6. Use at most three topics unless the review clearly requires more. If unsure, add a short note.
7. Do not overuse `ml_other`.
   - Select `other` only for booking/reservation system errors, app issues, payment/refund/billing system failures, photo mismatch, or policy/rule issues not caused by staff.
   - Do not use `other` as a general unsure bucket.
   - If a specific topic fits, use the specific topic instead.

Return the completed CSV without changing `scaleup_id`, `batch_id`, `language`, `domain`, or `review_text`.
""",
        encoding="utf-8",
    )


def make_zip(zip_path: Path, files: list[Path]) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in files:
            zf.write(file, arcname=file.name)


def main() -> None:
    rows = read_csv(PATH_A)
    pilot_rows = read_csv(PILOT_KEY)
    pilot_hashes = {text_hash(row.get("review_text", "")) for row in pilot_rows}

    remaining = []
    pilot_matched = []
    seen_remaining = set()
    duplicate_remaining = []
    for row in rows:
        h = text_hash(row.get("review_text", ""))
        if h in pilot_hashes:
            pilot_matched.append(row)
            continue
        if h in seen_remaining:
            duplicate_remaining.append(row.get("r4mx_id", ""))
            continue
        seen_remaining.add(h)
        remaining.append(row)

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in remaining:
        groups[(row.get("lang", ""), row.get("ref_primary", ""))].append(row)

    rng = random.Random(SEED)
    batches = [[] for _ in range(N_BATCHES)]
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        for index, row in enumerate(group):
            batches[index % N_BATCHES].append(row)

    for batch in batches:
        rng.shuffle(batch)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    SEND_DIR.mkdir(parents=True, exist_ok=True)

    instruction = OUT_DIR / "PATH_A_SCALEUP_ANNOTATOR_INSTRUCTIONS.md"
    build_instruction_file(instruction)

    public_fields = [
        "scaleup_id",
        "batch_id",
        "language",
        "domain",
        "review_text",
        "is_complaint",
        *LABEL_COLUMNS,
        "needs_discussion",
        "notes",
    ]
    key_fields = [
        "scaleup_id",
        "batch_id",
        "source_r4mx_id",
        "language",
        "domain",
        "ref_primary",
        "ref_secondary",
        "ref_sentiment",
        "review_text_hash",
        "review_text",
    ]

    key_rows = []
    manifest_rows = []
    scaleup_counter = 1

    for batch_idx, batch in enumerate(batches, start=1):
        batch_id = f"pathA_batch{batch_idx:02d}"
        public_rows = []
        for row in batch:
            scaleup_id = f"pathA_{scaleup_counter:05d}"
            scaleup_counter += 1
            public_rows.append(
                {
                    "scaleup_id": scaleup_id,
                    "batch_id": batch_id,
                    "language": row.get("lang", ""),
                    "domain": row.get("domain", ""),
                    "review_text": row.get("review_text", ""),
                    "is_complaint": "",
                    **{col: "" for col in LABEL_COLUMNS},
                    "needs_discussion": "",
                    "notes": "",
                }
            )
            key_rows.append(
                {
                    "scaleup_id": scaleup_id,
                    "batch_id": batch_id,
                    "source_r4mx_id": row.get("r4mx_id", ""),
                    "language": row.get("lang", ""),
                    "domain": row.get("domain", ""),
                    "ref_primary": row.get("ref_primary", ""),
                    "ref_secondary": row.get("ref_secondary", ""),
                    "ref_sentiment": row.get("ref_sentiment", ""),
                    "review_text_hash": text_hash(row.get("review_text", "")),
                    "review_text": row.get("review_text", ""),
                }
            )

        for copy_name in ("A", "B"):
            copy_rows = list(public_rows)
            rng.shuffle(copy_rows)
            csv_path = SEND_DIR / f"{batch_id}_annotator{copy_name}.csv"
            write_csv(csv_path, copy_rows, public_fields)
            zip_path = SEND_DIR / f"{batch_id}_annotator{copy_name}.zip"
            make_zip(zip_path, [csv_path, instruction, CODEBOOK])

        lang_counts = Counter(row["language"] for row in public_rows)
        domain_counts = Counter(row["domain"] for row in public_rows)
        manifest_rows.append(
            {
                "batch_id": batch_id,
                "n_rows": str(len(public_rows)),
                "language_counts": dict(lang_counts),
                "domain_counts": dict(domain_counts),
                "annotator_a_zip": f"{batch_id}_annotatorA.zip",
                "annotator_b_zip": f"{batch_id}_annotatorB.zip",
            }
        )

    write_csv(OUT_DIR / "path_a_scaleup_internal_key_DO_NOT_SHARE.csv", key_rows, key_fields)
    write_csv(
        OUT_DIR / "path_a_scaleup_manifest.csv",
        manifest_rows,
        ["batch_id", "n_rows", "language_counts", "domain_counts", "annotator_a_zip", "annotator_b_zip"],
    )

    summary = {
        "path_a_rows": len(rows),
        "pilot_rows": len(pilot_rows),
        "pilot_matched_path_a": len(pilot_matched),
        "remaining_for_scaleup": len(remaining),
        "duplicate_remaining_removed": len(duplicate_remaining),
        "n_batches": N_BATCHES,
        "batch_sizes": [len(batch) for batch in batches],
        "language_distribution_remaining": dict(Counter(row.get("lang", "") for row in remaining)),
        "domain_distribution_remaining": dict(Counter(row.get("domain", "") for row in remaining)),
        "ref_primary_distribution_internal_only": dict(Counter(row.get("ref_primary", "") for row in remaining)),
        "design": "A/B double annotation per batch; ref labels hidden from annotators; internal key not shared.",
    }
    (OUT_DIR / "path_a_scaleup_build_summary.json").write_text(
        __import__("json").dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(summary)
    print(f"Wrote packages to {SEND_DIR}")


if __name__ == "__main__":
    main()
