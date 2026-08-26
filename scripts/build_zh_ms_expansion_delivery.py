#!/usr/bin/env python3
"""Package the audited Chinese/Malay expansion materials for handoff."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/language_expansion_20260806"
PACKAGE = OUT_DIR / "P2_ZH_MS_LANGUAGE_EXPANSION_PACKAGE.zip"
MANIFEST = OUT_DIR / "P2_ZH_MS_LANGUAGE_EXPANSION_PACKAGE_manifest.json"

FILES = {
    "README_FIRST.md": OUT_DIR / "README_FIRST.md",
    "analysis/P2_ZH_MS_DATA_SUPPORT_AUDIT_2026-08-06.md": ROOT / "analysis/P2_ZH_MS_DATA_SUPPORT_AUDIT_2026-08-06.md",
    "analysis/P2_ZH_MS_DATA_SUPPORT_AUDIT_2026-08-06.json": ROOT / "analysis/P2_ZH_MS_DATA_SUPPORT_AUDIT_2026-08-06.json",
    "annotation/MALAY_EXPANSION_MANUAL_WORKBOOK.xlsx": ROOT / "outputs/malay_expansion_20260806/MALAY_EXPANSION_MANUAL_WORKBOOK.xlsx",
    "annotation/MALAY_EXPANSION_PROTOCOL.md": ROOT / "data/malay_expansion_2026/MALAY_EXPANSION_PROTOCOL.md",
    "annotation/codebook_v2.md": ROOT / "data/codebook_v2.md",
    "annotation/ms_related_language_qa_179.csv": ROOT / "data/malay_expansion_2026/ms_related_language_qa_179.csv",
    "annotation/local_malay_related_training_candidates.csv": ROOT / "data/malay_expansion_2026/local_malay_related_training_candidates.csv",
    "annotation/native_malay_collection_template_500.csv": ROOT / "data/malay_expansion_2026/native_malay_collection_template_500.csv",
    "annotation/malay_translation_source_420.csv": ROOT / "data/malay_expansion_2026/malay_translation_source_420.csv",
    "colab/malay_translation_nllb_v1_colab.ipynb": ROOT / "colab_bundles/malay_translation_nllb_v1_colab.ipynb",
    "colab/malay_translation_nllb_v1_colab_bundle.zip": ROOT / "colab_bundles/malay_translation_nllb_v1_colab_bundle.zip",
    "public_asap/README.md": ROOT / "data/chinese_public_asap_20260806/README.md",
    "public_asap/asap_public_pack_manifest.json": ROOT / "data/chinese_public_asap_20260806/asap_public_pack_manifest.json",
    "public_asap/asap_to_seven_topic_mapping_v1.csv": ROOT / "data/chinese_public_asap_20260806/asap_to_seven_topic_mapping_v1.csv",
    "public_asap/asap_train_complaint_only_mapped.csv": ROOT / "data/chinese_public_asap_20260806/asap_train_complaint_only_mapped.csv",
    "public_asap/asap_validation_complaint_only_mapped.csv": ROOT / "data/chinese_public_asap_20260806/asap_validation_complaint_only_mapped.csv",
    "public_asap/asap_test_complaint_only_mapped.csv": ROOT / "data/chinese_public_asap_20260806/asap_test_complaint_only_mapped.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    missing = [str(path) for path in FILES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing delivery inputs:\n" + "\n".join(missing))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if PACKAGE.exists():
        PACKAGE.unlink()
    records = []
    with zipfile.ZipFile(PACKAGE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for archive_name, path in FILES.items():
            archive.write(path, archive_name)
            records.append(
                {
                    "archive_name": archive_name,
                    "source_path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    with zipfile.ZipFile(PACKAGE) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Corrupt package member: {bad_member}")

    payload = {
        "package": str(PACKAGE),
        "package_bytes": PACKAGE.stat().st_size,
        "package_sha256": sha256(PACKAGE),
        "members": records,
    }
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
