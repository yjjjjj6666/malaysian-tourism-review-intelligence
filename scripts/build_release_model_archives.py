from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MODEL_MANIFEST.json"
GITHUB_RELEASE_LIMIT = 2 * 1024 * 1024 * 1024

ASSET_FILES = {
    "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42.zip": [
        "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42/model_state.pt",
        "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42/metrics.json",
        "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42/native_malay_heldout_metrics.json",
        "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42/tokenizer/tokenizer.json",
        "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42/tokenizer/tokenizer_config.json",
    ],
    "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42.zip": [
        "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42/model_state.pt",
        "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42/metrics.json",
        "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42/native_malay_heldout_metrics.json",
        "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42/tokenizer/tokenizer.json",
        "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42/tokenizer/tokenizer_config.json",
    ],
    "xlmr_sentiment_grouped_v1_seed42.zip": [
        "models/xlmr_sentiment_grouped_v1_seed42/model.safetensors",
        "models/xlmr_sentiment_grouped_v1_seed42/config.json",
        "models/xlmr_sentiment_grouped_v1_seed42/metrics.json",
        "models/xlmr_sentiment_grouped_v1_seed42/tokenizer.json",
        "models/xlmr_sentiment_grouped_v1_seed42/tokenizer_config.json",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_archive(asset_name: str, files: list[str], output_dir: Path) -> Path:
    missing = [relative for relative in files if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing release files for {asset_name}: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / asset_name
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in files:
            archive.write(ROOT / relative, arcname=relative)

    if temporary.stat().st_size >= GITHUB_RELEASE_LIMIT:
        temporary.unlink()
        raise ValueError(f"{asset_name} exceeds GitHub's 2 GiB release-asset limit")
    os.replace(temporary, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build privacy-safe GitHub Release model archives.")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "github_release_assets")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_asset = {record["release_asset"]: record for record in manifest["models"]}
    for asset_name, files in ASSET_FILES.items():
        output = build_archive(asset_name, files, args.output_dir.resolve())
        archive_hash = sha256(output)
        record = by_asset[asset_name]
        weight = ROOT / record["weight_path"]
        actual_weight_hash = sha256(weight)
        if actual_weight_hash != record["weight_sha256"]:
            raise ValueError(f"Weight hash mismatch for {record['name']}: {actual_weight_hash}")
        record["archive_sha256"] = archive_hash
        record["archive_bytes"] = output.stat().st_size
        record["included_files"] = files
        print(f"{asset_name}: {output.stat().st_size} bytes, SHA-256 {archive_hash}")

    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
