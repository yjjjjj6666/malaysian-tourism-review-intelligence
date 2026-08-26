from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "MODEL_MANIFEST.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def infer_repository() -> str | None:
    env_repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if env_repo:
        return env_repo
    try:
        remote = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"github\.com[/:]([^/]+)/([^/]+?)(?:\.git)?$", remote)
    return f"{match.group(1)}/{match.group(2)}" if match else None


def request_json(url: str, token: str | None) -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "my-tourxlm-r-model-installer",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response:
        return json.load(response)


def download_asset(asset: dict, destination: Path, token: str | None) -> None:
    url = asset["url"] if token else asset["browser_download_url"]
    headers = {
        "Accept": "application/octet-stream",
        "User-Agent": "my-tourxlm-r-model-installer",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        copied = 0
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            copied += len(chunk)
            if total:
                print(f"  {copied / total:6.1%}", end="\r", flush=True)
    print(f"  downloaded {destination.name} ({destination.stat().st_size / 1024**2:.1f} MiB)")


def safe_extract(archive: Path, root: Path) -> None:
    root_resolved = root.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (root / member.filename).resolve()
            if root_resolved not in target.parents and target != root_resolved:
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
        handle.extractall(root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify final v2 model assets.")
    parser.add_argument("--repo", help="GitHub repository in OWNER/REPOSITORY form.")
    parser.add_argument("--tag", help="Release tag. Defaults to MODEL_MANIFEST.json.")
    parser.add_argument("--force", action="store_true", help="Redownload existing weights.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    repository = args.repo or infer_repository()
    if not repository:
        raise SystemExit("Cannot infer GitHub repository. Supply --repo OWNER/REPOSITORY.")
    tag = args.tag or manifest["release_tag"]
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")

    api = f"https://api.github.com/repos/{repository}/releases/tags/{tag}"
    try:
        release = request_json(api, token)
    except urllib.error.HTTPError as exc:
        hint = " Set GH_TOKEN for a private repository." if exc.code in {401, 403, 404} else ""
        raise SystemExit(f"GitHub release request failed with HTTP {exc.code}.{hint}") from exc

    assets = {asset["name"]: asset for asset in release.get("assets", [])}
    with tempfile.TemporaryDirectory(prefix="my_tourxlmr_models_") as temp_dir:
        temp = Path(temp_dir)
        for model in manifest["models"]:
            weight = ROOT / model["weight_path"]
            if weight.exists() and not args.force:
                actual = sha256(weight)
                if actual == model["weight_sha256"]:
                    print(f"PASS existing: {model['name']}")
                    continue
                raise SystemExit(f"Existing weight hash mismatch: {weight}")

            asset_name = model["release_asset"]
            if asset_name not in assets:
                raise SystemExit(f"Release asset is missing: {asset_name}")
            archive = temp / asset_name
            print(f"Downloading {model['name']}...")
            download_asset(assets[asset_name], archive, token)
            expected_archive = model.get("archive_sha256")
            if expected_archive and sha256(archive) != expected_archive:
                raise SystemExit(f"Archive hash mismatch: {asset_name}")
            safe_extract(archive, ROOT)
            if not weight.exists():
                raise SystemExit(f"Archive did not create expected weight: {weight}")
            if sha256(weight) != model["weight_sha256"]:
                raise SystemExit(f"Weight hash mismatch after extraction: {weight}")
            print(f"PASS extracted: {model['name']}")

    print("All model assets are present and hash-verified.")


if __name__ == "__main__":
    main()
