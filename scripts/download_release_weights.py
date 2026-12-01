#!/usr/bin/env python3
"""Download and SHA-256 verify large pretrained weight bundles from GitHub Release."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import pathlib
import shutil
import sys
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_REPO = "liyituo/groupsplicenet"
DEFAULT_TAG = "v1.0.0"

ASSETS = [
    {
        "asset_name": "baselines_seed42_freeze_bundle.pt",
        "target_rel": "weights/baselines/seed_42/freeze_bundle.pt",
        "asset_sha256": "5c3bb3ae871e414d5ed08ee278db7bff98decd2a3ec868979b741e4a965a9ec6",
        "compressed": False,
        "uncompressed_sha256": "5c3bb3ae871e414d5ed08ee278db7bff98decd2a3ec868979b741e4a965a9ec6",
    },
    {
        "asset_name": "efc_seed42_frozen_freeze_bundle.pkl.gz",
        "target_rel": "weights/sota/efc_seed42_frozen/freeze_bundle.pkl",
        "asset_sha256": "2a370f7539c445a692d64503857f655806005574d37a33713f3d335f3b38bb24",
        "compressed": True,
        "uncompressed_sha256": "20a0ff64297c807294cf4f730bff809b6b218decaf2a02c71a70233523928046",
    },
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {url} -> {dst} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "groupsplicenet-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    tmp.replace(dst)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download large pretrained weights from GitHub Release.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo")
    parser.add_argument("--release-tag", default=DEFAULT_TAG, help="GitHub Release tag")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files")
    parser.add_argument("--keep-gz", action="store_true", help="Keep downloaded .gz archive after decompression")
    args = parser.parse_args()

    for item in ASSETS:
        target = REPO_ROOT / item["target_rel"]
        expected_final = item["uncompressed_sha256"]

        if target.exists():
            got = sha256_file(target)
            if got == expected_final:
                print(f"[OK] Already verified: {item['target_rel']} ({target.stat().st_size:,} B)")
                continue
            if args.verify_only:
                print(f"[FAIL] Checksum mismatch for {item['target_rel']}: got {got}, expected {expected_final}")
                return 1
            print(f"[WARN] Existing file checksum mismatch, re-downloading: {item['target_rel']}")
        elif args.verify_only:
            print(f"[MISSING] {item['target_rel']}")
            return 1

        url = f"https://github.com/{args.repo}/releases/download/{args.release_tag}/{item['asset_name']}"
        if item["compressed"]:
            gz_path = target.with_suffix(target.suffix + ".gz")
            download_file(url, gz_path)
            got_gz = sha256_file(gz_path)
            if got_gz != item["asset_sha256"]:
                print(f"[FAIL] Compressed asset SHA-256 mismatch: got {got_gz}, expected {item['asset_sha256']}")
                return 1
            print(f"Decompressing {gz_path.name} -> {target.name} ...")
            with gzip.open(gz_path, "rb") as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
            if not args.keep_gz:
                gz_path.unlink(missing_ok=True)
        else:
            download_file(url, target)

        got_final = sha256_file(target)
        if got_final != expected_final:
            print(f"[FAIL] Final file SHA-256 mismatch: got {got_final}, expected {expected_final}")
            return 1
        print(f"[OK] Verified {item['target_rel']} ({target.stat().st_size:,} B, sha256={got_final[:16]}...)")

    print("All large Release weight bundles are present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
