"""Phase 6C: Package heavy raw TNG data into ZIP archives and update ../データ保管/台帳/ per 研究データ保管ルール."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import zipfile

from common import RAW_DIR, WORK_ROOT


ARCHIVE_TMP_DIR = Path("/tmp/sqs_archives")
LEDGER_DIR = WORK_ROOT / "データ保管" / "台帳"


def build_zip(source_dir: Path, archive_name: str) -> dict:
    ARCHIVE_TMP_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = ARCHIVE_TMP_DIR / archive_name
    files = sorted(p for p in source_dir.rglob("*.hdf5") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .hdf5 files found under {source_dir}")

    members = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            rel = str(f.relative_to(WORK_ROOT))
            st = f.stat()
            zf.write(f, arcname=rel)
            members.append([rel, int(st.st_size), int(st.st_mtime_ns), True])

    # Integrity check
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt member in {archive_name}: {bad}")

    with zip_path.open("rb") as fh:
        sha256 = file_digest(fh, "sha256").hexdigest()

    meta = {
        "archive": archive_name,
        "zip_path": str(zip_path),
        "bytes": int(zip_path.stat().st_size),
        "sha256": sha256,
        "n_members": len(members),
        "members": members,
    }
    meta_path = ARCHIVE_TMP_DIR / f"{archive_name}.meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Built {archive_name}: {len(members)} files, {meta['bytes']/1e6:.2f} MB, sha256={sha256[:16]}...", flush=True)
    return meta


def write_ledger(archive_name: str, drive_id: str) -> None:
    meta_path = ARCHIVE_TMP_DIR / f"{archive_name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ledger_entry = {
        "archive": meta["archive"],
        "drive_id": drive_id,
        "sha256": meta["sha256"],
        "bytes": meta["bytes"],
        "members": meta["members"],
    }
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    out = LEDGER_DIR / f"{Path(archive_name).stem}.json"
    out.write_text(json.dumps(ledger_entry, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote ledger entry: {out} (drive_id={drive_id})", flush=True)


def build_zip_multi(source_dirs: list[Path], archive_name: str) -> dict:
    ARCHIVE_TMP_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = ARCHIVE_TMP_DIR / archive_name
    files = sorted(p for d in source_dirs if d.exists() for p in d.rglob("*.hdf5") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .hdf5 files found under {source_dirs}")

    members = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            rel = str(f.relative_to(WORK_ROOT))
            st = f.stat()
            zf.write(f, arcname=rel)
            members.append([rel, int(st.st_size), int(st.st_mtime_ns), True])

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt member in {archive_name}: {bad}")

    with zip_path.open("rb") as fh:
        sha256 = file_digest(fh, "sha256").hexdigest()

    meta = {
        "archive": archive_name,
        "zip_path": str(zip_path),
        "bytes": int(zip_path.stat().st_size),
        "sha256": sha256,
        "n_members": len(members),
        "members": members,
    }
    meta_path = ARCHIVE_TMP_DIR / f"{archive_name}.meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Built {archive_name}: {len(members)} files, {meta['bytes']/1e6:.2f} MB, sha256={sha256[:16]}...", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build verified ZIP archives in /tmp/sqs_archives")
    parser.add_argument("--build-ext", action="store_true", help="Build verified ZIP archives for TNG300 & Snap67 extensions")
    parser.add_argument("--record-ledger", nargs=2, metavar=("ARCHIVE_NAME", "DRIVE_ID"), help="Write ledger JSON after Drive upload")
    args = parser.parse_args()

    if args.build:
        build_zip(RAW_DIR / "snap99", "SatelliteQuenchingSurvival--snap99--0001.zip")
        build_zip(RAW_DIR / "mpb", "SatelliteQuenchingSurvival--mpb--0001.zip")
    if args.build_ext:
        build_zip_multi([RAW_DIR / "tng300_snap99", RAW_DIR / "tng300_mpb"], "SatelliteQuenchingSurvival--tng300--0001.zip")
        build_zip_multi([RAW_DIR / "snap67", RAW_DIR / "snap67_mdb"], "SatelliteQuenchingSurvival--snap67_fwd--0001.zip")
    if args.record_ledger:
        write_ledger(args.record_ledger[0], args.record_ledger[1])


if __name__ == "__main__":
    main()
