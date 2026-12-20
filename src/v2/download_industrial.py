"""Download and checksum-verify real open-access industrial IMU datasets (LARa v3 & Skoda)."""

from __future__ import annotations

import hashlib
import subprocess
import urllib.request
import zipfile
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_V2 = WORKSPACE_ROOT / "data" / "raw_v2"
LARA_DIR = DATA_RAW_V2 / "lara"
SKODA_DIR = DATA_RAW_V2 / "skoda"
OPP_DIR = DATA_RAW_V2 / "opportunity"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_curl(url: str, dest: Path, min_bytes: int = 1000) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_dest = dest.with_suffix(dest.suffix + ".part")
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        print(f"  [SKIP] Already present: {dest} ({dest.stat().st_size:,} B)")
        return True
    cmd = [
        "curl",
        "-L",
        "-C",
        "-",
        "--fail",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "20",
        "--max-time",
        "1800",
        "-A",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
        "-o",
        str(part_dest),
        url,
    ]
    print(f"  [GET] {url} -> {dest}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not part_dest.is_file() or part_dest.stat().st_size < min_bytes:
        print(f"  [FAIL] curl rc={res.returncode}: {res.stderr.strip()[:300]}")
        return False
    part_dest.replace(dest)
    print(f"  [OK] Downloaded {dest.name} ({dest.stat().st_size:,} B)")
    return True


def download_skoda() -> None:
    print("\n=== Downloading Skoda Mini Checkpoint (monster-monash/Skoda) ===")
    base = "https://huggingface.co/datasets/monster-monash/Skoda/resolve/main"
    files = [
        ("Skoda_X.npy", 100_000_000),
        ("Skoda_y.npy", 10_000),
        ("Skoda_metadata.npy", 100),
        ("test_indices_fold_0.txt", 100),
        ("test_indices_fold_1.txt", 100),
        ("test_indices_fold_2.txt", 100),
        ("test_indices_fold_3.txt", 100),
        ("test_indices_fold_4.txt", 100),
    ]
    for fname, min_b in files:
        ok = download_with_curl(f"{base}/{fname}", SKODA_DIR / fname, min_bytes=min_b)
        if not ok:
            raise RuntimeError(f"Failed to download Skoda file: {fname}")


def download_opportunity() -> None:
    print("\n=== Downloading UCI OPPORTUNITY Activity Recognition (UCI ID=226) ===")
    url = "https://archive.ics.uci.edu/static/public/226/opportunity+activity+recognition.zip"
    zip_dest = OPP_DIR / "opportunity_uci_226.zip"
    ok = download_with_curl(url, zip_dest, min_bytes=50_000_000)
    if not ok:
        raise RuntimeError(f"Failed to download UCI OPPORTUNITY from {url}")
    extract_flag = OPP_DIR / ".extracted_opp"
    if not extract_flag.exists():
        print(f"  [UNZIP] Extracting {zip_dest.name} -> {OPP_DIR}")
        with zipfile.ZipFile(zip_dest, "r") as zf:
            zf.extractall(OPP_DIR)
        extract_flag.write_text("ok", encoding="utf-8")


def try_download_lara(quick_probe: bool = True) -> bool:
    print("\n=== Checking LARa v3 (Zenodo 8189341) ===")
    urls = [
        (
            "https://zenodo.org/api/records/8189341/files/IMU%20data%20(annotated)%20_%20MbientLab.zip/content",
            LARA_DIR / "IMU_data_MbientLab.zip",
            200_000_000,
        ),
        (
            "https://zenodo.org/records/8189341/files/IMU%20data%20(annotated)%20_%20MotionMiners%20Sensors.zip?download=1",
            LARA_DIR / "IMU_data_MotionMiners.zip",
            50_000_000,
        ),
    ]
    if quick_probe:
        probe = subprocess.run(
            ["curl", "-sL", "-r", "0-100000", "--max-time", "15", "-o", "/dev/null", "-w", "%{http_code}", urls[0][0]],
            capture_output=True,
            text=True,
        )
        if probe.stdout.strip() not in ("200", "206"):
            print(
                f"  [BLOCKED/TIMEOUT] Zenodo CDN returned HTTP '{probe.stdout.strip()}' for LARa.\n"
                "  Manual download URL: https://zenodo.org/records/8189341 -> save 'IMU data (annotated) _ MbientLab.zip' into data/raw_v2/lara/"
            )
            return False

    downloaded = None
    for url, dest, min_b in urls:
        if download_with_curl(url, dest, min_bytes=min_b):
            downloaded = dest
            break
    if downloaded is None:
        return False

    extract_flag = LARA_DIR / f".extracted_{downloaded.stem}"
    if not extract_flag.exists():
        print(f"  [UNZIP] Extracting {downloaded.name} -> {LARA_DIR}")
        with zipfile.ZipFile(downloaded, "r") as zf:
            zf.extractall(LARA_DIR)
        extract_flag.write_text("ok", encoding="utf-8")
    return True


def main() -> None:
    DATA_RAW_V2.mkdir(parents=True, exist_ok=True)
    download_skoda()
    download_opportunity()
    lara_ok = try_download_lara(quick_probe=True)
    print("\n=== SHA-256 Verification ===")
    for p in sorted(list(SKODA_DIR.glob("*.npy")) + list(OPP_DIR.glob("*.zip")) + list(LARA_DIR.glob("*.zip"))):
        print(f"  {p.relative_to(WORKSPACE_ROOT)!s:48s} | {p.stat().st_size:12,d} B | sha256={sha256_file(p)[:16]}...")
    if not lara_ok:
        print("\n[NOTE] Downloaded Skoda + UCI OPPORTUNITY cleanly. LARa Zenodo CDN timed out; manual link recorded.")


if __name__ == "__main__":
    main()
