"""Download extra open experimental Raman datasets (Zenodo, CC BY 4.0) into data/raw/zenodo_<id>/.

Usage: python scripts/download_zenodo_extra.py [record_id ...]
Files bigger than MAX_MB are skipped unless the record is listed in ALLOW_BIG.
"""
import json
import time
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = {
    "21321257": "graphene sensors, voltage-dependent Raman (ACS Omega)",
    "3597385": "LIFT-printed graphene, Raman map",
    "20081556": "graphene grown on Ni-Au by pulsed laser ablation",
    "22819683": "WSe2 under uniaxial/biaxial strain",
    "21785768": "WS2 catalyst (pure and Rh-loaded)",
    "17886350": "2D/3D MoS2, WS2 catalysts",
    "14844501": "Mn-doped WSe2",
    "17085707": "WSe2 nanoflowers on MXene",
    "23609819": "two Raman peaks and transistor thresholds",
    "7799200": "hBN crystals grown at atmospheric pressure",
    "5866629": "Raman and PL of MoS2 flakes and pyramids",
    "4938100": "flaky graphite cleaning by ultrasound",
}
MAX_MB = 20
ALLOW_BIG = {"7799200"}


def fetch(rec: str):
    meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}", timeout=60))
    lic = meta["metadata"].get("license", {}).get("id")
    out = ROOT / "data" / "raw" / f"zenodo_{rec}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "zenodo_record.json").write_text(json.dumps(meta, indent=1))
    for f in meta["files"]:
        if f["size"] > MAX_MB * 1e6 and rec not in ALLOW_BIG:
            print(f"  skip {f['key']} ({f['size'] / 1e6:.0f} MB)")
            continue
        dest = out / f["key"]
        if not dest.exists():
            urllib.request.urlretrieve(f["links"]["self"], dest)
        if dest.suffix.lower() == ".zip":
            with zipfile.ZipFile(dest) as z:
                z.extractall(out / "extracted")
    print(f"{rec} [{lic}] {RECORDS.get(rec, '')}: {len(meta['files'])} files")


if __name__ == "__main__":
    for r in sys.argv[1:] or RECORDS:
        fetch(r)
        time.sleep(3)  # Zenodo rate limit
