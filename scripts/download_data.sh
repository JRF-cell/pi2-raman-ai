#!/usr/bin/env bash
# Download the public datasets used by the project into data/raw/.
# Both are CC BY 4.0. Run from the repository root:  bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MC=data/raw/materialscloud_bq-vp
mkdir -p "$MC"
echo "Materials Cloud: Li et al., ab initio Raman spectra of 2D materials (doi:10.24435/materialscloud:bq-vp)"
for f in data.zip README.txt files_description.md; do
  curl -fSL -o "$MC/$f" "https://archive.materialscloud.org/api/records/sqstg-vcd29/files/$f/content"
done
unzip -q -o "$MC/data.zip" -d "$MC/extracted"

ZEN=data/raw/zenodo_17311728
mkdir -p "$ZEN"
echo "Zenodo 17311728: Kurtash et al., MoS2 memtransistors: 1L, 2H bilayer and twisted bilayer regions (Raman maps, 532 nm)"
curl -fSL -o "$ZEN/Dataset.zip" "https://zenodo.org/api/records/17311728/files/Dataset.zip/content"
unzip -q -o "$ZEN/Dataset.zip" -d "$ZEN/extracted"
echo "Done."
