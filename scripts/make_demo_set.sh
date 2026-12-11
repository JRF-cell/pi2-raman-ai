#!/usr/bin/env bash
# Copy a few real measured spectra (already downloaded into data/raw/) to data/demo/ with clear names,
# for a live demo of the app (upload them one by one). data/demo/ is not versioned.
# Needs: bash scripts/download_data.sh && python scripts/download_zenodo_extra.py
set -euo pipefail
cd "$(dirname "$0")/.."
R=data/raw; D=data/demo
mkdir -p "$D"
cp "$R/zenodo_21785768/Fig_10_2%Rh_Spent.txt"                              "$D/1_WS2_real_Zenodo21785768.txt"
cp "$R/zenodo_7799200/extracted/data/figure_2/c/batch23_afterEtching_080.txt" "$D/2_hBN_real_Zenodo7799200.txt"
cp "$R/zenodo_14844501/VZ2_017_021_VSCHT_D_0039_v1.csv"                    "$D/3_WSe2_real_Zenodo14844501.csv"
cp "$R/zenodo_5866629/MoS2-pyramid-Raman.txt"                              "$D/4_MoS2_pyramid_real_Zenodo5866629.txt"
cp "$R/zenodo_21321257/extracted/Figure 3 data - Raman spectra 0V0A_spatial average.txt" "$D/5_graphene_low_defect_real_Zenodo21321257.txt" 2>/dev/null \
  || cp "$(ls "$R"/zenodo_21321257/extracted/Figure\ 3\ data*.txt | head -1)" "$D/5_graphene_low_defect_real_Zenodo21321257.txt"
cp "$R/zenodo_20081556/Sample 1_raw.txt"                                   "$D/6_graphene_defective_real_Zenodo20081556.txt"
cp "$R/zenodo_7799200/extracted/data/figure_2/c/ReadMe.txt"                "$D/7_not_a_spectrum_ReadMe.txt"
ls -1 "$D"
