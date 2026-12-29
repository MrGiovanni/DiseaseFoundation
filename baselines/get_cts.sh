#!/usr/bin/env bash
# Download Merlin test CTs from Stanford AIMI and prepare them for the baselines.
#
#   bash baselines/get_cts.sh CASES DIR      e.g.  bash baselines/get_cts.sh baselines/subset20.txt ~/merlin
#
# CASES: Merlin ids, one per line (baselines/subset20.txt, or data/official_test_cases.txt for the full test set).
# Writes DIR/merlin_data/<merlin_id>.nii.gz (the original CTs) and DIR/prepared/<merlin_id>.nii.gz (the baselines' input,
# see prepare_cts.py). The download URL is asked for once (input hidden) and never stored. PYTHON: a python with
# nibabel (default: python). WORKERS: CTs prepared in parallel (default: 8, or fewer if the machine has fewer cores).
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CASES=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); DIR=$2
mkdir -p "$DIR"; DIR=$(cd "$DIR" && pwd)
N=$(wc -l < "$CASES")

todo=$(while read -r c; do [ -s "$DIR/merlin_data/$c.nii.gz" ] || echo "merlin_data/$c.nii.gz"; done < "$CASES")
if [ -n "$todo" ]; then                                 # download only the missing CTs
  if [ ! -x "$DIR/bin/azcopy" ]; then
    mkdir -p "$DIR/bin"; curl -sSfL https://aka.ms/downloadazcopy-v10-linux -o "$DIR/bin/azcopy.tar.gz"
    tar -xzf "$DIR/bin/azcopy.tar.gz" -C "$DIR/bin" --strip-components=1
  fi
  echo "$todo" > "$DIR/ct_files.txt"
  [ -t 0 ] && echo "Paste your Merlin download URL from Stanford AIMI (input hidden; it is not stored):"
  IFS= read -r -s BLOB_URL || true; [ -n "$BLOB_URL" ] || { echo "no URL given" >&2; exit 2; }
  echo "downloading $(wc -l < "$DIR/ct_files.txt") CTs (about 120 MB each)"
  AZCOPY_LOG_LOCATION=$DIR/azlogs AZCOPY_JOB_PLAN_LOCATION=$DIR/azplans "$DIR/bin/azcopy" cp "$BLOB_URL" "$DIR" \
    --list-of-files "$DIR/ct_files.txt" --recursive --as-subdir=false --overwrite=false > "$DIR/ct_download.log" 2>&1 \
    || { echo "CT download failed (see $DIR/ct_download.log)" >&2; exit 1; }
  unset BLOB_URL; rm -rf "$DIR/azlogs" "$DIR/azplans" "$DIR/ct_download.log"
fi
NC=$(nproc 2>/dev/null || echo 1); W=${WORKERS:-$(( NC < 8 ? NC : 8 ))}
"${PYTHON:-python}" "$REPO/baselines/prepare_cts.py" --ct_dir "$DIR/merlin_data" --out "$DIR/prepared" --cases "$CASES" --workers "$W" | tail -1
echo "$N CTs ready in $DIR/prepared"
