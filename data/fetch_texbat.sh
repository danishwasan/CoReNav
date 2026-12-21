#!/usr/bin/env bash
# Resumable, parallel download of TEXBAT (~430 GB) from UT Austin.
# Single connections to the UT server run at ~0.3-0.7 MB/s from the cluster,
# so each file is fetched as 1 GiB byte ranges written in place into a
# preallocated file. A chunk is marked done only after it is complete, so the
# script can be re-run at any time to resume. Each file is checked against
# its published .md5 at the end.
#
# Usage: fetch_texbat.sh [DEST] [PARALLEL]
set -euo pipefail

BASE="https://rnl-data.ae.utexas.edu/datastore/texbat"
DEST="${1:-$HOME/Datasets/TEXBAT}"
PAR="${2:-12}"
CHUNK=$((1024 * 1024 * 1024))
# Priority order: clean references first, then the dynamic scenarios.
FILES=(cleanStatic cleanDynamic ds6 ds4 ds3 ds2 ds1 ds5 ds7 ds8 cleanStatic80)

mkdir -p "$DEST/.chunks" "$DEST/processed"
cd "$DEST"

log() { echo "[$(date '+%F %T')] $*"; }

# Small metadata files.
for f in "${FILES[@]}"; do
  for ext in md5 xml; do
    [ -s "$f.$ext" ] || curl -sfL --retry 5 -o "$f.$ext" "$BASE/$f.$ext" || rm -f "$f.$ext"
  done
done
[ -s texbat_ds7_and_ds8.pdf ] || curl -sfL --retry 5 -o texbat_ds7_and_ds8.pdf "$BASE/texbat_ds7_and_ds8.pdf"
for d in cleanStatic ds2 ds3 ds7; do
  mkdir -p "processed/$d"
  for m in channel navsol txinfo; do
    [ -s "processed/$d/$m.mat" ] || curl -sfL --retry 5 -o "processed/$d/$m.mat" "$BASE/processed/$d/$m.mat"
  done
done
[ -s processed/readme.txt ] || curl -sfL -o processed/readme.txt "$BASE/processed/readme.txt"

fetch_chunk() {  # args: url file start end marker
  local url=$1 file=$2 s=$3 e=$4 mark=$5 n=$(( $4 - $3 + 1 )) tmp
  [ -e "$mark" ] && return 0
  tmp="$mark.part"
  for attempt in 1 2 3 4 5 6 7 8; do
    if curl -sf --retry 3 --speed-limit 10000 --speed-time 120 -r "$s-$e" "$url" -o "$tmp" \
       && [ "$(stat -c %s "$tmp")" -eq "$n" ]; then
      dd if="$tmp" of="$file" bs=4M seek="$s" oflag=seek_bytes conv=notrunc status=none
      rm -f "$tmp"; touch "$mark"; return 0
    fi
    sleep $((attempt * 15))
  done
  rm -f "$tmp"; echo "FAILED chunk $file $s-$e" >&2; return 1
}
export -f fetch_chunk

for f in "${FILES[@]}"; do
  if [ -e ".chunks/$f.verified" ]; then log "$f already verified"; continue; fi
  size=$(curl -sfIL "$BASE/$f.bin" | awk 'tolower($1)=="content-length:"{v=$2} END{gsub("\r","",v); print v}')
  [ -n "$size" ] || { log "cannot get size of $f.bin"; continue; }
  [ "$(stat -c %s "$f.bin" 2>/dev/null || echo 0)" -eq "$size" ] || fallocate -l "$size" "$f.bin"
  nchunks=$(( (size + CHUNK - 1) / CHUNK ))
  log "$f.bin: $size bytes, $nchunks chunks, $PAR parallel"
  for ((i = 0; i < nchunks; i++)); do
    s=$((i * CHUNK)); e=$((s + CHUNK - 1)); [ $e -ge $size ] && e=$((size - 1))
    echo "$BASE/$f.bin $DEST/$f.bin $s $e $DEST/.chunks/$f.$i.done"
  done | xargs -P "$PAR" -L 1 bash -c 'fetch_chunk "$@"' _ || true
  done_n=$(ls .chunks/$f.*.done 2>/dev/null | wc -l)
  if [ "$done_n" -ne "$nchunks" ]; then log "$f: only $done_n/$nchunks chunks; re-run to resume"; continue; fi
  if [ -s "$f.md5" ]; then
    want=$(grep -oiE '[0-9a-f]{32}' "$f.md5" | head -1)
    got=$(md5sum "$f.bin" | cut -d' ' -f1)
    if [ "${want,,}" = "$got" ]; then log "$f: md5 OK"; touch ".chunks/$f.verified"; rm -f .chunks/$f.*.done
    else log "$f: MD5 MISMATCH (want $want, got $got)"; fi
  else
    log "$f: no .md5 published; size matches"; touch ".chunks/$f.verified"; rm -f .chunks/$f.*.done
  fi
done
log "pass finished"
