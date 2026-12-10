#!/usr/bin/env bash
# fetch.sh <listfile> <program> <outdir> : download Roman L2 files from the public bucket, 3 at a time, resumable
set -u
list="$1"; prog="$2"; out="$3"; mkdir -p "$out"
xargs -a "$list" -P 3 -I{} sh -c 'f="$1"; o="$2/$f"; [ -s "$o.done" ] && exit 0; curl -sS --retry 5 --retry-delay 3 -C - -o "$o" "https://stpubdata.s3.amazonaws.com/roman/public/'"$prog"'/L2/$f" && echo ok > "$o.done"' _ {} "$out"
ls "$out"/*.done 2>/dev/null | wc -l
