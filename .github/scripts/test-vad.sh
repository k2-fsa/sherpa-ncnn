#!/usr/bin/env bash

set -e

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

echo "EXE is $EXE"
echo "PATH: $PATH"

which $EXE

cd build

base_url=https://github.com/k2-fsa/sherpa-ncnn/releases/download/models
archive=sherpa-ncnn-silero-vad.tar.bz2

# A failed download may return an error page instead of the model archive.
for attempt in 1 2 3; do
  if curl -fSL -O "$base_url/$archive" && tar tf "$archive" >/dev/null; then
    break
  fi
  if [ "$attempt" -eq 3 ]; then
    log "Failed to download a valid $archive"
    exit 1
  fi
  sleep "$attempt"
done

tar xvf "$archive"
rm "$archive"
ls -lh sherpa-ncnn-silero-vad

curl -fSL --retry 3 -O "$base_url/lei-jun-test.wav"

$EXE

ls -lh *.wav
rm -rfv sherpa-ncnn-*
rm *.wav
