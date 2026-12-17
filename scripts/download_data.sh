#!/usr/bin/env bash
# Download the Spotify Hit Predictor Dataset (Ansari, 2020) from 4TU.ResearchData
# (doi:10.4121/uuid:d77e74b0-66bc-47ac-8b25-5796d3084478) into data/.
# Produces data/dataset-of-{60,70,80,90,00,10}s.csv plus README.txt and LICENSE.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -fL --retry 5 --retry-delay 10 -o data/data.zip \
  https://data.4tu.nl/file/a3094315-d0d6-4326-8194-1536c709fa93/127746a2-5dbd-4f7c-a067-1d8b82869cbd
unzip -o -q data/data.zip -d data
rm data/data.zip
for f in data/dataset-of-*.csv; do
  echo "Saved $f ($(($(wc -l < "$f") - 1)) tracks)"
done
