#!/usr/bin/env bash
# Download assets/scratch.pte and assets/weights.bin for the model in src/llm/manifest.json from the
# GitHub release tagged model-<first 12 characters of the weights.bin sha256>, then check both hashes.
# Publish one with: gh release create model-<hash> assets/scratch.pte assets/weights.bin
set -euo pipefail
cd "$(dirname "$0")/.."

hash() { node -e "console.log(require('./src/llm/manifest.json').files['$1'].sha256)"; }
TAG="model-$(hash weights.bin | cut -c1-12)"
for file in scratch.pte weights.bin; do
  if [[ -f "assets/$file" ]] && [[ "$(shasum -a 256 "assets/$file" | cut -d' ' -f1)" == "$(hash $file)" ]]; then
    echo "assets/$file is current"
    continue
  fi
  gh release download "$TAG" --pattern "$file" --dir assets --clobber
  [[ "$(shasum -a 256 "assets/$file" | cut -d' ' -f1)" == "$(hash $file)" ]] || { echo "assets/$file: sha256 mismatch" >&2; exit 1; }
  echo "downloaded assets/$file from $TAG"
done
