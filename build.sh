#!/usr/bin/env bash
# Build the patched Kokoro image and print its image ID.
set -euo pipefail

cd "$(dirname "$0")"

docker build -t wyoming-kokoro-torch:warm3 .

echo "Built image ID:"
docker image inspect wyoming-kokoro-torch:warm3 --format '{{.Id}}'
