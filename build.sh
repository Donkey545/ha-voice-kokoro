#!/usr/bin/env bash
# Build the patched Kokoro image and print its identity.
#
#   ./build.sh [tag]        # default tag: repro-1
#
# The image is tagged wyoming-kokoro-torch:<tag>. On success this prints the
# built image ID *and* the sha256 of handler/handler.py that went into it, and
# re-reads that file out of the image to prove the two match. That is what makes
# the artifact traceable back to a commit.
set -euo pipefail

cd "$(dirname "$0")"

TAG="${1:-repro-1}"
IMAGE="wyoming-kokoro-torch:${TAG}"

# The deployed image and the historical snapshots are evidence. Refuse to
# overwrite them; pick another tag or retag the old image first.
case "$TAG" in
    warm2|warm|prewarm-backup)
        echo "refusing to overwrite protected image ${IMAGE}" >&2
        echo "choose another tag (e.g. ${TAG}-test) or retag the old image first" >&2
        exit 2
        ;;
esac

HANDLER="handler/handler.py"
HANDLER_SHA="$(sha256sum "$HANDLER" | awk '{print $1}')"

docker build -t "$IMAGE" .

IMAGE_ID="$(docker image inspect "$IMAGE" --format '{{.Id}}')"

# Read the handler back out of the image and compare with the source file.
BUILT_SHA="$(docker run --rm --network none --entrypoint sha256sum "$IMAGE" \
    /usr/local/lib/python3.12/site-packages/wyoming_kokoro_torch/handler.py \
    | awk '{print $1}')"

if [ "$BUILT_SHA" != "$HANDLER_SHA" ]; then
    echo "ERROR: handler in image (${BUILT_SHA}) != ${HANDLER} (${HANDLER_SHA})" >&2
    exit 3
fi

echo
echo "Built:      ${IMAGE}"
echo "Image ID:   ${IMAGE_ID}"
echo "handler.py: ${HANDLER}"
echo "  sha256:   ${HANDLER_SHA}"
echo "  verified: image copy matches the source file"
