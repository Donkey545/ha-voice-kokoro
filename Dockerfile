# Reproducible build of the patched Kokoro TTS server.
# Builds only from the upstream image plus the checked-in handler; no live
# container is required.
#
# KOKORO_REF must be declared before the first FROM to be usable in a FROM
# line; an ARG declared inside a stage is scoped to that stage only.
ARG KOKORO_REF=v3.2.0-cpu

FROM debian:trixie-slim AS base
FROM debackerl/wyoming-kokoro-torch:${KOKORO_REF}
# Cache KModel/KPipeline per process instead of per TCP connection.
# Without this, every Home Assistant reply reloads 313 MB (~1.25 s).
COPY handler/handler.py /usr/local/lib/python3.12/site-packages/wyoming_kokoro_torch/handler.py
