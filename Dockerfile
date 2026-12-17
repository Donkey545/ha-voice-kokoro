# Reproducible build of the patched Kokoro TTS server.
# Builds only from the upstream image plus the checked-in handler; no live
# container is required. See BUILD.md for what is and is not reproducible.
#
# KOKORO_REF must be declared before the first FROM to be usable in a FROM
# line; an ARG declared inside a stage is scoped to that stage only.
ARG KOKORO_REF=v3.2.0-cpu
# Pin the base by digest as well as tag, so the tag cannot move under us.
# Taken from this host's local copy with
#   docker image inspect debackerl/wyoming-kokoro-torch:v3.2.0-cpu --format '{{index .RepoDigests 0}}'
# -> debackerl/wyoming-kokoro-torch@sha256:e8f1d0822d38b657299cc2fa401e2c9e72f566899b4d9580f64fe9101acd680e
# That manifest resolves to the local config ID
# sha256:83fa1a3e526f07fc67073fc296f05544010c7a3173d904c963abece8e021d400 (1.53 GB).
ARG KOKORO_DIGEST=sha256:e8f1d0822d38b657299cc2fa401e2c9e72f566899b4d9580f64fe9101acd680e

FROM debackerl/wyoming-kokoro-torch:${KOKORO_REF}@${KOKORO_DIGEST}

# Cache KModel/KPipeline per process instead of per TCP connection.
# Without this, every Home Assistant reply reloads 313 MB (~1.25 s).
COPY handler/handler.py /usr/local/lib/python3.12/site-packages/wyoming_kokoro_torch/handler.py
