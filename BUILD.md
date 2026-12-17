# Building the Kokoro TTS image

The deployed image `wyoming-kokoro-torch:warm2` was **not** built from a
Dockerfile. It was made with `docker commit` against a live container:
`docker history` shows warm2 as a single layer whose `CreatedBy` is the
container's `Cmd` and whose `COMMENT` is empty. Its exact bytes therefore cannot
be re-derived from this repository — the base layer, the commit timestamp and the
committed container's config are all part of the image, and warm2 has no
`RepoDigests` because it was never pushed.

What *is* reproducible is its behaviour, because all of the behaviour lives in
one file that was copied in from the container:

| Artifact | What it is |
|---|---|
| `handler/handler.py` | **canonical handler** — byte-identical to the file inside the running warm2 image (`sha256 a553f79c…`) |
| `Dockerfile` | upstream base pinned by tag **and** digest, plus the canonical handler |
| `build.sh` | builds `wyoming-kokoro-torch:<tag>` (default `repro-1`) and proves the handler bytes |

```bash
./build.sh repro-1      # tag is optional; default is repro-1
```

The script refuses to write the tags `warm2`, `warm`, `prewarm-backup` (they are
evidence), prints the built image ID, prints the sha256 of the `handler.py` that
went in, and re-reads that file out of the finished image to confirm the two
match. If the image ever contains different bytes than the checkout, the build
fails instead of producing a plausible-looking artifact.

Result on this host: 1.53 GB (the shared upstream base size; warm2 reports
1.75 GB because its `docker commit` history carries an extra 212 MB layer that
repro-1 does not need). Behaviour matches warm2 exactly on the probe texts — see
the verification section below.

## Historical patches are documentation, not build steps

`patch/0001`, `patch/0002` and `patch/0003` record how the handler evolved. **The
build applies none of them**; it copies the already-patched `handler/handler.py`
verbatim. Do not add a `patch -p1` step: the checked-in handler is the source of
truth, and applying a patch on top of it would either fail or double-apply.

- `0001-cache-model-per-process.patch` — warm: module-level model/pipeline cache
  (this is what stopped the ~1.25 s reload per connection).
- `0002-list-markers-and-min-length.patch` — warm2: strip bare enumerators,
  drop a glued trailing marker, carry units under 15 chars forward.
- `0003-first-unit-clause-split.patch` — warm3: **rejected**, not applied.
  Splitting the first unit at a clause boundary cut TTFA by 336 ms but added
  0.85 s of audio (a 0.80 s seam where the same comma pauses 0.34 s). The
  unapplied result is kept at `handler/rejected/warm3-handler.py`; the patch
  file carries a "do not apply" header.

## Verification: does a rebuild behave like warm2?

```bash
./build.sh repro-1
docker run -d --restart no -p 0.0.0.0:10501:10210 \
  -v /home/dlopriore/models:/models --name kokoro-repro-check \
  wyoming-kokoro-torch:repro-1 \
  /usr/local/bin/wyoming-kokoro-torch --debug --streaming \
  --uri tcp://0.0.0.0:10210 --voice bm_george --data-dir /models
```

Then drive port 10501 and the production 10500 with the same Wyoming
`Synthesize` requests and compare time-to-first-audio, chunk count and total
audio duration. They should match within a few percent, and the chunk pattern
should match exactly (same number of units). An extra unit or markedly longer
audio means the warm3 clause split has crept back into the image.

## Drift notes

- The warm2 image's stored `Cmd` still says `--voice af_sky`, because that is
  what the committed container was started with. The live container overrides it
  to `--voice bm_george`, and Home Assistant sends the voice per request anyway.
  The Ansible defaults carry the deployed values, not the image's metadata.
- warm3 is retained as `wyoming-kokoro-torch:warm3` for re-running the
  experiment; do not tag a new build `warm3` or the evidence is lost.
