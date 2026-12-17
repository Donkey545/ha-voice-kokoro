# ha-voice-kokoro

Kokoro text-to-speech for a Home Assistant Assist voice pipeline, packaged as a
Wyoming server, plus the small patch that stopped it reloading a 313 MB model
on every connection.

- Upstream: `debackerl/wyoming-kokoro-torch:v3.2.0-cpu`
- Model: Kokoro v1.0, 313 MB, CPU (PyTorch)
- Voices: 54; production speaks `bm_george` (British male), chosen per request by
  Home Assistant — the container's `--voice` is only a fallback
- Transport: Wyoming over TCP, streaming enabled

## What and why

Home Assistant speaks Assist replies through this server. The upstream handler
builds a `KModel` in `KokoroEventHandler.__init__`, and the Wyoming server
constructs a handler per TCP connection. Consequently every new connection
reloaded the model and took ~1.9 s before it could synthesize. A persistent
connection took ~0.5 s.

The patch moves the model and the per-language `KPipeline` map to module level,
behind a `threading.Lock()` with double-checked initialization. New connections
now cost the same as persistent ones (~500 ms); the 2 s load happens once per
container start. Audio output is byte-for-byte unchanged. Full numbers are in
[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

The patch was produced by diffing the handler from the real pre-patch image
against the handler copied out of the running patched container. It was **not**
reconstructed by hand.

`patch/0002-list-markers-and-min-length.patch` (image `warm2`) fixes two
sentence-splitting defects in the same handler: a bare enumerator (`"1."`) was
synthesized as its own utterance, and the *next* item's marker could be glued
onto the end of the previous clause (`"... before adding wet ingredients 2."`).
Leading markers are now stripped, a trailed enumerator is dropped only when it
continues the list's numbering, and units under 15 characters are carried
forward into the next unit instead of being spoken or dropped. The model cache
from 0001 is untouched.

## Layout

```
Dockerfile                              upstream image (tag + digest pin) + patched handler
build.sh                                build :<tag> (default repro-1), print image ID + handler sha256
BUILD.md                                what is and is not reproducible; why warm2 cannot be rebuilt byte-for-byte
handler/handler.py                      canonical patched handler, identical to the file in the warm2 image
handler/rejected/warm3-handler.py       rejected clause-split variant, kept for reference only
patch/0001-cache-model-per-process.patch  diff vs upstream v3.2.0-cpu
patch/0002-list-markers-and-min-length.patch  diff vs :warm (list handling)
patch/0003-first-unit-clause-split.patch  diff vs :warm2 — REJECTED, documentation only
docs/MEASUREMENTS.md                    before/after numbers and rollback notes
```

## Build

No live container is needed; everything comes from the upstream image plus the
checked-in handler. The patches are documentation and are never applied by the
build; `handler/handler.py` is already the finished file.

```bash
./build.sh repro-1        # tag argument optional; default is repro-1
```

This builds `wyoming-kokoro-torch:<tag>`, prints the resulting image ID and the
sha256 of the `handler.py` that went in, and then reads that file back out of the
image to prove the two match. It refuses the tags `warm2`, `warm`, and
`prewarm-backup`, which are kept as evidence. Override the upstream tag at build
time if desired (the digest pin must then be updated too, or the build will fail
rather than silently use a different base):

```bash
docker build --build-arg KOKORO_REF=v3.2.0-cpu -t wyoming-kokoro-torch:repro-1 .
```

See [BUILD.md](BUILD.md) for why `warm2` itself cannot be reproduced byte-for-byte.

## Run (current deployment)

```bash
docker rm -f wyoming-kokoro-torch
docker run -d --restart unless-stopped -p 0.0.0.0:10500:10210 \
  -v /home/dlopriore/models:/models --name wyoming-kokoro-torch \
  wyoming-kokoro-torch:warm2 \
  /usr/local/bin/wyoming-kokoro-torch --debug --streaming \
  --uri tcp://0.0.0.0:10210 --voice bm_george --data-dir /models
```

The container listens on `10210/tcp` internally; the host publishes `10500`.
Home Assistant points at `tcp://<host>:10500`.

`--voice` here is only the fallback default: Home Assistant supplies the voice
name in each `synthesize` request and overrides it (see [Voice](#voice)).

## Voice

Production speaks **`bm_george`** — Kokoro's British male voice. Home Assistant
sends the voice name in every `synthesize` request, so the audible voice is
whatever HA asks for, not whatever the container was started with. Recent
traffic is 121/126 requests for `bm_george`.

British male packs present in `/models`: `bm_george`, `bm_lewis`, `bm_fable`.
There is no `bm_daniel` pack; requesting it fails.

- **Changing the voice does not require recreating the container.** HA overrides
  `--voice` per request, so pointing HA at `bm_lewis` or `bm_fable` takes effect
  on the next reply. Only the pack file has to exist under `/models`.
- **It does invalidate pre-rendered or cached audio.** Anything synthesised
  ahead of time is tied to the voice used to render it. No such cache exists on
  disk today (the canned-phrase cache is a backlog item), so nothing has to be
  regenerated right now — but a future cache must key on the voice name.
- **The container default is still worth keeping in sync** (`--voice bm_george`,
  set in the run command above and in `docker-backups/restore.sh`). It is only a
  fallback for clients that omit the voice, but leaving it on the old default
  makes a restore or a direct Wyoming test sound wrong for no reason.

## Verify the fix

Restart the container, then measure the first connection (cold, expected ~2 s)
and repeated **new** connections (expected ~0.5 s). Connecting alone triggers
handler construction, so `describe` is enough to include the model load.

```bash
python3 - <<'PY'
import json, socket, time

def read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf

def read_event(sock):
    line = b""
    while not line.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise EOFError
        line += chunk
    hdr = json.loads(line)
    data = {}
    n = hdr.get("data_length", 0)
    if n:
        data = json.loads(read_exact(sock, n))
    payload = read_exact(sock, hdr["payload_length"]) if hdr.get("payload_length") else None
    return hdr["type"], data, payload

def send_event(sock, typ):
    # Wyoming header is one JSON line; no data/payload on describe.
    sock.sendall(json.dumps({"type": typ}).encode() + b"\n")

def describe(host="127.0.0.1", port=10500):
    t0 = time.perf_counter()
    s = socket.create_connection((host, port), timeout=60)
    send_event(s, "describe")
    read_event(s)                      # info
    ms = (time.perf_counter() - t0) * 1000
    s.close()
    return ms

print("cold/new connection: %.0f ms" % describe())   # ~2000 once per start
for i in range(5):
    print("new connection %d: %.0f ms" % (i + 1, describe()))  # ~500

# Persistent connection: several requests on one socket
s = socket.create_connection(("127.0.0.1", 10500), timeout=60)
for i in range(3):
    t0 = time.perf_counter()
    send_event(s, "describe")
    read_event(s)
    print("persistent %d: %.0f ms" % (i + 1, (time.perf_counter() - t0) * 1000))
s.close()
PY
```

Before the patch, new connections measured ~1,944 ms against ~500 ms
persistent. After, new connections measure ~515 ms: the delta collapsed from
1,430 ms to 13 ms.

Sanity-check that the running container has the patch:

```bash
docker exec wyoming-kokoro-torch grep -n '_PIPELINES\|def get_model' \
  /usr/local/lib/python3.12/site-packages/wyoming_kokoro_torch/handler.py
```

## Rollback

The patch exists only inside the image/container. Recreating the container from
the original tag throws it away and restores the slow path.

```bash
docker rm -f wyoming-kokoro-torch
docker run -d --restart unless-stopped -p 0.0.0.0:10500:10210 \
  -v /home/dlopriore/models:/models --name wyoming-kokoro-torch \
  debackerl/wyoming-kokoro-torch:v3.2.0-cpu \
  /usr/local/bin/wyoming-kokoro-torch --debug --streaming \
  --uri tcp://0.0.0.0:10210 --voice bm_george --data-dir /models
```

Other snapshots: `wyoming-kokoro-torch:prewarm-backup` is the pre-patch
snapshot; `wyoming-kokoro-torch:warm2` is the image **currently running** (model
cache + list handling, whole-sentence first unit); `wyoming-kokoro-torch:warm`
predates the list fix.

Retained-but-rejected images:

- `wyoming-kokoro-torch:warm3` (`sha256:be119544…`) adds the first-unit clause
  split (`patch/0003-first-unit-clause-split.patch`). It cuts TTFA on a long
  opening sentence by ~29% but adds **+20% audio duration** (+0.85 s) through an
  inter-unit seam, and it never fires for the short openers real replies use. It
  is kept only so the experiment can be re-run in one command; see
  [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md#clause-split-experiment-warm3--rejected).
  The rejected handler is also checked in at `handler/rejected/warm3-handler.py`.
  `./build.sh` no longer tags anything `warm3`, so a rebuild cannot overwrite it.
