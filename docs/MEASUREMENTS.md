# Kokoro TTS: per-connection model reload and fix

Host: AMD Ryzen 5 PRO 5650GE (6C/12T, Zen 3), 64 GB DDR4-3200.
Server: `wyoming-kokoro-torch`, upstream `debackerl/wyoming-kokoro-torch:v3.2.0-cpu`,
CPU backend, Kokoro v1.0 model (313 MB), streaming enabled.

## Root cause

`KokoroEventHandler.__init__` constructed a fresh `KModel` and a per-instance
`self._pipelines = {}` for **every** TCP connection:

```python
self._model = KModel(model=find_model_file("kokoro-v1_0.pth", data_dirs),
                     config=find_model_file("config.json", data_dirs)) \
                 .to(self.cli_args.device).eval()
if self.cli_args.compile:
    self._model.compile(dynamic=True)
self._pipelines: Dict[str, KPipeline] = {}
```

The Wyoming server builds one handler per connection
(`AsyncServer.run(partial(KokoroEventHandler, ...))`), so every new Home
Assistant connection paid the full 313 MB model load again. Home Assistant
opens a new connection for most replies; it does not keep one pooled.

Voices (`_VOICE`, `_VOICE_NAME`, `_VOICE_LOCK`) were already module-level
singletons, which is why changing voices did not reload the model. The patch
follows that existing pattern rather than introducing a new design.

## The fix

`patch/0001-cache-model-per-process.patch`:

- adds `import threading`;
- adds module-level `_MODEL`, `_PIPELINES`, `_MODEL_LOCK = threading.Lock()`;
- adds `get_model(cli_args, data_dirs)` with double-checked locking;
- replaces per-instance `KModel(...)` construction with
  `self._model = get_model(self.cli_args, data_dirs)`;
- makes `get_pipeline()` read/write module-level `_PIPELINES` (under the same
  lock) instead of `self._pipelines`.

The keyed `_MODEL_LOCK` also serialises first-time pipeline construction, which
is safe because construction is fast and only happens once per language.

## Measurements

All times are wall-clock milliseconds, measured on the host above.

### Connection latency, before the patch

New TCP connection (new handler, cold model load):

| Sample | ms |
|--------|----|
| 1 | 2,019 |
| 2 | 1,910 |
| 3 | 1,876 |
| **Mean** | **~1,944** |

Persistent connection (handler already alive):

| Sample | ms |
|--------|----|
| 1 | 1,851 |
| 2 | 506 |
| 3 | 509 |

The first persistent sample is the one-time voice/model warmup on the live
handler; subsequent requests settle at ~500 ms.

### Connection latency, after the patch

New TCP connection:

| Sample | ms |
|--------|----|
| 1 | 538 |
| 2 | 500 |
| 3 | 530 |
| 4 | 507 |
| 5 | 500 |
| **Mean** | **~515** |

Persistent connection:

| Sample | ms |
|--------|----|
| 1 | 502 |
| 2 | 534 |
| 3 | 494 |

New-vs-persistent delta: **1,430 ms -> 13 ms**.

Cold start is still **2.0 s**, paid once per container start when the shared
model is first constructed. This is expected and unavoidable without an
off-process model server.

### Effect inside the end-to-end voice turn

The TTS stage of a Home Assistant turn dropped from **1,559 ms to 556 ms**
(-64%) once the fake per-connection load disappeared.

**556 ms is a whole-request TTS stage time, not time-to-first-audio (TTFA).** It
is the time from `synthesize` to the last audio chunk on a warm connection. The
first chunk leaves earlier, because streaming synthesizes one sentence at a time
and emits its PCM as soon as that sentence is done.

| metric | value | note |
|--------|-------|------|
| TTS stage (whole request) | ~556 ms | time from request to last audio chunk, warm connection |
| time to first audio | ~580–730 ms | first chunk released; ≈0.23 × audio duration of the first sentence |
| audio-start event | ~0.4 ms | protocol ack, before synthesis |

TTFA ≈ RTF (0.23) × duration of the first emitted unit, so a short opening
sentence is the only lever on it: shortening the opener shortens TTFA, while the
rest of the reply does not matter. `--samples-per-chunk` cannot affect TTFA
because chunking happens *after* a sentence has been synthesized — the whole
sentence's PCM is already in memory and is then sliced into 1024-sample chunks.

### Audio output is unchanged

Verified against the pre-patch image:

- 24,000 Hz, 16-bit mono;
- 49,200 frames, 2.050 s;
- identical byte count before and after;
- 77% non-zero samples;
- 54 voices advertised;
- streaming path emits 49 audio chunks.

The patch changes object lifetime only; it does not touch synthesis, voice
loading, chunking, or the audio format.

## List handling (`warm2`)

The sentence splitter used by the streaming path treats any `.` as a sentence
end, so an enumerated reply was read badly:

```
Synthesizing stream sentence: 1.
Synthesizing stream sentence: Mix flour, sugar, and baking powder before adding wet ingredients 2.
```

A bare marker (`"1."`) became its own utterance, and the next item's number was
glued onto the end of the previous clause, which Kokoro then read aloud as
"two". `warm2` (`patch/0002-list-markers-and-min-length.patch`) strips leading
list markers, drops a trailing enumerator only when it continues the list's
numbering (so a genuine "set the volume to 5." survives), and carries units
under 15 characters forward into the next unit instead of speaking or dropping
them.

Measured on `warm2` (voice `bm_george`, streaming):

| input | units synthesized before | after |
|-------|--------------------------|-------|
| "Here are three tips. 1. Mix the dry ingredients. 2. Add milk gradually. 3. Bake for twenty minutes." | 7 (`Here are three tips.`, `1.`, `Mix the dry ingredients.`, `2.`, ..., 12.575 s of audio) | 4 sentences, 8.925 s |
| "... 1. Mix flour, ... wet ingredients 2. Add milk gradually 3. ..." | `... wet ingredients 2.`, `Add milk gradually 3.` | marker stripped and trailing numbers removed |

**TTFA for list-shaped replies was unaffected**: the first unit ("Here are three
tips.") is unchanged by the fix, and TTFA is still set by the first sentence
alone. Audio duration shrinks because the spurious `one.`/`two.` units are gone.

## Rollback images

| Image | Role |
|-------|------|
| `debackerl/wyoming-kokoro-torch:v3.2.0-cpu` | original upstream, untouched |
| `wyoming-kokoro-torch:prewarm-backup` | snapshot taken before patching |
| `wyoming-kokoro-torch:warm` | patched image, model cache only (previous known-good) |
| `wyoming-kokoro-torch:warm2` | adds the list handling fix, currently running |

**WARNING:** the patch lives only in the container's writable layer unless it
is baked into an image. Recreating the container from the original tag
(`debackerl/wyoming-kokoro-torch:v3.2.0-cpu`) silently discards it and restores
the ~1.9 s per-connection reload. Pin and deploy the
`wyoming-kokoro-torch:warm2` image (built from this repository's Dockerfile);
recreating from `wyoming-kokoro-torch:warm` rolls back to the model cache only.
