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

## Rollback images

| Image | Role |
|-------|------|
| `debackerl/wyoming-kokoro-torch:v3.2.0-cpu` | original upstream, untouched |
| `wyoming-kokoro-torch:prewarm-backup` | snapshot taken before patching |
| `wyoming-kokoro-torch:warm` | patched image, currently running |

**WARNING:** the patch lives only in the container's writable layer unless it
is baked into an image. Recreating the container from the original tag
(`debackerl/wyoming-kokoro-torch:v3.2.0-cpu`) silently discards it and restores
the ~1.9 s per-connection reload. Pin and deploy the `wyoming-kokoro-torch:warm`
image (built from this repository's Dockerfile).
