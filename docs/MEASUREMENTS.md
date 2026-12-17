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
| TTS stage (whole request) | ~556 ms | time from request to last audio chunk, warm connection, short reply (not the 3.025 s text in the next row) |
| time to first audio | **707 ms** | measured, "Very good. The loft lights are off." (3.025 s, total 711 ms); see "The TTFA model" below |
| audio-start event | ~0.4 ms | protocol write, emitted after first-unit synthesis (see structural note below) |

**Superseded:** the old `~580–730 ms` row was an estimate (`≈0.23 ×` first-unit
duration) made before TTFA was fitted against audio duration. It has been
replaced by a regression over a controlled quiet-box run — see **"The TTFA model
(re-measured on a quiet box)"** below. The qualitative conclusion survives: TTFA
is set by the duration of the first *emitted unit*, so shortening the opener
shortens TTFA while the rest of the reply does not matter. `--samples-per-chunk`
cannot affect TTFA because chunking happens *after* the unit has been
synthesized — the whole unit's PCM is already in memory and is then sliced into
1024-sample chunks.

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
tips.") is unchanged by the fix, and TTFA is still set by the first emitted unit
alone. Audio duration shrinks because the spurious `one.`/`two.` units are gone.

## First-unit clause split (`warm3`)

**Outcome: rejected — see "Clause-split experiment (warm3) — REJECTED" below.**
This section records the design and the TTFA gain; the next one records why it
was not kept.

TTFA is set by the audio duration of the first emitted unit (now
`0.2458 · d`, no fixed term — see "The TTFA model" below), and the first unit is
a whole sentence, so a long opening sentence costs ~1 s before any sound.
`warm3` (`patch/0003-first-unit-clause-split.patch`) splits the **first unit
only** at its first clause boundary (`, `, `; ` or `: `) when that boundary is
at ≥ 25 characters and the unit is longer than 50 characters. After that unit
the stream reverts to sentence boundaries, so no reply gets a seam at every
comma.

Measured with an interleaved A/B (`warm2` on 10600, `warm3` on 10500, same host
load, 4 trials each, voice `bm_george`). **Both TTFA columns are contaminated —
see the correction note under the table.**

| case | `warm2` TTFA ⚠ | `warm3` TTFA ⚠ | audio `warm2` | audio `warm3` |
|------|--------------|--------------|---------------|---------------|
| "I found six lights in the loft, and I turned them all off." | 1,175 ms | 839 ms (-29%) | 4.250 s | 5.100 s |
| "Very good. The loft lights are off." (short opener) | 922 ms | 956 ms (+4%, noise) | 3.025 s | 3.025 s |

⚠ **Contaminated TTFA — do not cite these as the TTFA model.** This run was taken
on **2026-12-16 while wake-word training was running on the host**. CPU
contention inflated TTFA by roughly **215 ms**: the same text re-measured on a
quiet box on 2026-12-17 is **707 ms**, not 922 ms. The audio durations in the
table are **not** affected — they are properties of the text and the voice, not
of host load. The *direction* of the split's effect and its audio cost stand;
only the TTFA columns are overstated, and they are overstated in **both** arms,
so the ~336 ms benefit is itself overstated (see the roadmap note).

Why it is first-unit-only, and why the win is ~340 ms rather than ~700 ms: the
only eligible boundary in that sentence is the comma at character 32, and that
clause alone is 2.85 s of speech. The quiet-box fit predicts
`−62 + 0.2567 × 2,850 ≈ 669 ms`; the contaminated measurement above reads
839 ms. Splitting later clauses too would not lower TTFA — only the duration of
the *first* unit matters — while it would add seams. The rule must not be
widened to all commas.

The +0.85 s of audio is an inter-unit pause, not lost text: every word is still
spoken. Unit 1 ends with 0.54 s of trailing silence and unit 2 starts with
0.26 s of leading silence (0.80 s seam) where the same comma inside one
utterance pauses for 0.34 s. Short replies and list replies are unchanged
(2.525 s and 8.925 s respectively, identical to `warm2`).

## Clause-split experiment (warm3) — REJECTED

`warm3` was built, benchmarked and **rejected**. Production was rolled back to
`warm2`; the image is kept so the experiment is one command away.

**The change.** `patch/0003-first-unit-clause-split.patch` split the *first
emitted unit only*, at its first `,` / `;` / `:` boundary, when that boundary was
at least **25 characters** in and the unit was longer than **50 characters**.
Every later unit kept whole-sentence boundaries, so a reply never got a seam at
every comma.

Interleaved A/B (`warm2` on 10600, `warm3` on 10500, same host load, 4 trials
each, voice `bm_george`):

| case | TTFA `warm2` ⚠ | TTFA `warm3` ⚠ | audio `warm2` | audio `warm3` |
|------|--------------|--------------|---------------|---------------|
| long sentence, "I found six lights in the loft, and I turned them all off." | 1,175 ms | 839 ms (**-29%**) | 4.250 s | 5.100 s |
| short opener, "Very good. The loft lights are off." | 922 ms | 956 ms | 3.025 s | 3.025 s |

⚠ Both TTFA columns were taken **2026-12-16 under wake-word training on the
host** and are inflated by ~215 ms. Clean value for the short-opener row:
**707 ms** (see "The TTFA model" below). The 922 → 956 ms pair should be read as
707 → ~741 ms; the short-opener row never fires the split, so that difference is
noise either way.

**The disqualifying cost.** The same sentence produces **+0.85 s of audio**
(4.250 → 5.100 s, **+20%**) because the inter-unit seam pauses **0.80 s** where
the same comma inside one utterance pauses **0.34 s**. No text was lost: every
word is still spoken. The audio is *longer*, not shorter.

**Why rejected.**

- Net interaction length **increases by ~0.5 s** while prosody degrades — an
  audible seam mid-sentence.
- The split **never fires for the actual reply shape**. Real replies open with a
  short sentence ("Very good. …", "Done. …"), which the >50-character buffer
  excludes; the short-opener row above shows the split not firing at all. The
  gain therefore rarely applies.
- Paying 850 ms of extra audio on a long opener to save 336 ms of TTFA on a rare
  one makes the turn longer end to end. The 336 ms itself is **overstated**: it
  was measured under the same contention that inflated the rest of that A/B, so
  the clean saving is smaller. (Break-even arithmetic is in
  `ha-voice-roadmap/BACKLOG.md` item #12.)

**Deployment.** `warm2` is the deployed image. `warm3` is retained, not deleted,
at `sha256:be119544…`:

```bash
docker rm -f wyoming-kokoro-torch
docker run -d --restart unless-stopped -p 0.0.0.0:10500:10210 \
  -v /home/dlopriore/models:/models --name wyoming-kokoro-torch \
  wyoming-kokoro-torch:warm3 \
  /usr/local/bin/wyoming-kokoro-torch --debug --streaming \
  --uri tcp://0.0.0.0:10210 --voice bm_george --data-dir /models
```

**The TTFA model — superseded.** The old rule of thumb
(`TTFA ≈ 0.23 × audio_duration(first_unit)`) was an eye-fit to noisy,
load-contaminated points. It has been replaced by a proper regression over a
quiet-box run; see **"The TTFA model (re-measured on a quiet box)"** immediately
below. The numeric conclusion for this section is unchanged: reaching a
250–350 ms TTFA needs a first unit of only ~1.0–1.4 s of speech, and no sensible
clause boundary in a natural sentence provides one — the 25-character guard
cannot be lowered without splitting after a word or two. That is why the split
was rejected.

## The TTFA model (re-measured on a quiet box, 2026-12-17)

The earlier rule of thumb in this document — `TTFA ≈ 0.23 × audio_duration(first
unit)` — was fitted by eye to a handful of noisy points collected **while
wake-word training was running on the host**. It is replaced here by a regression
over a controlled run on an idle machine.

**History is kept, not overwritten.** The `922 ms` figure for `"Very good. The
loft lights are off."` still appears above, marked as load-contaminated with the
−215 ms correction to **707 ms**. It is retained deliberately: it is the number a
design decision was based on, and the record of *why* it was wrong is the
useful part.

### Measurement conditions

- **Quiet box.** `load1` fell 0.83 → 0.42 across the run, `gpu_busy_percent` was
  **0**, and no build processes were present (no `cc1plus` / `ninja` /
  `cmake --build` on the host).
- **5 reps per text, interleaved round-robin.** Every text is cycled once per
  rep, so drift in host state cannot bias one text against another.
- **Medians reported**, with min–max across the 5 reps.
- Every sample verified to contain **exactly one `AudioStart`**, so a duplicated
  event or an internal retry cannot inflate a measurement.
- **Per-trial load recorded.** `corr(load, TTFA) = +0.116` — the self-inflicted
  load *during* synthesis did not affect TTFA. The clearest evidence: the
  shortest text was **faster** at load **2.87** than at load **0.83**. In this
  range TTFA is a function of audio duration, not of host load.

### Measured

Single sentences, voice `bm_george`, streaming, one unit each:

| Text | TTFA median (min–max) | duration (s) | total (ms) | chunks | RTF |
|---|---|---|---|---|---|
| "The loft is dark." | 510 (506–535) | 2.125 | 512 | 50 | 0.241 |
| "The loft lights are off." | 586 (581–606) | 2.525 | 592 | 60 | 0.235 |
| "The loft lights are off and the door is locked." | 823 (817–874) | 3.500 | 828 | 83 | 0.237 |
| "I have turned off the loft lights and locked the front door." | 928 (920–1036) | 3.950 | 933 | 93 | 0.236 |
| "I have turned off every light in the loft, locked the front door, and set the kitchen pendants to forty percent." | 1808 (1774–1878) | 7.275 | 1821 | 171 | 0.250 |
| "I found six lights in the loft and one in the kitchen, and I have turned every one of them off as you asked." | 1809 (1783–1908) | 7.250 | 1819 | 170 | 0.251 |

Anchor below that range (same run):

| Text | TTFA median (min–max) | duration (s) |
|---|---|---|
| "Done." | 348 (329–366) | 1.200 |

Historical text `"Very good. The loft lights are off."` — 3.025 s of audio, one
unit — re-measured on the quiet box: **707 ms** TTFA (696–718), total 711 ms,
RTF 0.235. This is the corrected value for the contaminated `922 ms` above.

### The fit

Six points, ordinary least squares:

```
TTFA = −62 ms + 0.2567 · d            d = audio duration of the emitted unit (ms)
R²    = 0.9991
SE(F) = 19 ms
F (intercept) 95 % bootstrap CI = [−90, −27] ms
r (slope)     95 % bootstrap CI = [0.250, 0.267]
```

**The intercept is statistically indistinguishable from zero.** Its point
estimate is −62 ms with a narrow interval hugging zero, and adding the short
anchors drives it to exactly zero:

```
9 points (the six above + the sub-range anchors)
TTFA = 0 ms + 0.2458 · d
R²   = 0.9953
```

Use the origin-constrained form (`0 + 0.2458·d`) when reasoning about design. It
says the entire TTFA budget is proportional to audio duration: there is **no
setup term to optimise**, only the length of the first emitted unit to shorten.
Attaching a mechanistic story to the −62 ms is a mistake — see the trap and the
structural note below.

### "First unit" = the emitted unit's audio duration, **not** the first sentence

The `d` in the fit is the duration of the unit the server **actually emits**, not
the first sentence of the reply. Those differ, because `patch/0002` holds short
openers under `MIN_UNIT_CHARS = 15` and carries them into the next sentence. The
runtime log says so explicitly:

```
Holding short unit for next sentence: 'Very good.'
```

So **`"Very good."` is not a unit on its own.** It is merged into the sentence
that follows, and the first emitted unit is the combined
`"Very good. The loft lights are off."` — 3.025 s → 707 ms.

⚠ **Trap, recorded because it has already been re-derived once.** Treating
`"Very good."` as a unit of its own and subtracting its predicted TTFA from the
combined measurement produces a spurious **"~800 ms fixed cost"**. No such cost
exists. The apparent fixed term is simply the duration of the opener that was
wrongly counted as a separate unit. The 6-point intercept is −62 ms (≈0) and the
9-point fit's is 0. Do not re-derive the 800 ms.

### RTF, and why per-unit pipelining already works

RTF here is measured as `total_wall / audio_duration` = **0.235–0.251**, with the
worst case **0.251** at **7.25 s** of audio. Synthesis therefore runs **~4×
faster than real time** (1 / 0.2458 ≈ 4.1).

Consequence: **each unit is fully synthesised long before the previous one
finishes playing.** A 3 s unit costs ~0.71 s of synthesis and plays for 3 s; a
7 s unit costs ~1.8 s and plays for 7 s. Per-unit pipelining — synthesising the
next unit while the current one streams out — is therefore already fully hidden,
and **concurrent synthesis would not help**: the synthesiser is idle roughly
three quarters of the time that playback is running, and the first unit's cost is
paid before any sound exists, so parallelism cannot move TTFA. The only lever on
TTFA is `d` of the first emitted unit.

### Structural note: there is no per-request setup term

- **`AudioStart` is emitted only after `pipeline()` has produced the first unit's
  complete audio.** It is not sent at request receipt, so its timestamp already
  contains first-unit synthesis time. The "~0.4 ms audio-start event" elsewhere
  in this document is the protocol write itself, not a request-level TTFA
  component.
- **The voice `.pt` reloads only when the voice name changes** — `_VOICE` /
  `_VOICE_NAME` are module-level singletons under `_VOICE_LOCK`, so a repeated
  same-voice request pays no reload.
- **`KPipeline` is cached per language** in module-level `_PIPELINES`, so no
  pipeline is reconstructed per request.

Given all three, **no per-request setup term exists to attribute.** That is why
the origin-constrained fit is the right model, and why the −62 ms intercept
should not be given a mechanistic explanation.

## Rollback images

| Image | Role |
|-------|------|
| `debackerl/wyoming-kokoro-torch:v3.2.0-cpu` | original upstream, untouched |
| `wyoming-kokoro-torch:prewarm-backup` | snapshot taken before patching |
| `wyoming-kokoro-torch:warm` | model cache only |
| `wyoming-kokoro-torch:warm2` | adds the list handling fix — **deployed** |
| `wyoming-kokoro-torch:warm3` | first-unit clause split — retained but **rejected** (`sha256:be119544…`) |

**WARNING:** the patch lives only in the container's writable layer unless it
is baked into an image. Recreating the container from the original tag
(`debackerl/wyoming-kokoro-torch:v3.2.0-cpu`) silently discards it and restores
the ~1.9 s per-connection reload. Deploy the pinned
`wyoming-kokoro-torch:warm2` image (built from this repository's Dockerfile);
recreating from `wyoming-kokoro-torch:warm` rolls back the list fix as well, and
from the upstream tag the model cache too.
