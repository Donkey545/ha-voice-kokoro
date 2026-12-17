# REJECTED — reference only. Not built, not deployed, not imported.
#
# This is the warm3 handler (sha256 a7c2a80f70fdaf13352429bbd53cec920a4780e341e254d39949458eacc1cc76):
# the deployed warm2 handler plus a first-unit-only clause split
# (patch/0003-first-unit-clause-split.patch). It splits the first emitted unit
# at its first ", " / "; " / ": " boundary when the boundary is >= 25 chars in
# and the buffered unit is longer than 50 chars; later units keep whole-sentence
# boundaries.
#
# Measured interleaved A/B (warm2 vs warm3, same host load, 4 trials, bm_george):
#   long opener, "I found six lights in the loft, and I turned them all off."
#     TTFA   1,175 ms -> 839 ms   (-336 ms, -29%)
#     audio  4.250 s  -> 5.100 s  (+0.85 s, +20%)
#   short opener, "Very good. The loft lights are off."
#     TTFA     922 ms -> 956 ms   (noise)
#     audio  3.025 s  -> 3.025 s
# The +0.85 s is an inter-unit seam: the split pauses 0.80 s at the comma where
# the same comma inside one utterance pauses 0.34 s. The audio is longer, not
# shorter, and the gain only appears on rare long openers.
#
# Rejected in commit 7cf6eac; production was rolled back to warm2. Kept so the
# experiment is one command away. See docs/MEASUREMENTS.md and BUILD.md.

"""Event handler for clients of the server."""

import argparse
import asyncio
import sys
import threading
import time
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from kokoro import KModel, KPipeline
import torch
from sentence_stream import SentenceBoundaryDetector
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from .download import ensure_voice_exists, find_model_file

SAMPLE_RATE = 24000

# List handling. The sentence splitter treats an enumerator as a sentence of its
# own ("1.") and can also glue the *next* item's marker onto the end of the
# preceding clause ("... before adding wet ingredients 2."). Both are repaired
# before synthesis: a leading marker is stripped, and a trailing enumerator is
# dropped only when it continues this list's numbering, so a sentence that
# genuinely ends in a number ("set the volume to 5.") is left alone. Units
# shorter than MIN_UNIT_CHARS are held back and prepended to the next unit
# instead of being spoken as fragments or dropped.
_MARKER_PREFIX = re.compile(r"^\s*(?:(\d{1,2})[.)]|[-–—•*])(?:\s+|$)")
_TRAILING_ENUM = re.compile(r"\s+(\d{1,2})[.)]\s*$")
MIN_UNIT_CHARS = 15

# First-unit clause split. Time to first audio is ~0.23 x the audio duration of
# the first emitted unit, so a long opening sentence costs ~1 s before any
# sound. Splitting at *every* comma would put a prosody seam mid-sentence, so
# this is deliberately first-unit-only: it applies only while nothing has been
# spoken for this stream, and only when there is a clause boundary far enough in
# to make a sensible first unit. Everything after that unit uses sentence
# boundaries again.
_CLAUSE_BOUNDARY = re.compile(r"[,;:]\s")
FIRST_UNIT_MIN_BOUNDARY = 25  # shortest acceptable first unit, in characters
# Only split when this much text is already buffered, so short openers keep
# their whole-sentence prosody. Set to 50 rather than 60: the canonical case
# ("I found six lights in the loft, and I turned them all off.") is 58 chars,
# and a 60-char floor would exclude exactly the openers this is meant to help.
FIRST_UNIT_MIN_BUFFER = 50


def strip_list_marker(text: str) -> Tuple[str, Optional[int]]:
    """Strip a leading list marker; return the rest and the marker's number."""
    match = _MARKER_PREFIX.match(text)
    if match is None:
        return text.strip(), None
    number = int(match.group(1)) if match.group(1) else None
    return text[match.end() :].strip(), number


_LOGGER = logging.getLogger(__name__)

# Keep the most recently used voice loaded
_VOICE = None # will be a FloatTensor of the voice model
_VOICE_NAME: Optional[str] = None
_VOICE_LOCK = asyncio.Lock()

# Process-wide singletons. The handler is constructed per connection, so the
# model (313 MB, ~1.25 s to load) and the per-language pipelines are built once
# on first use and shared by every subsequent connection.
_MODEL: Optional[KModel] = None
_PIPELINES: Dict[str, KPipeline] = {}
_MODEL_LOCK = threading.Lock()


def get_model(cli_args: argparse.Namespace, data_dirs) -> KModel:
    """Return the shared KModel, loading it on first use."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                model = (
                    KModel(
                        model=find_model_file("kokoro-v1_0.pth", data_dirs),
                        config=find_model_file("config.json", data_dirs),
                    )
                    .to(cli_args.device)
                    .eval()
                )
                if cli_args.compile:
                    model.compile(dynamic=True)
                _MODEL = model
    return _MODEL


# class KCompiledModel(KModel):
#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)

#     @torch.compile
#     def forward(self, *args, **kwargs):
#         return super().forward(*args, **kwargs)


class KokoroEventHandler(AsyncEventHandler):
    def __init__(
        self,
        wyoming_info: Info,
        cli_args: argparse.Namespace,
        voices_info: Dict[str, Any],
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        data_dirs = cli_args.data_dir

        self.cli_args = cli_args
        self.wyoming_info_event = wyoming_info.event()
        self.voices_info = voices_info
        self.is_streaming: Optional[bool] = None
        self.sbd = SentenceBoundaryDetector()
        self._synthesize: Optional[Synthesize] = None
        self._carry_text = ""
        self._next_marker: Optional[int] = None
        self._audio_sent = False
        self._start_time: Optional[float] = None
        self._total_samples = 0

        self._model = get_model(self.cli_args, data_dirs)

    def get_pipeline(self, lang_code: str) -> KPipeline:
        with _MODEL_LOCK:
            if lang_code not in _PIPELINES:
                _PIPELINES[lang_code] = KPipeline(lang_code, model=self._model)
            return _PIPELINES[lang_code]

    async def _emit_unit(
        self,
        synthesize: Synthesize,
        finishing: bool = False,
        send_start: bool = True,
        send_stop: bool = True,
    ) -> bool:
        """Synthesize one cleaned sentence unit; returns True if audio was sent.

        Cleaned text is accumulated in ``self._carry_text``: a unit below
        MIN_UNIT_CHARS is held back and prepended to the next one rather than
        dropped, and when ``finishing`` is set whatever remains is emitted
        regardless of length. The very first unit of a stream may also be split
        at a clause boundary (see ``_split_first_unit``).
        """
        text, marker = strip_list_marker(synthesize.text or "")
        if marker is not None:
            # This unit was a list marker ("1.", "2)"), so the next item is
            # marker + 1; the marker itself is not spoken.
            self._next_marker = marker + 1
        if self._next_marker is not None:
            trailing = _TRAILING_ENUM.search(text)
            if trailing is not None and int(trailing.group(1)) == self._next_marker:
                # The next item's marker leaked onto the end of this clause.
                text = text[: trailing.start()].strip()
                self._next_marker += 1

        if text:
            self._carry_text = f"{self._carry_text} {text}".strip()

        if not self._carry_text:
            # Nothing left once the marker was stripped (e.g. a bare "1.").
            return False

        if not finishing and len(self._carry_text) < MIN_UNIT_CHARS:
            _LOGGER.debug("Holding short unit for next sentence: %r", self._carry_text)
            return False

        synthesize.text = self._carry_text
        self._carry_text = ""

        head, tail = self._split_first_unit(synthesize.text)
        if tail:
            # Start audio on the opening clause; the rest of that sentence is
            # emitted as its own unit straight away, so nothing is lost.
            _LOGGER.debug("Synthesizing first clause: %s", head)
            synthesize.text = head
            await self._handle_synthesize(
                synthesize, send_start=send_start, send_stop=False
            )
            self._audio_sent = True
            synthesize.text = tail
            return await self._emit_unit(
                synthesize,
                finishing=finishing,
                send_start=False,
                send_stop=send_stop,
            )

        await self._handle_synthesize(
            synthesize, send_start=send_start, send_stop=send_stop
        )
        self._audio_sent = True
        return True

    def _split_first_unit(self, text: str) -> Tuple[str, str]:
        """Split the first unit at its first eligible clause boundary.

        Returns (head, tail); tail is "" when the unit is left alone. Only used
        before anything has been spoken for this stream, so later units keep
        their whole-sentence prosody.
        """
        if self._audio_sent or len(text) <= FIRST_UNIT_MIN_BUFFER:
            return text, ""

        for match in _CLAUSE_BOUNDARY.finditer(text):
            if match.end() >= FIRST_UNIT_MIN_BOUNDARY:
                return text[: match.end()].strip(), text[match.end() :].lstrip()

        return text, ""

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent info")
            return True

        try:
            if Synthesize.is_type(event.type):
                if self.is_streaming:
                    # Ignore since this is only sent for compatibility reasons.
                    # For streaming, we expect:
                    # [synthesize-start] -> [synthesize-chunk]+ -> [synthesize]? -> [synthesize-stop]
                    return True

                # Sent outside a stream, so we must process it
                synthesize = Synthesize.from_event(event)
                self._synthesize = Synthesize(text="", voice=synthesize.voice)
                self.sbd = SentenceBoundaryDetector()
                self._carry_text = ""
                self._next_marker = None
                self._audio_sent = False
                start_sent = False
                for sentence in self.sbd.add_chunk(synthesize.text):
                    self._synthesize.text = sentence
                    if await self._emit_unit(self._synthesize, send_stop=False):
                        start_sent = True

                self._synthesize.text = self.sbd.finish()
                if not await self._emit_unit(
                    self._synthesize,
                    finishing=True,
                    send_start=not start_sent,
                    send_stop=True,
                ):
                    # No final sentence
                    await self.write_event(AudioStop().event())

                _LOGGER.debug("Time to last audio chunk: %s seconds (since first text chunk); total audio length: %s seconds", time.perf_counter() - self._start_time, self._total_samples / SAMPLE_RATE)
                self._start_time = None

                return True

            if not self.cli_args.streaming:
                # Streaming is not enabled
                return True

            if SynthesizeStart.is_type(event.type):
                # Start of a stream
                stream_start = SynthesizeStart.from_event(event)
                self.is_streaming = True
                self.sbd = SentenceBoundaryDetector()
                self._synthesize = Synthesize(text="", voice=stream_start.voice)
                self._carry_text = ""
                self._next_marker = None
                self._audio_sent = False
                _LOGGER.debug("Text stream started: voice=%s", stream_start.voice)
                return True

            if SynthesizeChunk.is_type(event.type):
                assert self._synthesize is not None
                stream_chunk = SynthesizeChunk.from_event(event)
                for sentence in self.sbd.add_chunk(stream_chunk.text):
                    _LOGGER.debug("Synthesizing stream sentence: %s", sentence)
                    self._synthesize.text = sentence
                    await self._emit_unit(self._synthesize)

                return True

            if SynthesizeStop.is_type(event.type):
                assert self._synthesize is not None
                self._synthesize.text = self.sbd.finish()
                # Final audio chunk(s): always emit what is left, however short.
                await self._emit_unit(self._synthesize, finishing=True)

                # End of audio
                await self.write_event(SynthesizeStopped().event())

                _LOGGER.debug("Time to last audio chunk: %s seconds (since first text chunk); total audio length: %s seconds", time.perf_counter() - self._start_time, self._total_samples / SAMPLE_RATE)
                self._start_time = None

                _LOGGER.debug("Text stream stopped")
                return True

            if not Synthesize.is_type(event.type):
                return True

            synthesize = Synthesize.from_event(event)
            return await self._handle_synthesize(synthesize)
        except Exception as err:
            await self.write_event(
                Error(text=str(err), code=err.__class__.__name__).event()
            )
            raise err

    async def _handle_synthesize(
        self, synthesize: Synthesize, send_start: bool = True, send_stop: bool = True
    ) -> bool:
        global _VOICE, _VOICE_NAME

        _LOGGER.debug(synthesize)

        if self._start_time is None:
            self._start_time = time.perf_counter()
            self._total_samples = 0

        raw_text = synthesize.text

        # Join multiple lines
        text = " ".join(raw_text.strip().splitlines())

        if self.cli_args.auto_punctuation and text:
            # Add automatic punctuation (important for some voices)
            has_punctuation = False
            for punc_char in self.cli_args.auto_punctuation:
                if text[-1] == punc_char:
                    has_punctuation = True
                    break

            if not has_punctuation:
                text = text + self.cli_args.auto_punctuation[0]

        # Resolve voice
        _LOGGER.debug("synthesize: raw_text=%s, text='%s'", raw_text, text)
        voice_name: Optional[str] = None
        if synthesize.voice is not None:
            voice_name = synthesize.voice.name

        if voice_name is None or voice_name == "":
            # Default voice
            voice_name = self.cli_args.voice

        assert voice_name is not None and voice_name != ""

        # Resolve alias
        voice_info = self.voices_info.get(voice_name, {})
        voice_name = voice_info.get("key", voice_name)
        assert voice_name is not None

        # Kokoro lang_code to fetch the correct pipeline
        lang_code = voice_name[0]

        pipeline = self.get_pipeline(lang_code)

        async with _VOICE_LOCK:
            if voice_name != _VOICE_NAME:
                # Load new voice
                _LOGGER.debug("Loading voice: %s", voice_name)

                ensure_voice_exists(
                    voice_name,
                    self.cli_args.data_dir,
                    self.cli_args.download_dir,
                    self.voices_info,
                )
                voice_model_path = find_model_file(
                    f"{voice_name}.pt", self.cli_args.data_dir
                )

                # TODO: voices can be mixed by seperating them by a comma
                _VOICE = pipeline.load_voice(str(voice_model_path))
                _VOICE_NAME = voice_name

        assert _VOICE is not None

        width = 2 # in bytes

        if send_start:
            await self.write_event(
                AudioStart(
                    rate=SAMPLE_RATE,
                    width=width,
                    channels=1,
                ).event(),
            )

        bytes_per_chunk = width * self.cli_args.samples_per_chunk

        for _, (graphenes, phonemes, audio) in enumerate(pipeline(text, voice=_VOICE, speed=self.cli_args.speed, split_pattern=None)):
            max_volume = 0.95 / np.abs(audio).max()
            if self.cli_args.volume > max_volume:
                _LOGGER.warning("Volume is too high, reducing to %s", max_volume)

            raw_audio = np.array(audio * 32767.0 * np.minimum(max_volume, self.cli_args.volume), dtype=np.int16).tobytes()
            num_chunks = int(math.ceil(len(raw_audio) / bytes_per_chunk))

            if self._total_samples == 0:
                _LOGGER.debug("Time to first audio chunk (since first text chunk): %s seconds; first audio chunk length: %s seconds", time.perf_counter() - self._start_time, audio.shape[0] / SAMPLE_RATE)
            self._total_samples += audio.shape[0]

            # Split into chunks
            for i in range(num_chunks):
                offset = i * bytes_per_chunk
                chunk = raw_audio[offset : offset + bytes_per_chunk]
                await self.write_event(
                    AudioChunk(
                        audio=chunk,
                        rate=SAMPLE_RATE,
                        width=width,
                        channels=1,
                    ).event(),
                )

        if send_stop:
            await self.write_event(AudioStop().event())

        return True
