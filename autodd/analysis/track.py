"""Combine per-track analysis into one result, with an on-disk JSON cache."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import librosa

from ..camelot import camelot_for_key_name
from .tempo import analyze_tempo
from .key import analyze_key
from .structure import analyze_structure

AUDIO_EXTENSIONS = {".mp3", ".flac", ".wav", ".ogg", ".m4a", ".aac", ".aiff", ".aif"}


@dataclass
class Analysis:
    path: Path
    duration: float          # seconds
    bpm: float
    beat_times: list[float]  # seconds (rounded, cache-friendly)
    key_name: str            # e.g. 'A minor'
    camelot: str             # e.g. '8A'
    key_confidence: float
    intro_beats: int = 0         # low-energy intro at the start, in beats
    outro_beats: int = 0         # low-energy outro at the end, in beats
    head_silence_beats: int = 0  # near-silent head, in beats
    tail_silence_beats: int = 0  # near-silent tail, in beats
    entry_beats: int = 0         # cue: where this track starts when mixed
                                  # INTO another (beats of its own grid;
                                  # 0 = enter at its head)

    @property
    def beat_times_arr(self) -> np.ndarray:
        return np.asarray(self.beat_times)


def _find_audio_files(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def set_bpm(a: Analysis, new_bpm: float) -> None:
    """Override a track's BPM in place, rescaling grid + sections to match.

    The grid from analysis is metrically consistent at the detected tempo;
    when we declare a different tempo (override or anchor snap), the beat
    times must be rescaled by detected/declared or the grid drifts against
    the audio the renderer produces. Section lengths are in beats of the
    track's tempo, so they rescale the other way to keep describing the
    same physical regions.
    """
    old = a.bpm
    if old > 0 and new_bpm > 0 and abs(new_bpm - old) > 1e-9:
        f_times = old / new_bpm   # seconds between beats shrink
        f_beats = new_bpm / old   # beat counts grow
        a.beat_times = [round(t * f_times, 3) for t in a.beat_times]
        a.intro_beats = round(a.intro_beats * f_beats)
        a.outro_beats = round(a.outro_beats * f_beats)
        a.head_silence_beats = round(a.head_silence_beats * f_beats)
        a.tail_silence_beats = round(a.tail_silence_beats * f_beats)
        a.entry_beats = round(a.entry_beats * f_beats)
    a.bpm = new_bpm


def analyze_track(path: Path, sr: int = 22050) -> Analysis:
    """Load a track once and run tempo + key + structure analysis on it."""
    y, sr = librosa.load(str(path), sr=sr, mono=True)
    duration = float(len(y)) / sr if sr else 0.0

    tempo = analyze_tempo(y, sr)
    key = analyze_key(y, sr)
    structure = analyze_structure(y, sr, tempo.beat_times)

    return Analysis(
        path=path,
        duration=duration,
        bpm=tempo.bpm,
        beat_times=[round(float(t), 3) for t in tempo.beat_times],
        key_name=key.key_name,
        camelot=key.camelot,
        key_confidence=key.confidence,
        intro_beats=structure.intro_beats,
        outro_beats=structure.outro_beats,
        head_silence_beats=structure.head_silence_beats,
        tail_silence_beats=structure.tail_silence_beats,
    )


class Cache:
    """JSON cache keyed by path + size + mtime, so re-scans are instant."""

    def __init__(self, directory: Path):
        self.path = directory / ".autodd-cache.json"
        self._data: dict = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def _fingerprint(self, path: Path) -> str:
        st = path.stat()
        return f"{st.st_size}:{int(st.st_mtime)}"

    def get(self, path: Path) -> Analysis | None:
        entry = self._data.get(str(path))
        if entry is None:
            return None
        if entry.get("fingerprint") != self._fingerprint(path):
            return None
        return Analysis(
            path=path,
            duration=entry["duration"],
            bpm=entry["bpm"],
            beat_times=entry["beat_times"],
            key_name=entry["key_name"],
            # Re-derive the Camelot label with the current numbering so a
            # cache written by older code can't serve stale labels; fall back
            # to the cached string only if the key name doesn't parse.
            camelot=camelot_for_key_name(entry["key_name"]) or entry.get("camelot", "??"),
            key_confidence=entry["key_confidence"],
            intro_beats=entry.get("intro_beats", 0),
            outro_beats=entry.get("outro_beats", 0),
            head_silence_beats=entry.get("head_silence_beats", 0),
            tail_silence_beats=entry.get("tail_silence_beats", 0),
            entry_beats=entry.get("entry_beats", 0),
        )

    def put(self, analysis: Analysis) -> None:
        self._data[str(analysis.path)] = {
            "fingerprint": self._fingerprint(analysis.path),
            "duration": analysis.duration,
            "bpm": analysis.bpm,
            "beat_times": analysis.beat_times,
            "key_name": analysis.key_name,
            "camelot": analysis.camelot,
            "key_confidence": analysis.key_confidence,
            "intro_beats": analysis.intro_beats,
            "outro_beats": analysis.outro_beats,
            "head_silence_beats": analysis.head_silence_beats,
            "tail_silence_beats": analysis.tail_silence_beats,
            "entry_beats": analysis.entry_beats,
        }

    def save(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=1))


def analyze_library(directory: Path, use_cache: bool = True) -> list[Analysis]:
    """Analyze every audio file in a directory, using the cache when possible."""
    cache = Cache(directory) if use_cache else None
    results: list[Analysis] = []

    for path in _find_audio_files(directory):
        if cache is not None:
            cached = cache.get(path)
            if cached is not None:
                results.append(cached)
                continue
        try:
            analysis = analyze_track(path)
        except Exception as exc:  # noqa: BLE001 — report, don't crash the scan
            print(f"  ! skipped {path.name}: {exc}")
            continue
        results.append(analysis)
        if cache is not None:
            cache.put(analysis)

    if cache is not None:
        cache.save()
    return results