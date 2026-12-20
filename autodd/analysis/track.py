"""Combine per-track analysis into one result, with an on-disk JSON cache."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import librosa

from .tempo import analyze_tempo
from .key import analyze_key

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

    @property
    def beat_times_arr(self) -> np.ndarray:
        return np.asarray(self.beat_times)


def _find_audio_files(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def analyze_track(path: Path, sr: int = 22050) -> Analysis:
    """Load a track once and run tempo + key analysis on the same audio."""
    y, sr = librosa.load(str(path), sr=sr, mono=True)
    duration = float(len(y)) / sr if sr else 0.0

    tempo = analyze_tempo(y, sr)
    key = analyze_key(y, sr)

    return Analysis(
        path=path,
        duration=duration,
        bpm=tempo.bpm,
        beat_times=[round(float(t), 3) for t in tempo.beat_times],
        key_name=key.key_name,
        camelot=key.camelot,
        key_confidence=key.confidence,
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
            camelot=entry["camelot"],
            key_confidence=entry["key_confidence"],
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