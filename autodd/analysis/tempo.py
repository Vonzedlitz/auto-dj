"""Beat tracking: BPM and beat grid via librosa."""

from dataclasses import dataclass

import numpy as np
import librosa


@dataclass
class TempoInfo:
    bpm: float
    beat_times: np.ndarray  # seconds, from librosa's beat tracker


def analyze_tempo(y: np.ndarray, sr: int) -> TempoInfo:
    """y: mono float audio. Returns BPM estimate and beat positions in seconds."""
    if y.size == 0:
        return TempoInfo(bpm=0.0, beat_times=np.array([]))

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)

    # librosa >= 0.10 may return tempo as an array (per-frame estimates)
    if np.ndim(tempo) > 0:
        if tempo.size == 0:
            bpm = 0.0
        else:
            bpm = float(np.median(tempo))
    else:
        bpm = float(tempo)

    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)

    # Sanity check against median inter-beat interval. Octave errors (half or
    # double the true tempo) are the classic failure mode; if the beat grid
    # disagrees with librosa's scalar by ~2x, trust the grid.
    if beat_times.size >= 4:
        intervals = np.diff(beat_times)
        intervals = intervals[intervals > 0]
        if intervals.size:
            grid_bpm = 60.0 / float(np.median(intervals))
            if bpm > 0:
                ratio = grid_bpm / bpm
                if 1.8 < ratio < 2.2 or 0.45 < ratio < 0.55:
                    bpm = grid_bpm

    return TempoInfo(bpm=bpm, beat_times=beat_times)