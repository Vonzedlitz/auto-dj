"""Track structure detection: intro, outro, and quiet head/tail regions.

DJ-oriented electronic tracks are built in regular phrases (typically 4/8/16
bars) with quieter intro and outro sections. We detect them from the per-bar
energy envelope: overall RMS and low-band (<200 Hz, where the kick/bassline
lives) RMS, each compared against the track's own "body" level (the median
over the middle of the track).

The detection assumes what DJ editing assumes: a low-energy region at the
EDGE of a track is its intro or outro. Mid-track sections (breakdowns,
"middle 8s") are deliberately not labelled here — that needs section
clustering and is v2 material.

Boundaries land on bar edges of the detected beat grid, so detections are
phrase-aligned by construction. Everything is expressed in beats
(32 beats = 8 bars), which is what the renderer and --set-section use.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt

# A bar counts as "quiet" when its energy is below this fraction of the
# track's body level, in either feature (~ -6 dB / -8 dB drops).
QUIET_OVERALL = 0.5
QUIET_LOWBAND = 0.4

# Near-digital silence, absolute floor (~ -66 dBFS).
SILENCE_FLOOR = 5e-4

# Low band for the "is the bassline/kick here?" feature.
LOW_CROSSOVER_HZ = 200.0

# Don't report edge regions shorter than this (a 1-bar fade-in is not an intro).
MIN_SECTION_BARS = 2

BEATS_PER_BAR = 4


@dataclass
class Structure:
    intro_beats: int = 0         # low-energy intro at the start, in beats
    outro_beats: int = 0         # low-energy outro at the end, in beats
    head_silence_beats: int = 0  # near-silent head, trimmed by the renderer
    tail_silence_beats: int = 0  # near-silent tail, trimmed by the renderer


def analyze_structure(y: np.ndarray, sr: int, beat_times) -> Structure:
    """Detect intro/outro/silence regions from the per-bar energy envelope.

    y: mono float audio; beat_times: the track's beat grid (seconds).
    Returns zeros when there is not enough grid to work with.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0 or len(beat_times) < 2 * BEATS_PER_BAR:
        return Structure()

    bars = _bar_windows(y, sr, beat_times)
    if len(bars) < 4:
        return Structure()

    # Per-bar overall RMS and low-band (<200 Hz) RMS.
    overall = np.array([_rms(y[s:e]) for s, e in bars])
    low = _lowband_rms(y, sr, bars)

    # Body level = median over the middle half of the track.
    lo = len(bars) // 4
    hi = max(lo + 1, (3 * len(bars)) // 4)
    body_overall = float(np.median(overall[lo:hi]))
    body_low = float(np.median(low[lo:hi]))
    if body_overall <= 0 and body_low <= 0:
        return Structure()

    quiet = (overall < body_overall * QUIET_OVERALL) | (low < body_low * QUIET_LOWBAND)
    silent = overall < SILENCE_FLOOR

    intro_bars = _edge_run(quiet, from_start=True)
    outro_bars = _edge_run(quiet, from_start=False)
    head_sil = _edge_run(silent, from_start=True)
    tail_sil = _edge_run(silent, from_start=False)

    def to_beats(bars_: int) -> int:
        return bars_ * BEATS_PER_BAR if bars_ >= MIN_SECTION_BARS else 0

    return Structure(
        intro_beats=to_beats(intro_bars),
        outro_beats=to_beats(outro_bars),
        head_silence_beats=to_beats(head_sil),
        tail_silence_beats=to_beats(tail_sil),
    )


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def _bar_windows(y: np.ndarray, sr: int, beat_times) -> list[tuple[int, int]]:
    """Sample ranges of each bar, from the beat grid (4 beats per bar).

    The last window covers whatever audio remains after the final grid beat
    (release tails, outros the grid stopped tracking).
    """
    n = len(y)
    nb = len(beat_times)
    windows: list[tuple[int, int]] = []
    k = 0
    while k < nb:
        s = int(round(float(beat_times[k]) * sr))
        s = min(max(s, 0), n - 1)
        e = int(round(float(beat_times[k + BEATS_PER_BAR]) * sr)) if k + BEATS_PER_BAR < nb else n
        e = min(max(e, s + 1), n)
        windows.append((s, e))
        k += BEATS_PER_BAR
    if windows and windows[-1][1] < n:
        windows.append((windows[-1][1], n))
    return windows


def _lowband_rms(y: np.ndarray, sr: int, bars: list[tuple[int, int]]) -> np.ndarray:
    """Per-bar RMS of the low band (< LOW_CROSSOVER_HZ), zero-phase filtered."""
    if y.size < 64 or sr / 2.0 <= LOW_CROSSOVER_HZ:
        return np.zeros(len(bars))
    b, a = butter(4, LOW_CROSSOVER_HZ / (sr / 2.0), btype="low")
    low = filtfilt(b, a, y)
    return np.array([_rms(low[s:e]) for s, e in bars])


def _edge_run(mask: np.ndarray, from_start: bool) -> int:
    """Length of the leading (or trailing) run of True bars.

    Tolerates isolated False blips inside the run (a bar that flickers loud
    mid-intro shouldn't truncate the detection); the run ends at the first
    False that is followed by at least MIN_SECTION_BARS consecutive False
    bars (i.e. the body has properly started).
    """
    n = len(mask)
    if n == 0:
        return 0
    m = mask if from_start else mask[::-1]
    if not m[0]:
        return 0
    run = 0
    i = 0
    while i < n:
        if m[i]:
            run += 1
            i += 1
            continue
        after = m[i + 1 : i + 1 + MIN_SECTION_BARS]
        if not after.any():
            return run  # body starts here
        i += 1  # isolated blip inside the quiet region — skip it
    return run  # whole track quiet