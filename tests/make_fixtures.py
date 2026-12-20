"""Generate synthetic test tracks for smoke-testing the pipeline.

Creates three 32-bar electronic-style loops with clear keys and tempos:
  fixture_am_124.wav — A minor, 124 BPM
  fixture_em_128.wav — E minor, 128 BPM
  fixture_cm_93.wav  — C minor, 93 BPM (tempo outlier for --bpm-anchor tests)

Run: python tests/make_fixtures.py [outdir]
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100


def kick(t: np.ndarray, decay: float = 28.0) -> np.ndarray:
    """4-on-the-floor kick: pitched sine burst with exponential decay."""
    freq = 55.0 * np.exp(-t * 8.0) + 45.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    return np.sin(phase) * np.exp(-t * decay)


def tone(freq: float, t: np.ndarray, amp: float = 0.2) -> np.ndarray:
    return amp * np.sin(2.0 * np.pi * freq * t)


def make_track(bpm: float, root_hz: float, bars: int = 8, beats_per_bar: int = 4) -> np.ndarray:
    """A minimal 4/4 loop: kick on every beat, root-note bass eighths, chord pad."""
    beat = 60.0 / bpm
    n_beats = bars * beats_per_bar
    total = int(n_beats * beat * SR)
    t = np.arange(total) / SR

    out = np.zeros(total)

    # kick on every beat
    kick_len = int(0.25 * SR)
    k = kick(np.arange(kick_len) / SR)
    for b in range(n_beats):
        start = int(b * beat * SR)
        end = min(start + kick_len, total)
        out[start:end] += k[: end - start] * 0.9

    # bass: root note, eighth notes
    eighth = beat / 2.0
    bass_len = int(eighth * 0.9 * SR)
    tb = np.arange(bass_len) / SR
    b_sig = tone(root_hz, tb, amp=0.25) * np.exp(-tb * 6.0)
    for e in range(n_beats * 2):
        start = int(e * eighth * SR)
        end = min(start + bass_len, total)
        out[start:end] += b_sig[: end - start]

    # chord pad: root, minor third, fifth (quiet, sustained)
    minor_third = root_hz * 2.0 ** (3 / 12.0)
    fifth = root_hz * 2.0 ** (7 / 12.0)
    pad = (tone(root_hz, t, 0.06) + tone(minor_third, t, 0.05) + tone(fifth, t, 0.05))
    out += pad

    # gentle fade in/out so clicks don't dominate
    fade = int(0.05 * SR)
    env = np.ones(total)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return (out * env).astype(np.float32)


def main() -> None:
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures")
    outdir.mkdir(parents=True, exist_ok=True)

    # 32 bars each (~60-80s) so a 32-beat crossfade is a realistic 8-bar
    # transition rather than the whole track.
    # A minor: A2 = 110 Hz ; E minor: E2 = 82.41 Hz ; C minor: C3 = 130.81 Hz
    am = make_track(124.0, 110.0, bars=32)
    em = make_track(128.0, 82.41, bars=32)
    cm = make_track(93.0, 130.81, bars=32)

    sf.write(outdir / "fixture_am_124.wav", am, SR)
    sf.write(outdir / "fixture_em_128.wav", em, SR)
    sf.write(outdir / "fixture_cm_93.wav", cm, SR)
    print(f"wrote 3 fixtures to {outdir}/")


if __name__ == "__main__":
    main()