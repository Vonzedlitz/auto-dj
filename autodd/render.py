"""Render the final mix: decode -> tempo-match (rubberband) -> crossfade -> write.

Pipeline per track:
  1. ffmpeg decodes any format to a float32 WAV at the render sample rate.
  2. rubberband (R3 engine) time-stretches it to the target BPM (no pitch shift).
  3. numpy assembles the mix: beat-phase-locked equal-power crossfades with a
     bass swap on the low band, each fade starting on a downbeat of the
     outgoing track.

Transitions are outro-aware when the outgoing track's structure is known
(detected by analysis, or set via --set-section / .autodd-overrides.json):
the fade window spans the track's real outro, the incoming track starts at
its entry cue (default: its head) and builds through the outgoing track's
end phase, and the outgoing track plays out to its audible end instead of
being truncated. Without structure info the renderer falls back to the
fixed crossfade-beats convention anchored at the outgoing track's audible
end.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

from .analysis.track import Analysis

DEFAULT_SR = 44100

# Bass swap during transitions: the low band (< this Hz) is handed from the
# outgoing to the incoming track over BASS_SWAP_BEATS beats, so only one
# bassline ever plays at full level through a transition.
BASS_CROSSOVER_HZ = 200.0
BASS_SWAP_BEATS = 8  # 2 bars

# output extension -> ffmpeg encode args (None = write WAV directly)
_ENCODE = {
    ".wav": None,
    ".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
    ".flac": ["-c:a", "flac"],
    ".ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    ".opus": ["-c:a", "libopus", "-b:a", "320k"],
}


def _decode_to_wav(src: Path, dst: Path, sr: int) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-ac", "2", "-ar", str(sr), "-c:a", "pcm_f32le", str(dst)],
        check=True,
    )


def _stretch_with_rubberband(src: Path, dst: Path, tempo_ratio: float) -> None:
    """tempo_ratio = target_bpm / source_bpm. R3 engine, tempo only (no pitch)."""
    # rubberband prints "Using time ratio ..." to stderr even with -q; capture
    # it and only surface if the process actually fails.
    proc = subprocess.run(
        ["rubberband", "-q", "-3", "-T", f"{tempo_ratio:.6f}",
         str(src), str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rubberband failed on {src.name}: {proc.stderr.strip()}")


def _crossover(x: np.ndarray, sr: int, fc: float) -> tuple[np.ndarray, np.ndarray]:
    """Split into low (< fc) and high (>= fc) bands, 4th-order Butterworth.

    Zero-phase (filtfilt) so the split does not shift beat phase.
    """
    b, a = butter(4, fc / (sr / 2.0), btype="low")
    low = filtfilt(b, a, x, axis=-1)
    return low, x - low


def _transition(a: np.ndarray, b: np.ndarray, sr: int, swap_samples: int) -> np.ndarray:
    """Crossfade outgoing `a` into incoming `b`, both (channels, samples).

    Mids/highs crossfade equal-power over the whole window. The low band gets
    a faster bass swap over the first `swap_samples` samples: a's bass leaves
    while b's bass enters, so only one bassline plays at a time.
    """
    n = a.shape[-1]
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    fade_out = np.cos(0.5 * np.pi * x)  # equal power: cos^2 + sin^2 = 1
    fade_in = np.sin(0.5 * np.pi * x)

    s = min(max(0, swap_samples), n)
    if s >= 64 and n >= 4096:  # crossover needs a window worth filtering
        ramp = np.linspace(1.0, 0.0, s)
        low_a, high_a = _crossover(a, sr, BASS_CROSSOVER_HZ)
        low_b, high_b = _crossover(b, sr, BASS_CROSSOVER_HZ)
        env_a = np.concatenate([ramp, np.zeros(n - s)])
        env_b = 1.0 - env_a
        return low_a * env_a + low_b * env_b + high_a * fade_out + high_b * fade_in
    return a * fade_out + b * fade_in


def _load_stereo(path: Path, sr: int) -> np.ndarray:
    """Load as (channels, samples) float32, always 2 channels."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    # sf.read(always_2d=True) gives (frames, channels); normalize to (channels, frames)
    data = data.T
    if file_sr != sr:
        raise RuntimeError(f"{path}: expected {sr} Hz, got {file_sr} Hz")
    if data.shape[0] == 1:  # mono -> stereo
        data = np.repeat(data, 2, axis=0)
    return np.ascontiguousarray(data)


def _fade_start_seconds(beats: np.ndarray, audible_end: float,
                        overlap_sec: float, bpm: float) -> float:
    """Fade-start position on the outgoing track's own (render) timeline.

    Anchored at the track's audible end minus the transition window, snapped
    to the last downbeat at or before that point when the beat grid is
    trustworthy there (downbeats = every 4th beat from the first detected
    beat, assuming 4/4). If the grid stops well before the end of the track
    (stale grid), the plain time position is used so the track isn't
    truncated mid-way.
    """
    fallback = max(0.0, audible_end - overlap_sec)
    if beats.size == 0 or bpm <= 0:
        return fallback
    grid = beats[::4] if beats.size >= 8 else beats
    valid = grid[grid <= fallback + 1e-9]
    if valid.size:
        beat_period = 60.0 / bpm
        if float(valid[-1]) >= fallback - 4 * beat_period:
            return float(valid[-1])
    return fallback


def render_mix(
    analyses: list[Analysis],
    out_path: Path,
    target_bpm: float | None = None,
    crossfade_beats: int = 32,
    sr: int = DEFAULT_SR,
) -> Path:
    """Render the ordered tracks into one continuous mix. Returns out_path."""
    if len(analyses) < 2:
        raise ValueError("need at least 2 tracks to mix")
    if crossfade_beats < 1:
        raise ValueError("crossfade_beats must be >= 1")

    bpms = [a.bpm for a in analyses if a.bpm > 0]
    if target_bpm is None:
        target_bpm = float(np.median(bpms)) if bpms else 120.0
    if target_bpm <= 0:
        raise ValueError("target_bpm must be positive")

    with tempfile.TemporaryDirectory(prefix="autodd-") as tmpdir:
        tmp = Path(tmpdir)

        # 1+2. decode and tempo-match every track
        stretched: list[np.ndarray] = []
        for i, a in enumerate(analyses):
            raw = tmp / f"{i:03d}_raw.wav"
            _decode_to_wav(a.path, raw, sr)

            # rubberband -T X means "tempo X times faster" -> duration / X.
            tempo_ratio = target_bpm / a.bpm if a.bpm > 0 else 1.0
            if abs(tempo_ratio - 1.0) < 0.003:
                final = tmp / f"{i:03d}_final.wav"
                raw.rename(final)
            else:
                final = tmp / f"{i:03d}_final.wav"
                _stretch_with_rubberband(raw, final, tempo_ratio)

            stretched.append(_load_stereo(final, sr))

        # 3. assemble with beat-phase-locked crossfades
        swap_samples = int(round(BASS_SWAP_BEATS * 60.0 / target_bpm * sr))
        out = stretched[0]
        for i, cur in enumerate(stretched[1:], start=1):
            prev = analyses[i - 1]
            nxt = analyses[i]

            # Outgoing track length in the render timeline, from the actual
            # stretched audio (more robust than duration * scale).
            prev_samples = stretched[i - 1].shape[-1]
            duration = prev_samples / sr if sr else 0.0

            # Beat grid of the outgoing track, rescaled into the render timeline
            # (stretching by target/original compresses time by that factor).
            scale = (prev.bpm / target_bpm) if prev.bpm > 0 else 1.0
            beats = prev.beat_times_arr * scale

            # The outgoing track's audible end: trim a near-silent tail so dead
            # air never lands inside the next transition.
            tail_silence_sec = prev.tail_silence_beats * 60.0 / target_bpm
            audible_end = min(duration, max(0.0, duration - tail_silence_sec))

            # Transition window: the outgoing track's declared/detected outro
            # when known — the incoming track builds through the outgoing
            # track's end phase (Mixxx-style); otherwise the fixed
            # crossfade-beats convention anchored at the audible end.
            if prev.outro_beats > 0:
                overlap_sec = prev.outro_beats * 60.0 / target_bpm
            else:
                overlap_sec = crossfade_beats * 60.0 / target_bpm

            n_ov = min(int(round(overlap_sec * sr)), out.shape[-1], cur.shape[-1])
            if n_ov <= 0:
                out = np.concatenate([out, cur], axis=-1)
                continue

            # Start the fade on the last downbeat of the outgoing track that
            # still leaves room for the full transition before its audible end.
            t_cf = _fade_start_seconds(beats, audible_end, overlap_sec, prev.bpm)

            # The outgoing track lives at the END of the accumulated mix; its
            # local timeline starts at mix_offset. The cut/fade point computed
            # above is local to the track, so shift it into mix time.
            mix_offset = out.shape[-1] - prev_samples
            cut = mix_offset + int(round((t_cf + overlap_sec) * sr))
            cut = max(n_ov, min(cut, out.shape[-1]))
            out = out[:, :cut]

            # Phase-lock the incoming track: shift it so its entry point lands
            # exactly on the outgoing track's fade-start downbeat. The entry
            # point is the track's cue (entry_beats, counted in its own grid)
            # when set, else its first detected beat. Both grids then run at
            # the target tempo with the entry beat coincident, so the kicks
            # stay locked through the whole transition.
            head_start = 0
            if nxt.entry_beats > 0 and nxt.beat_times:
                idx = min(nxt.entry_beats, len(nxt.beat_times) - 1)
                t_entry = nxt.beat_times[idx] * (nxt.bpm / target_bpm) if nxt.bpm > 0 else 0.0
                head_start = int(round(t_entry * sr))
            elif nxt.beat_times and nxt.bpm > 0:
                t_first = nxt.beat_times[0] * (nxt.bpm / target_bpm)
                head_start = int(round(t_first * sr))
            head_start = max(0, min(head_start, cur.shape[-1] - n_ov))

            mixed = _transition(out[:, -n_ov:], cur[:, head_start : head_start + n_ov],
                                sr, swap_samples)
            out = np.concatenate([out[:, :-n_ov], mixed,
                                  cur[:, head_start + n_ov:]], axis=-1)

        # Peak safety: scale down only if the mix would clip.
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 1.0:
            out = out / peak

        # 4. write
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if suffix not in _ENCODE:
            raise ValueError(f"unsupported output format: {suffix}")

        data = np.asfortranarray(out.T)  # soundfile wants (samples, channels)
        if _ENCODE[suffix] is None:
            sf.write(str(out_path), data, sr, subtype="PCM_24")
        else:
            with tempfile.TemporaryDirectory(prefix="autodd-out-") as tmpdir2:
                intermediate = Path(tmpdir2) / "mix.wav"
                sf.write(str(intermediate), data, sr, subtype="PCM_24")
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(intermediate),
                     *_ENCODE[suffix], str(out_path)],
                    check=True,
                )

    return out_path