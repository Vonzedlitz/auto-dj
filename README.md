# auto-dj

Generate continuous DJ mixes from a folder of tracks. Point it at your music,
it finds the beat and key of every track, orders them harmonically, tempo-matches
everything to one BPM, and renders a single mixed audio file with beat-aligned
crossfades.

## Status

v0 — CLI. Analysis, ordering, and rendering all work end-to-end on electronic
music (steady 4/4). GUI comes later.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and system `ffmpeg` + `rubberband`.

```sh
cd ~/projects/auto-dj
uv sync                      # creates .venv with Python 3.12
uv run autodd --help
```

## Usage

```sh
# analyse a folder: prints BPM, key, Camelot, confidence, duration
uv run autodd scan ~/Music/tracks

# preview the computed mix order (no rendering)
uv run autodd arrange ~/Music/tracks

# render one continuous mix
uv run autodd mix ~/Music/tracks -o mix.mp3
uv run autodd mix ~/Music/tracks -o mix.wav --target-bpm 126 --crossfade-beats 32

# snap doubtful BPMs (outliers vs the library median) toward ~140
uv run autodd mix ~/Music/tracks -o mix.wav --bpm-anchor 140
```

Analysis results are cached in `.autodd-cache.json` next to your tracks (keyed
by file size + mtime), so re-runs are instant. Use `--no-cache` to force re-analysis.

## How it works

| Stage | Tool | Notes |
|---|---|---|
| Beat/BPM | `librosa.beat.beat_track` | with an octave-error sanity check against the median inter-beat interval |
| Key | CQT chroma + Krumhansl-Schmuckler profiles | mapped to Camelot notation (`autodd/camelot.py`) |
| Ordering | greedy nearest-neighbour | harmonic compatibility dominates; BPM continuity breaks ties |
| Tempo matching | `rubberband` (R3 engine) | time-stretch only, no pitch shift |
| Crossfade | numpy, equal-power + bass swap | beat-phase-locked: each transition's fade starts on a downbeat of the outgoing track, and the incoming track is shifted so its first beat lands on it — kicks stay locked through the transition. The low band (<200 Hz) swaps over 8 beats so only one bassline plays at a time; mids/highs crossfade equal-power over the full `crossfade_beats` window. |

Camelot compatibility: same number = perfect (relative major/minor swap also
counts), ±1 around the wheel = adjacent, same letter = mode mix, else clash.

## Roadmap

- v1: outro-aware transitions (enter/exit points from energy curves), stem-based
  transitions via `demucs` (swap drums/bass instead of EQ crossfade)
- v1: energy-curve ordering (build/drop structure across the set)
- GUI (PySide6 or Textual): track list, drag-to-reorder, per-transition override
- library mode: persistent analysed database, regenerate mixes over time

## Test fixtures

```sh
uv run python tests/make_fixtures.py   # writes tests/fixtures/*.wav (32-bar loops)
uv run autodd scan tests/fixtures
uv run autodd mix tests/fixtures -o /tmp/test-mix.wav
```