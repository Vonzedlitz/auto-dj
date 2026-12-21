"""Persistent per-track overrides: .autodd-overrides.json next to the tracks.

The tempo/structure truth about a library often lives in the listener's head
(Mixxx ships manual intro/outro markers for the same reason). This sidecar
stores it once so every future run uses it:

  { "<file name>": {"bpm": 150, "intro": 128, "outro": 0, "entry": 0}, ... }

Keyed by file name (basename), hand-editable, and applied before the
--set-bpm/--set-section flags (flags win for the run they're passed on).
Section values are in beats of the track's declared BPM. Renaming a track
file orphans its entry; deleting it is the clean way to undo.
"""

import json
from pathlib import Path

from .analysis import set_bpm

OVERRIDES_FILENAME = ".autodd-overrides.json"

# Friendly spec key -> Analysis attribute
SECTION_KEYS = {
    "intro": "intro_beats",
    "outro": "outro_beats",
    "entry": "entry_beats",
    "head_silence": "head_silence_beats",
    "tail_silence": "tail_silence_beats",
}


def load(path: Path) -> dict:
    """Read the sidecar; missing/corrupt files yield an empty store."""
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def apply(analyses: list, store: dict) -> int:
    """Apply saved overrides in place; returns how many tracks were touched.

    BPM is applied first (it rescales the beat grid and any detected section
    lengths via set_bpm), then section values as absolute declarations in
    the track's declared-BPM units.
    """
    by_name = {a.path.name: a for a in analyses}
    touched = 0
    for name, entry in store.items():
        a = by_name.get(name)
        if a is None or not isinstance(entry, dict):
            continue
        bpm = entry.get("bpm")
        if isinstance(bpm, (int, float)) and not isinstance(bpm, bool) and bpm > 0:
            set_bpm(a, float(bpm))
        for key, attr in SECTION_KEYS.items():
            val = entry.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                setattr(a, attr, val)
        touched += 1
    return touched


def merge_save(path: Path, store: dict, updates: dict) -> dict:
    """Merge flag-derived updates into the sidecar (in memory and on disk)."""
    for name, entry in updates.items():
        store.setdefault(name, {}).update(entry)
    path.write_text(json.dumps(store, indent=1, sort_keys=True) + "\n")
    return store