"""Camelot key notation.

The Camelot wheel numbers the 12 pitch classes like a clock, moving up by
fifths clockwise. Suffix A = minor key, B = major key; keys sharing a number
are relative keys (8A = A minor, 8B = C major). Minor and major keys are
numbered on different tables (the minor side starts at Ab=1, the major side
at B=1), so a major key's number is 3 ahead of its parallel minor's.

This is the standard wheel used by DJ software (rekordbox, Engine, etc.).
If your software numbers keys differently, adjust the tables below —
the compatibility logic in this module is rotation-invariant, so only the
displayed numbers change.
"""

# Pitch class (0=C .. 11=B) -> Camelot wheel number (1..12), per mode.
# The wheel numbers minor keys (A side) and major keys (B side) differently:
# same-number pairs are relative keys (8A = A minor, 8B = C major). Verified
# against Mixed In Key's chart and dj.studio (2026-12-20).
_CAMELOT_NUMBER_MINOR = {
    8: 1,   # Ab / G#
    3: 2,   # Eb / D#
    10: 3,  # Bb / A#
    5: 4,   # F
    0: 5,   # C
    7: 6,   # G
    2: 7,   # D
    9: 8,   # A
    4: 9,   # E
    11: 10, # B
    6: 11,  # F# / Gb
    1: 12,  # Db / C#
}
_CAMELOT_NUMBER_MAJOR = {
    11: 1,  # B
    6: 2,   # F# / Gb
    1: 3,   # Db / C#
    8: 4,   # Ab / G#
    3: 5,   # Eb / D#
    10: 6,  # Bb / A#
    5: 7,   # F
    0: 8,   # C
    7: 9,   # G
    2: 10,  # D
    9: 11,  # A
    4: 12,  # E
}

# pitch class -> note name (flat side for black keys)
_PITCH_CLASS_NAMES = {
    0: "C", 1: "Db", 2: "D", 3: "Eb", 4: "E", 5: "F",
    6: "F#", 7: "G", 8: "Ab", 9: "A", 10: "Bb", 11: "B",
}


def pitch_class_name(pitch_class: int) -> str:
    return _PITCH_CLASS_NAMES[pitch_class % 12]


def camelot_label(pitch_class: int, mode: str) -> str:
    """mode: 'minor' or 'major' -> e.g. '8A' for A minor."""
    table = _CAMELOT_NUMBER_MINOR if mode == "minor" else _CAMELOT_NUMBER_MAJOR
    number = table[pitch_class % 12]
    letter = "A" if mode == "minor" else "B"
    return f"{number}{letter}"


_NAME_TO_PITCH_CLASS = {name: pc for pc, name in _PITCH_CLASS_NAMES.items()}


def camelot_for_key_name(key_name: str) -> str | None:
    """'A major' -> '11B'; None if the name/mode can't be parsed.

    Lets a cached analysis re-derive its Camelot label with the current
    numbering instead of trusting a possibly stale cached string.
    """
    name, _, mode = key_name.rpartition(" ")
    pitch_class = _NAME_TO_PITCH_CLASS.get(name)
    if pitch_class is None or mode not in ("minor", "major"):
        return None
    return camelot_label(pitch_class, mode)


def parse_camelot(label: str) -> tuple[int, str]:
    """'8A' -> (8, 'A'). Raises ValueError on bad input."""
    number_part, letter = label[:-1], label[-1].upper()
    if letter not in ("A", "B"):
        raise ValueError(f"bad Camelot label: {label!r}")
    return int(number_part), letter


def _wheel_distance(n1: int, n2: int) -> int:
    """Distance on the 12-position wheel (1..12), with wraparound."""
    a, b = (n1 - 1) % 12, (n2 - 1) % 12
    d = abs(a - b)
    return min(d, 12 - d)


def compatibility(a: str, b: str) -> str:
    """Harmonic compatibility between two Camelot labels.

    Returns one of:
      'perfect'  — same number: relative major/minor pair (e.g. 8A/8B)
      'adjacent' — one step around the wheel (fifth apart)
      'mode'     — same letter (A->A), any distance: both minor, usually ok
      'clash'    — everything else
    """
    n1, l1 = parse_camelot(a)
    n2, l2 = parse_camelot(b)
    if n1 == n2:
        return "perfect"
    if _wheel_distance(n1, n2) == 1:
        return "adjacent"
    if l1 == l2:
        return "mode"
    return "clash"