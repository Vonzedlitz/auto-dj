"""Camelot key notation.

The Camelot wheel numbers the 12 pitch classes like a clock, moving up by
fifths clockwise: 1=Ab, 2=Eb, 3=Bb, 4=F, 5=C, 6=G, 7=D, 8=A, 9=E, 10=B,
11=F#, 12=Db. Suffix A = minor key, B = major key; keys sharing a number are
relative keys (8A = A minor, 8B = A major).

This is the standard wheel used by DJ software (rekordbox, Engine, etc.).
If your software numbers keys differently, adjust _CAMELOT_NUMBER below —
the compatibility logic in this module is rotation-invariant, so only the
displayed numbers change.
"""

# pitch class (0=C .. 11=B) -> Camelot wheel number (1..12)
_CAMELOT_NUMBER = {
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

# pitch class -> note name (flat side for black keys)
_PITCH_CLASS_NAMES = {
    0: "C", 1: "Db", 2: "D", 3: "Eb", 4: "E", 5: "F",
    6: "F#", 7: "G", 8: "Ab", 9: "A", 10: "Bb", 11: "B",
}


def pitch_class_name(pitch_class: int) -> str:
    return _PITCH_CLASS_NAMES[pitch_class % 12]


def camelot_label(pitch_class: int, mode: str) -> str:
    """mode: 'minor' or 'major' -> e.g. '8A' for A minor."""
    number = _CAMELOT_NUMBER[pitch_class % 12]
    letter = "A" if mode == "minor" else "B"
    return f"{number}{letter}"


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
      'perfect'  — same number (same key, or relative major/minor swap)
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