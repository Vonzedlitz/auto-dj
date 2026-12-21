"""Track ordering: the musical-decision layer.

v0 heuristic: greedy nearest-neighbour walk. Start from the track closest to
the target BPM, then repeatedly append the remaining track with the best
combined score (harmonic compatibility dominates, BPM continuity breaks ties).

This is deliberately simple and transparent. Later ideas that slot in here:
  - energy-curve ordering (build/drop structure across the set)
  - beam search over the whole ordering instead of greedy
  - user constraints (must-open / must-close, genre blocks)
"""

from dataclasses import dataclass

from .analysis.track import Analysis, set_bpm
from .camelot import compatibility

# Score weights — tunable knobs.
KEY_WEIGHT = 2.0
BPM_WEIGHT = 1.0

_COMPAT_SCORE = {"perfect": 3.0, "adjacent": 2.0, "mode": 1.0, "clash": 0.0}

# A BPM difference beyond this fraction counts as zero score (e.g. 0.15 = 15%).
BPM_TOLERANCE = 0.15


@dataclass
class Transition:
    a: Analysis
    b: Analysis
    compat: str      # 'perfect' | 'adjacent' | 'mode' | 'clash'
    bpm_ratio: float # b.bpm / a.bpm


def _bpm_score(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    dist = abs(a - b) / max(a, b)
    return max(0.0, 1.0 - dist / BPM_TOLERANCE)


def _pair_score(a: Analysis, b: Analysis) -> float:
    compat = compatibility(a.camelot, b.camelot)
    return KEY_WEIGHT * _COMPAT_SCORE[compat] + BPM_WEIGHT * _bpm_score(a.bpm, b.bpm)


def order_tracks(analyses: list[Analysis], target_bpm: float | None = None) -> list[Analysis]:
    """Return the tracks in mix order."""
    if not analyses:
        return []
    if len(analyses) == 1:
        return list(analyses)

    # Start from the track closest to the target BPM (default: median of library).
    if target_bpm is None:
        bpms = sorted(a.bpm for a in analyses if a.bpm > 0)
        target_bpm = bpms[len(bpms) // 2] if bpms else 120.0

    remaining = list(analyses)
    remaining.sort(key=lambda a: abs(a.bpm - target_bpm) if a.bpm > 0 else float("inf"))
    order = [remaining.pop(0)]

    while remaining:
        current = order[-1]
        # Best next track by pair score; ties broken by BPM proximity.
        remaining.sort(
            key=lambda a: (-_pair_score(current, a),
                           abs(a.bpm - current.bpm) if a.bpm > 0 else float("inf"))
        )
        order.append(remaining.pop(0))

    return order


# Tempo variants tried when snapping a doubtful BPM: half/double time and the
# common meter-ratio errors (2:3, 3:4 and their inverses).
_BPM_VARIANTS = (0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0)


def apply_bpm_anchor(
    analyses: list[Analysis],
    anchor: float | None,
    outlier_tolerance: float = BPM_TOLERANCE,
) -> list[tuple[str, float, float]]:
    """Snap doubtful BPMs toward a reference tempo, in place.

    A track's detected BPM is 'doubtful' when it deviates from the library
    median by more than `outlier_tolerance` (relative). Doubtful tracks keep
    whichever tempo variant (half/double time, 2:3, 3:4, ...) is closest to
    `anchor` — but only if that variant is actually closer to the anchor than
    the raw detection, so confident outliers are left alone.

    Returns a list of (track name, old bpm, new bpm) for tracks that were snapped.
    """
    notes: list[tuple[str, float, float]] = []
    bpms = sorted(a.bpm for a in analyses if a.bpm > 0)
    if anchor is None or anchor <= 0 or not bpms:
        return notes

    median = bpms[len(bpms) // 2]
    for a in analyses:
        if a.bpm <= 0:
            continue
        if abs(a.bpm - median) / median <= outlier_tolerance:
            continue  # close enough to the library tempo — no doubt
        best_ratio = min(_BPM_VARIANTS, key=lambda r: abs(a.bpm * r - anchor))
        candidate = a.bpm * best_ratio
        if abs(candidate - anchor) < abs(a.bpm - anchor):
            notes.append((a.path.name, a.bpm, candidate))
            set_bpm(a, candidate)  # rescales the beat grid to the snapped tempo
    return notes


def describe_order(order: list[Analysis]) -> list[Transition]:
    """Describe the transitions between consecutive tracks in an order."""
    transitions = []
    for a, b in zip(order, order[1:]):
        compat = compatibility(a.camelot, b.camelot)
        ratio = (b.bpm / a.bpm) if a.bpm > 0 else 1.0
        transitions.append(Transition(a=a, b=b, compat=compat, bpm_ratio=ratio))
    return transitions