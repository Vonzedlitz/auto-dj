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

from .analysis.track import Analysis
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


def describe_order(order: list[Analysis]) -> list[Transition]:
    """Describe the transitions between consecutive tracks in an order."""
    transitions = []
    for a, b in zip(order, order[1:]):
        compat = compatibility(a.camelot, b.camelot)
        ratio = (b.bpm / a.bpm) if a.bpm > 0 else 1.0
        transitions.append(Transition(a=a, b=b, compat=compat, bpm_ratio=ratio))
    return transitions