"""Key detection: CQT chroma + Krumhansl-Schmuckler template correlation.

For each track we average the chromagram over time into a 12-bin pitch-class
profile, then correlate it against the classic Krumhansl-Schmuckler key
profiles for all 24 major/minor keys. Works well on electronic music with
clear harmonic content; ambiguous on atonal/percussive-only material.
"""

from dataclasses import dataclass

import numpy as np
import librosa

from ..camelot import camelot_label, pitch_class_name

# Krumhansl-Schmuckler key profiles, indexed by pitch class relative to tonic.
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                     2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                     2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class KeyInfo:
    pitch_class: int      # 0=C .. 11=B
    mode: str             # 'minor' or 'major'
    key_name: str         # e.g. 'A minor'
    camelot: str          # e.g. '8A'
    confidence: float     # best correlation minus runner-up, 0..~1


def analyze_key(y: np.ndarray, sr: int) -> KeyInfo:
    """y: mono float audio. Returns the best-fit key."""
    if y.size == 0:
        return KeyInfo(0, "minor", "unknown", "??", 0.0)

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
    profile = chroma.mean(axis=1)

    total = profile.sum()
    if total <= 1e-9:
        return KeyInfo(0, "minor", "unknown", "??", 0.0)
    profile = profile / total

    scores = []
    for root in range(12):
        for mode, template in (("minor", KS_MINOR), ("major", KS_MAJOR)):
            # expected[pitch_class] = template[(pitch_class - root) % 12]
            expected = np.roll(template, root)
            corr = _pearson(profile, expected)
            scores.append((corr, root, mode))

    scores.sort(key=lambda s: s[0], reverse=True)
    best, runner_up = scores[0], scores[1]
    corr, root, mode = best

    # Confidence: how much the winner beats the runner-up, squashed to 0..1.
    # Correlations live in [-1, 1]; a gap of ~0.1 is usually decisive.
    confidence = float(np.clip((corr - runner_up[0]) / 0.2, 0.0, 1.0))

    name = f"{pitch_class_name(root)} {mode}"
    return KeyInfo(
        pitch_class=root,
        mode=mode,
        key_name=name,
        camelot=camelot_label(root, mode),
        confidence=confidence,
    )


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)