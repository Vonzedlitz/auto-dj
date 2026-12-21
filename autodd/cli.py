"""Command-line interface: scan, arrange, mix."""

import argparse
import sys
from pathlib import Path

from . import overrides
from .analysis import analyze_library, set_bpm
from .arrange import apply_bpm_anchor, describe_order, order_tracks
from .render import render_mix


def _print_snaps(notes: list[tuple[str, float, float]]) -> None:
    for name, old, new in notes:
        print(f"  ~ snapped {name}: {old:.1f} -> {new:.1f} bpm")


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def _print_order(order, transitions) -> None:
    print(f"{'#':>3}  {'BPM':>6}  {'KEY':<4}  {'NAME':<10} "
          f"{'INTRO':>5} {'OUTRO':>5} {'ENTRY':>5}  {'DUR':>6}  FILE")
    for i, a in enumerate(order, start=1):
        marker = ""
        if i > 1:
            t = transitions[i - 2]  # transition *into* track i
            marker = f"  [{t.compat}, ratio {t.bpm_ratio:.3f}]"
        intro = str(a.intro_beats) if a.intro_beats else "-"
        outro = str(a.outro_beats) if a.outro_beats else "-"
        entry = str(a.entry_beats) if a.entry_beats else "-"
        print(f" {i:>3}. {a.bpm:>6.1f} bpm  {a.camelot:>4}  "
              f"{a.key_name:<10} {intro:>5} {outro:>5} {entry:>5}  "
              f"{a.duration:>6.1f}s  {a.path.name}{marker}")


def _apply_bpm_overrides(analyses, specs: list[str]) -> tuple[bool, dict]:
    """Apply --set-bpm NAME=BPM overrides in place. (False, {}) on a bad spec.

    NAME is matched case-insensitively as a substring of the file name; every
    match is overridden. A spec that matches nothing or fails to parse is an
    error, so a typo can't silently produce a mix without the override.
    Returns the updates (by file name) for --save.
    """
    updates: dict = {}
    for spec in specs:
        name, sep, bpm_s = spec.partition("=")
        try:
            bpm = float(bpm_s)
        except ValueError:
            bpm = 0.0
        if not sep or bpm <= 0:
            print(f"error: bad --set-bpm spec (want NAME=BPM): {spec!r}",
                  file=sys.stderr)
            return False, updates
        matched = [a for a in analyses if name.lower() in a.path.name.lower()]
        if not matched:
            print(f"error: --set-bpm {name!r} matches no track", file=sys.stderr)
            return False, updates
        for a in matched:
            old = a.bpm
            set_bpm(a, bpm)  # rescales the beat grid to the declared tempo
            print(f"  ~ override {a.path.name}: {old:.1f} -> {bpm:.1f} bpm")
            updates.setdefault(a.path.name, {})["bpm"] = bpm
    return True, updates


def _apply_section_overrides(analyses, specs: list[str]) -> tuple[bool, dict]:
    """Apply --set-section NAME=intro:32,outro:64 overrides in place.

    NAME is matched case-insensitively as a substring of the file name, like
    --set-bpm. Values are in beats of the track's declared BPM (32 beats =
    8 bars); 0 clears a region. A spec that matches nothing or fails to parse
    is an error. Returns the updates (by file name) for --save.
    """
    updates: dict = {}
    for spec in specs:
        name, sep, rest = spec.partition("=")
        if not sep:
            print(f"error: bad --set-section spec (want NAME=intro:N,outro:N): {spec!r}",
                  file=sys.stderr)
            return False, updates
        values: dict[str, int] = {}
        for part in filter(None, (p.strip() for p in rest.split(","))):
            key, ksep, val_s = part.partition(":")
            key = key.strip().lower()
            if key not in overrides.SECTION_KEYS:
                print(f"error: unknown section {key!r} in --set-section "
                      f"(want one of {', '.join(overrides.SECTION_KEYS)})",
                      file=sys.stderr)
                return False, updates
            try:
                val = int(val_s)
            except ValueError:
                val = -1
            if val < 0:
                print(f"error: bad value in --set-section spec: {spec!r}",
                      file=sys.stderr)
                return False, updates
            values[key] = val
        matched = [a for a in analyses if name.lower() in a.path.name.lower()]
        if not matched:
            print(f"error: --set-section {name!r} matches no track", file=sys.stderr)
            return False, updates
        for a in matched:
            old = {k: getattr(a, overrides.SECTION_KEYS[k]) for k in values}
            for key, val in values.items():
                setattr(a, overrides.SECTION_KEYS[key], val)
            changes = ", ".join(f"{k}: {old[k]} -> {v}" for k, v in values.items())
            print(f"  ~ section override {a.path.name}: {changes}")
            updates.setdefault(a.path.name, {}).update(values)
    return True, updates


def _resolve_overrides(analyses, directory: Path, args) -> bool:
    """Apply saved sidecar overrides, then CLI flag overrides; persist on --save.

    Saved overrides (.autodd-overrides.json) are the library's persistent
    truth; --set-bpm/--set-section flags win for the run they're passed on
    and, with --save, are merged into the sidecar.
    """
    sidecar = directory / overrides.OVERRIDES_FILENAME
    store = overrides.load(sidecar)
    if store:
        n = overrides.apply(analyses, store)
        if n:
            print(f"  · {n} track override(s) applied from {overrides.OVERRIDES_FILENAME}")

    ok, bpm_updates = _apply_bpm_overrides(analyses, args.set_bpm)
    if not ok:
        return False
    ok, sec_updates = _apply_section_overrides(analyses, args.set_section)
    if not ok:
        return False

    if args.save:
        merged: dict = {}
        for u in (bpm_updates, sec_updates):
            for name, entry in u.items():
                merged.setdefault(name, {}).update(entry)
        if not merged:
            print("error: --save given but no --set-bpm/--set-section specs to save",
                  file=sys.stderr)
            return False
        overrides.merge_save(sidecar, store, merged)
        print(f"  · saved overrides for {len(merged)} track(s) to "
              f"{overrides.OVERRIDES_FILENAME}")
    return True


def cmd_scan(args) -> int:
    directory = args.directory.resolve()
    if not directory.is_dir():
        print(f"error: not a directory: {directory}", file=sys.stderr)
        return 1

    analyses = analyze_library(directory, use_cache=not args.no_cache)
    if not analyses:
        print("no audio files found", file=sys.stderr)
        return 1
    if not _resolve_overrides(analyses, directory, args):
        return 1

    print(f"{'#':>3}  {'BPM':>6}  {'KEY':<4}  {'NAME':<10} "
          f"{'CONF':>4}  {'INTRO':>5}  {'OUTRO':>5}  {'ENTRY':>5}  {'DUR':>6}  FILE")
    for i, a in enumerate(sorted(analyses, key=lambda x: x.path.name), start=1):
        intro = str(a.intro_beats) if a.intro_beats else "-"
        outro = str(a.outro_beats) if a.outro_beats else "-"
        entry = str(a.entry_beats) if a.entry_beats else "-"
        print(f"{i:>3}  {a.bpm:>6.1f}  {a.camelot:>4}  {a.key_name:<10} "
              f"{a.key_confidence:>4.2f}  {intro:>5}  {outro:>5}  {entry:>5}  "
              f"{_fmt_duration(a.duration):>6}  {a.path.name}")
    return 0


def cmd_arrange(args) -> int:
    directory = args.directory.resolve()
    if not directory.is_dir():
        print(f"error: not a directory: {directory}", file=sys.stderr)
        return 1

    analyses = analyze_library(directory, use_cache=not args.no_cache)
    if len(analyses) < 2:
        print("need at least 2 tracks to arrange", file=sys.stderr)
        return 1
    if not _resolve_overrides(analyses, directory, args):
        return 1

    _print_snaps(apply_bpm_anchor(analyses, args.bpm_anchor))
    order = order_tracks(analyses, target_bpm=args.target_bpm)
    transitions = describe_order(order)
    _print_order(order, transitions)
    return 0


def cmd_mix(args) -> int:
    directory = args.directory.resolve()
    if not directory.is_dir():
        print(f"error: not a directory: {directory}", file=sys.stderr)
        return 1

    analyses = analyze_library(directory, use_cache=not args.no_cache)
    if len(analyses) < 2:
        print("need at least 2 tracks to mix", file=sys.stderr)
        return 1
    if not _resolve_overrides(analyses, directory, args):
        return 1

    _print_snaps(apply_bpm_anchor(analyses, args.bpm_anchor))
    order = order_tracks(analyses, target_bpm=args.target_bpm)
    transitions = describe_order(order)
    print("mix order:")
    _print_order(order, transitions)

    out_path = Path(args.output).resolve() if args.output else Path("mix.wav").resolve()
    render_mix(
        order,
        out_path,
        target_bpm=args.target_bpm,
        crossfade_beats=args.crossfade_beats,
    )
    print(f"\nwrote {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="autodd",
        description="Generate continuous DJ mixes from a folder of tracks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="analyse a folder and print BPM/key table")
    p_scan.add_argument("directory", type=Path)
    p_scan.add_argument("--no-cache", action="store_true")
    p_scan.set_defaults(func=cmd_scan)

    p_arr = sub.add_parser("arrange", help="print the computed mix order")
    p_arr.add_argument("directory", type=Path)
    p_arr.add_argument("--target-bpm", type=float, default=None)
    p_arr.add_argument("--bpm-anchor", type=float, default=None,
                       help="snap doubtful BPMs (outliers vs library median) "
                            "to the tempo variant closest to this value, e.g. 140")
    p_arr.add_argument("--no-cache", action="store_true")
    p_arr.set_defaults(func=cmd_arrange)

    p_mix = sub.add_parser("mix", help="render one continuous mix")
    p_mix.add_argument("directory", type=Path)
    p_mix.add_argument("-o", "--output", type=Path, default=None,
                       help="output file (.wav/.mp3/.flac/.ogg), default mix.wav")
    p_mix.add_argument("--target-bpm", type=float, default=None,
                       help="force a tempo for the whole mix (default: median BPM)")
    p_mix.add_argument("--bpm-anchor", type=float, default=None,
                       help="snap doubtful BPMs (outliers vs library median) "
                            "to the tempo variant closest to this value, e.g. 140")
    p_mix.add_argument("--crossfade-beats", type=int, default=32,
                       help="fallback crossfade length in beats when the "
                            "outgoing track's outro is unknown (default: 32 = 8 bars)")
    p_mix.add_argument("--no-cache", action="store_true")
    p_mix.set_defaults(func=cmd_mix)

    set_bpm_help = ("override a track's detected BPM; NAME is matched "
                    "case-insensitively against the file name (repeatable), "
                    "e.g. --set-bpm 'Star power=150'")
    set_section_help = ("override a track's detected structure; NAME is matched "
                        "case-insensitively against the file name (repeatable), "
                        "SPEC is comma-separated intro:N,outro:N,entry:N in beats "
                        "(0 clears; entry = cue for where the track starts when "
                        "mixed into another), e.g. --set-section 'Star power=intro:32,outro:64'")
    for p in (p_scan, p_arr, p_mix):
        p.add_argument("--set-bpm", action="append", default=[],
                       metavar="NAME=BPM", help=set_bpm_help)
        p.add_argument("--set-section", action="append", default=[],
                       metavar="NAME=SPEC", help=set_section_help)
        p.add_argument("--save", action="store_true",
                       help="persist --set-bpm/--set-section overrides to "
                            ".autodd-overrides.json in the tracks directory")

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())