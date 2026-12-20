"""Command-line interface: scan, arrange, mix."""

import argparse
import sys
from pathlib import Path

from .analysis import analyze_library
from .arrange import apply_bpm_anchor, describe_order, order_tracks
from .render import render_mix


def _print_snaps(notes: list[tuple[str, float, float]]) -> None:
    for name, old, new in notes:
        print(f"  ~ snapped {name}: {old:.1f} -> {new:.1f} bpm")


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def _print_order(order, transitions) -> None:
    for i, a in enumerate(order, start=1):
        marker = ""
        if i > 1:
            t = transitions[i - 2]  # transition *into* track i
            marker = f"  [{t.compat}, ratio {t.bpm_ratio:.3f}]"
        print(f" {i:>3}. {a.bpm:>6.1f} bpm  {a.camelot:>3}  "
              f"{a.key_name:<10} {a.duration:>6.1f}s  {a.path.name}{marker}")


def cmd_scan(args) -> int:
    directory = args.directory.resolve()
    if not directory.is_dir():
        print(f"error: not a directory: {directory}", file=sys.stderr)
        return 1

    analyses = analyze_library(directory, use_cache=not args.no_cache)
    if not analyses:
        print("no audio files found", file=sys.stderr)
        return 1

    print(f"{'#':>3}  {'BPM':>6}  {'KEY':<4}  {'NAME':<10} "
          f"{'CONF':>4}  {'DUR':>6}  FILE")
    for i, a in enumerate(sorted(analyses, key=lambda x: x.path.name), start=1):
        print(f"{i:>3}  {a.bpm:>6.1f}  {a.camelot:>4}  {a.key_name:<10} "
              f"{a.key_confidence:>4.2f}  {_fmt_duration(a.duration):>6}  {a.path.name}")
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
                       help="crossfade length in beats (default: 32 = 8 bars)")
    p_mix.add_argument("--no-cache", action="store_true")
    p_mix.set_defaults(func=cmd_mix)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())