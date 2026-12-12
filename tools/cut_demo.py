"""Half a minute from the middle of a recorded call, without the chat list: the README's demo clips.

python tools/cut_demo.py <recording.mp4> <out.mp4> [--start S --end E] [--crf N]
The recording is one from tools/record_demo.py (1600x900). Without --start and --end it picks the window from the
voice's pauses: it starts a few seconds before a reply (the user's message has just gone out) and ends just after one,
or between two sentences, about 30 s long and as near the middle of the call as it can be.
"""
import argparse
import re
import subprocess
from pathlib import Path

LIST_RIGHT = 380          # the chat list's right edge in a 1600x900 recording: the clip keeps the chat and the call


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def silences(path: Path, total: float) -> list[tuple[float, float]]:
    """The voice's pauses of 0.4 s or more: between sentences, and the long ones between replies."""
    err = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-vn", "-af", "silencedetect=n=-38dB:d=0.4",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return list(zip(starts, ends + [total] * (len(starts) - len(ends))))


LONG = 1.5      # a pause this long is between replies (the user typing), not between sentences


def pick(quiet, total: float, want: float = 30.0, lead: float = 3.0, tail: float = 0.8):
    """Start a few seconds before a reply (or just before a sentence), end just after one; about want seconds, near
    the middle, with little time where nobody speaks. Cuts between replies are preferred to cuts between sentences."""
    starts = [(max(s, e - lead), 0.0) if e - s >= LONG else (e - 0.15, 2.0) for s, e in quiet if 1.0 < e < total - 5]
    ends = [(s + tail, 0.0) if e - s >= LONG else (s + (e - s) / 2, 2.0) for s, e in quiet if s > 5]
    ranked = []
    for a, pa in starts:
        for b, pb in ends:
            length = b - a
            if not 26 <= length <= 34:
                continue
            dead = sum(max(0.0, min(e, b) - max(s, a)) for s, e in quiet if e - s >= LONG)   # nobody speaking
            score = abs(length - want) + abs((a + b) / 2 - total / 2) * 0.15 + dead * 0.5 + pa + pb
            ranked.append((score, a, b))
    if not ranked:
        mid = total / 2
        return max(0.0, mid - want / 2), min(total, mid + want / 2)
    ranked.sort()
    return ranked[0][1], ranked[0][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--crf", type=int, default=17)
    args = ap.parse_args()
    total = duration(args.src)
    quiet = silences(args.src, total)
    print("pauses:", " ".join(f"{s:.1f}-{e:.1f}" for s, e in quiet))
    start, end = (args.start, args.end) if args.start is not None else pick(quiet, total)
    length = end - start
    fade = 0.25
    print(f"cut {start:.2f}-{end:.2f} ({length:.1f} s of {total:.1f})")
    # no fade in for the picture: a page shows a video's first frame until it plays
    vf = f"crop=1600-{LIST_RIGHT}:900:{LIST_RIGHT}:0,fade=t=out:st={length - fade:.3f}:d={fade}"
    af = f"afade=t=in:st=0:d={fade},afade=t=out:st={length - fade:.3f}:d={fade}"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(args.src), "-t", f"{length:.3f}",
                    "-vf", vf, "-af", af, "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(args.out)],
                   check=True)
    print(f"{args.out.name}: {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
