#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import subprocess
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw


Rgb = tuple[int, int, int]


def rgb_to_hex(rgb: Rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def get_video_duration(video_path: Path) -> float:
    """
    Returns the video duration in seconds using ffprobe.
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )

    duration = float(result.stdout.strip())

    if duration <= 0:
        raise ValueError("Video duration must be greater than zero.")

    return duration


def run_ffmpeg_colour_samples(
    video_path: Path,
    sample_rate: float,
    every_frame: bool,
) -> list[Rgb]:
    """
    Uses FFmpeg to turn each selected video frame into a 1x1 RGB pixel.
    Each 3-byte chunk from stdout is the average colour of one sampled frame.
    """

    filters: list[str] = []

    if not every_frame:
        filters.append(f"fps={sample_rate}")

    # Area scaling to 1x1 acts like a spatial average of each frame.
    filters.append("scale=1:1:flags=area")

    vf = ",".join(filters)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    print("Running FFmpeg...")
    print(" ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if proc.stdout is None:
        raise RuntimeError("Could not read FFmpeg stdout.")

    samples: list[Rgb] = []

    while True:
        chunk = proc.stdout.read(3)

        if not chunk:
            break

        if len(chunk) != 3:
            continue

        samples.append((chunk[0], chunk[1], chunk[2]))

        if len(samples) % 1000 == 0:
            print(f"Read {len(samples):,} colour samples...")

    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    return_code = proc.wait()

    if return_code != 0:
        raise RuntimeError(f"FFmpeg failed:\n{stderr}")

    return samples


def average_colours(colours: Iterable[Rgb]) -> Rgb:
    colours = list(colours)

    if not colours:
        raise ValueError("No colour samples found.")

    r = sum(c[0] for c in colours) / len(colours)
    g = sum(c[1] for c in colours) / len(colours)
    b = sum(c[2] for c in colours) / len(colours)

    return round(r), round(g), round(b)


def resample_colours_to_width(samples: list[Rgb], target_width: int) -> list[Rgb]:
    """
    Resamples an arbitrary number of colour samples into exactly target_width columns
    by averaging samples into equally sized buckets.

    This guarantees one colour per output column.
    """

    if not samples:
        raise ValueError("No samples to resample.")

    if target_width <= 0:
        raise ValueError("Target width must be greater than zero.")

    if len(samples) == target_width:
        return samples[:]

    columns: list[Rgb] = []

    for x in range(target_width):
        start = math.floor(x * len(samples) / target_width)
        end = math.floor((x + 1) * len(samples) / target_width)

        if end <= start:
            end = min(start + 1, len(samples))

        bucket = samples[start:end]
        columns.append(average_colours(bucket))

    return columns


def save_average_colour_image(path: Path, colour: Rgb, size: int = 512) -> None:
    img = Image.new("RGB", (size, size), colour)
    img.save(path)


def save_colour_timeline(
    path: Path,
    samples: list[Rgb],
    height: int = 160,
) -> None:
    """
    Saves a horizontal timeline of colours.
    Assumes samples already represent exactly one column each.
    """

    if not samples:
        raise ValueError("No samples to render.")

    width = len(samples)

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    for x, colour in enumerate(samples):
        draw.line([(x, 0), (x, height)], fill=colour)

    img.save(path)


def save_csv(
    path: Path,
    samples: list[Rgb],
    duration: float,
) -> None:
    """
    Saves one row per output timeline column.
    approx_time_seconds is the centre time of that column's slice of the movie.
    """

    if not samples:
        raise ValueError("No samples to save.")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["column_index", "approx_time_seconds", "r", "g", "b", "hex"])

        for i, colour in enumerate(samples):
            approx_time = ((i + 0.5) / len(samples)) * duration
            writer.writerow([
                i,
                f"{approx_time:.6f}",
                colour[0],
                colour[1],
                colour[2],
                rgb_to_hex(colour),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find the average colour of a movie and generate a colour timeline."
    )

    parser.add_argument(
        "video",
        type=Path,
        help="Path to the video file.",
    )

    parser.add_argument(
        "-r",
        "--sample-rate",
        type=float,
        default=1.0,
        help="Colour samples per second. Ignored if --every-frame or --timeline-width is used. Default: 1.0",
    )

    parser.add_argument(
        "--every-frame",
        action="store_true",
        help="Analyse every frame instead of sampling by time. Slower, but more exact.",
    )

    parser.add_argument(
        "--timeline-width",
        type=int,
        default=None,
        help="Generate exactly this many vertical columns across the movie, e.g. 1920.",
    )

    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Default: alongside the input video.",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=160,
        help="Timeline image height in pixels. Default: 160",
    )

    args = parser.parse_args()

    video_path: Path = args.video

    if not video_path.exists():
        raise FileNotFoundError(video_path)

    if args.sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")

    if args.timeline_width is not None and args.timeline_width <= 0:
        raise ValueError("Timeline width must be greater than zero.")

    out_dir = args.out_dir or video_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    base = video_path.stem
    duration = get_video_duration(video_path)

    print(f"Video duration: {duration:.2f} seconds")

    if args.every_frame and args.timeline_width is not None:
        print(
            "Using --every-frame with --timeline-width.\n"
            "This will analyse every frame, then compress down to the requested width."
        )
        raw_samples = run_ffmpeg_colour_samples(
            video_path=video_path,
            sample_rate=args.sample_rate,
            every_frame=True,
        )
        timeline_samples = resample_colours_to_width(raw_samples, args.timeline_width)

    elif args.timeline_width is not None:
        # Time-based sampling aimed at the desired width, then resample to guarantee exact width.
        effective_sample_rate = args.timeline_width / duration
        print(
            f"Target timeline width: {args.timeline_width}px\n"
            f"Using sample rate: {effective_sample_rate:.6f} samples/sec"
        )

        raw_samples = run_ffmpeg_colour_samples(
            video_path=video_path,
            sample_rate=effective_sample_rate,
            every_frame=False,
        )

        print(f"Raw samples from FFmpeg: {len(raw_samples)}")
        timeline_samples = resample_colours_to_width(raw_samples, args.timeline_width)

    else:
        if args.every_frame:
            print("Sampling every frame.")
        else:
            print(f"Sampling at {args.sample_rate} samples/sec.")

        timeline_samples = run_ffmpeg_colour_samples(
            video_path=video_path,
            sample_rate=args.sample_rate,
            every_frame=args.every_frame,
        )

    avg = average_colours(timeline_samples)

    average_png = out_dir / f"{base}_average_colour.png"
    timeline_png = out_dir / f"{base}_colour_timeline.png"
    csv_path = out_dir / f"{base}_colour_timeline.csv"

    save_average_colour_image(average_png, avg)
    save_colour_timeline(
        timeline_png,
        timeline_samples,
        height=args.height,
    )
    save_csv(csv_path, timeline_samples, duration)

    print()
    print(f"Timeline columns:  {len(timeline_samples):,}")
    print(f"Average colour:    RGB{avg}")
    print(f"Average hex:       {rgb_to_hex(avg)}")
    print()
    print(f"Saved average:     {average_png}")
    print(f"Saved timeline:    {timeline_png}")
    print(f"Saved CSV:         {csv_path}")


if __name__ == "__main__":
    main()
