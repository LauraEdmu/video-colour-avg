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


def save_average_colour_image(path: Path, colour: Rgb, size: int = 512) -> None:
    img = Image.new("RGB", (size, size), colour)
    img.save(path)


def save_colour_timeline(
    path: Path,
    samples: list[Rgb],
    height: int = 160,
    max_width: int = 3600,
) -> None:
    """
    Saves a horizontal timeline of colours.

    If there are more samples than max_width, samples are averaged into bins.
    """

    if not samples:
        raise ValueError("No samples to render.")

    width = min(len(samples), max_width)

    columns: list[Rgb] = []

    if len(samples) <= max_width:
        columns = samples
    else:
        for x in range(width):
            start = math.floor(x * len(samples) / width)
            end = math.floor((x + 1) * len(samples) / width)
            bucket = samples[start:end] or [samples[start]]
            columns.append(average_colours(bucket))

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    for x, colour in enumerate(columns):
        draw.line([(x, 0), (x, height)], fill=colour)

    img.save(path)


def save_csv(
    path: Path,
    samples: list[Rgb],
    sample_rate: float,
    every_frame: bool,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "approx_time_seconds", "r", "g", "b", "hex"])

        for i, colour in enumerate(samples):
            if every_frame:
                approx_time = ""
            else:
                approx_time = i / sample_rate

            writer.writerow([
                i,
                approx_time,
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
        help="Colour samples per second. Default: 1.0",
    )

    parser.add_argument(
        "--every-frame",
        action="store_true",
        help="Analyse every frame instead of sampling by time. Slower, but more exact.",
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

    parser.add_argument(
        "--max-width",
        type=int,
        default=3600,
        help="Maximum timeline width in pixels. Default: 3600",
    )

    args = parser.parse_args()

    video_path: Path = args.video

    if not video_path.exists():
        raise FileNotFoundError(video_path)

    if args.sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")

    out_dir = args.out_dir or video_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    base = video_path.stem

    samples = run_ffmpeg_colour_samples(
        video_path=video_path,
        sample_rate=args.sample_rate,
        every_frame=args.every_frame,
    )

    avg = average_colours(samples)

    average_png = out_dir / f"{base}_average_colour.png"
    timeline_png = out_dir / f"{base}_colour_timeline.png"
    csv_path = out_dir / f"{base}_colour_timeline.csv"

    save_average_colour_image(average_png, avg)
    save_colour_timeline(
        timeline_png,
        samples,
        height=args.height,
        max_width=args.max_width,
    )
    save_csv(csv_path, samples, args.sample_rate, args.every_frame)

    print()
    print(f"Samples analysed: {len(samples):,}")
    print(f"Average colour:   RGB{avg}")
    print(f"Average hex:      {rgb_to_hex(avg)}")
    print()
    print(f"Saved average:    {average_png}")
    print(f"Saved timeline:   {timeline_png}")
    print(f"Saved CSV:        {csv_path}")


if __name__ == "__main__":
    main()