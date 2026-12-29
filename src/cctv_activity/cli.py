from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .detector import ActivityDetector, Config


def parse_zone(text: str) -> list[tuple[int, int]]:
    try:
        points = [tuple(int(v) for v in p.split(",")) for p in text.split()]
        if len(points) < 3 or any(len(p) != 2 for p in points):
            raise ValueError
        return points
    except ValueError:
        raise argparse.ArgumentTypeError('expected at least 3 points, such as "10,10 200,10 200,200"')


def run(source: str, out: Path, detector: ActivityDetector) -> int:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise OSError(f"cannot open video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    out.mkdir(parents=True, exist_ok=True)
    frames = count = 0
    try:
        with (out / "events.jsonl").open("w", encoding="utf-8") as log:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                for event in detector.process(frame, frames / fps):
                    count += 1
                    x, y, w, h = event["box"]
                    shot = frame.copy()
                    cv2.rectangle(shot, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    event["snapshot"] = f"{count:04d}_{event['event']}.jpg"
                    cv2.imwrite(str(out / event["snapshot"]), shot)
                    log.write(json.dumps(event) + "\n")
                    print(json.dumps(event))
                frames += 1
    finally:
        capture.release()
    if not frames:
        raise OSError(f"no frames in: {source}")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cctv-activity")
    parser.add_argument("video", help="path to a recorded video from a fixed camera")
    parser.add_argument("--zone", type=parse_zone, help='polygon in pixels: "x,y x,y x,y"')
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--min-area", type=int, default=Config.min_area)
    parser.add_argument("--loiter", type=float, default=Config.loiter_s, help="seconds")
    args = parser.parse_args(argv)
    try:
        count = run(args.video, args.out, ActivityDetector(
            Config(min_area=args.min_area, loiter_s=args.loiter), args.zone))
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{count} events written to {args.out / 'events.jsonl'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
