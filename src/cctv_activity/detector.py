"""Moving-region detection, tracking and event rules for a fixed camera."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

Box = tuple[int, int, int, int]


@dataclass
class Config:
    min_area: int = 400          # pixels; smaller regions are ignored
    warmup_s: float = 1.0        # time to learn the background
    confirm_frames: int = 5      # detections needed before a track counts
    max_distance: float = 60.0   # pixels a track may move between detections
    max_missed_s: float = 1.0    # drop a track after this long unseen
    loiter_s: float = 5.0        # time inside the zone that counts as loitering


@dataclass
class Track:
    id: int
    box: Box
    last_seen: float
    hits: int = 1
    entered: float | None = None
    fired: set[str] = field(default_factory=set)


def foot(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2, float(y + h)


class ActivityDetector:
    def __init__(self, config: Config | None = None, zone: list[tuple[int, int]] | None = None):
        self.config = config or Config()
        if zone is not None and len(zone) < 3:
            raise ValueError("a zone needs at least 3 points")
        self.zone = np.array(zone, np.int32) if zone else None
        self.background = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.tracks: list[Track] = []
        self.next_id = 1

    def detect(self, frame: np.ndarray, time_s: float) -> list[Box]:
        warm = time_s >= self.config.warmup_s
        # A slow learning rate keeps a person who stands still in the foreground.
        mask = self.background.apply(cv2.GaussianBlur(frame, (5, 5), 0), learningRate=0.0005 if warm else -1)
        if not warm:
            return []
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]  # shadows are 127
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=3)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= self.config.min_area]

    def _associate(self, boxes: list[Box], time_s: float) -> list[Track]:
        pairs = sorted((math.dist(foot(t.box), foot(b)), i, j)
                       for i, t in enumerate(self.tracks) for j, b in enumerate(boxes))
        used_tracks, used_boxes, seen = set(), set(), []
        for distance, i, j in pairs:
            if distance > self.config.max_distance or i in used_tracks or j in used_boxes:
                continue
            used_tracks.add(i)
            used_boxes.add(j)
            track = self.tracks[i]
            track.box, track.last_seen, track.hits = boxes[j], time_s, track.hits + 1
            seen.append(track)
        self.tracks = [t for t in self.tracks if time_s - t.last_seen <= self.config.max_missed_s]
        for j, box in enumerate(boxes):
            if j not in used_boxes:
                self.tracks.append(Track(self.next_id, box, time_s))
                self.next_id += 1
        return seen

    def process(self, frame: np.ndarray, time_s: float) -> list[dict]:
        """Return new events. Each event type fires once per track."""
        events = []

        def fire(track: Track, kind: str) -> None:
            if kind not in track.fired:
                track.fired.add(kind)
                events.append({"time_s": round(time_s, 2), "event": kind,
                               "track": track.id, "box": [int(v) for v in track.box]})

        for track in self._associate(self.detect(frame, time_s), time_s):
            if track.hits < self.config.confirm_frames:
                continue
            fire(track, "motion")
            if self.zone is None:
                continue
            if cv2.pointPolygonTest(self.zone, foot(track.box), False) >= 0:
                fire(track, "zone_entry")
                track.entered = time_s if track.entered is None else track.entered
                if time_s - track.entered >= self.config.loiter_s:
                    fire(track, "loitering")
            else:
                track.entered = None
        return events
