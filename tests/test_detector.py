"""All scenes are synthetic: a noisy static background with moving rectangles."""
import json

import cv2
import numpy as np
import pytest

from cctv_activity.cli import main
from cctv_activity.detector import ActivityDetector, Config

FPS, W, H = 20, 320, 240
ZONE = [(200, 0), (319, 0), (319, 239), (200, 239)]


def scene(seconds, positions=lambda t: [], size=(24, 50)):
    rng = np.random.default_rng(0)
    base = rng.integers(90, 120, (H, W, 3)).astype(np.int16)
    for n in range(int(seconds * FPS)):
        t = n / FPS
        frame = base + rng.integers(-4, 5, base.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        for x, y in positions(t):
            cv2.rectangle(frame, (int(x), int(y)), (int(x) + size[0], int(y) + size[1]), (230, 230, 240), -1)
        yield t, frame


def events(frames, zone=None, **config):
    detector = ActivityDetector(Config(**config), zone)
    return [e for t, f in frames for e in detector.process(f, t)]


def kinds(found):
    return [e["event"] for e in found]


def test_static_scene_is_silent():
    assert events(scene(6), ZONE) == []


def test_small_object_is_ignored():
    assert events(scene(5, lambda t: [(20 + 30 * t, 100)] if t > 1.5 else [], size=(6, 6))) == []


def test_walker_outside_zone_only_raises_motion():
    assert kinds(events(scene(5, lambda t: [(20 + 30 * (t - 1.5), 100)] if t > 1.5 else []), ZONE)) == ["motion"]


def test_crossing_the_zone_is_not_loitering():
    path = lambda t: [(100 + 60 * (t - 1.5), 100)] if 1.5 < t < 4.5 else []
    assert kinds(events(scene(7, path), ZONE)) == ["motion", "zone_entry"]


def test_standing_in_the_zone_is_loitering():
    path = lambda t: [(min(100 + 60 * (t - 1.5), 240), 100)] if t > 1.5 else []
    found = events(scene(12, path), ZONE, loiter_s=4)
    assert kinds(found) == ["motion", "zone_entry", "loitering"]
    assert 3.9 <= found[2]["time_s"] - found[1]["time_s"] <= 4.2


def test_two_people_get_two_tracks():
    path = lambda t: [(20 + 40 * (t - 1.5), 20), (280 - 40 * (t - 1.5), 170)] if t > 1.5 else []
    found = events(scene(5, path))
    assert kinds(found) == ["motion", "motion"] and len({e["track"] for e in found}) == 2


def test_zone_needs_three_points():
    with pytest.raises(ValueError):
        ActivityDetector(zone=[(0, 0), (1, 1)])


def test_cli_writes_events_and_snapshots(tmp_path):
    video = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _, frame in scene(5, lambda t: [(100 + 60 * (t - 1.5), 100)] if t > 1.5 else []):
        writer.write(frame)
    writer.release()
    assert main([str(video), "--zone", "200,0 319,0 319,239 200,239", "--out", str(tmp_path / "o")]) == 0
    rows = [json.loads(l) for l in (tmp_path / "o" / "events.jsonl").read_text().splitlines()]
    assert kinds(rows) == ["motion", "zone_entry"]
    assert all((tmp_path / "o" / r["snapshot"]).stat().st_size for r in rows)


def test_cli_rejects_a_missing_video(tmp_path):
    assert main([str(tmp_path / "none.avi"), "--out", str(tmp_path)]) == 2
