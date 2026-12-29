# CCTV Activity Detection

Finds motion, zone entry and loitering in recorded video from a fixed camera. Runs on a CPU with OpenCV; no model download.

```bash
pip install -e ".[dev]"
cctv-activity video.mp4 --zone "200,0 319,0 319,239 200,239" --loiter 10 --out out
```

Output is `out/events.jsonl` plus one snapshot per event:

```json
{"time_s": 3.0, "event": "zone_entry", "track": 1, "box": [188, 98, 29, 55], "snapshot": "0002_zone_entry.jpg"}
```

## How it works

1. MOG2 background subtraction separates moving regions and discards shadows.
2. Morphology and a minimum area remove noise.
3. Nearest-neighbour matching links detections into tracks.
4. Rules raise each event once per track. The bottom centre of the box decides whether a track is in the zone.

## Testing

`pytest` covers synthetic scenes: noise only, small objects, walking outside the zone, crossing it, standing in it, and two people. **Accuracy on real CCTV footage has not been measured.**

## Limits

- It detects moving regions, not people. A vehicle or animal can trigger events.
- Sudden lighting changes and camera movement cause false events.
- People who overlap can merge into one track or swap ids.
- It does not identify anyone. Follow local law and give notice when monitoring people.

Built with AI assistance (Claude).
