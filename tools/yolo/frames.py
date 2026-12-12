"""Builds the detector-input dataset from recorded sentry events.

Each event_*.mp4 is a 2x2 grid of the four cameras (sidecar grid.tiles:
front, right, rear, left). Frames are sampled at --fps, split into tiles and
downscaled exactly like GpuDownscaler does for the live AI lane, giving the
320x240 mosaic crops the detector sees on its mosaic path.

python3 -I frames.py --events DIR --out DIR [--fps 1]

Writes OUT/<event>/<frame:05d>_<camera>.png and OUT/index.json.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector  # noqa: E402

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def sample_indices(frame_count, video_fps, sample_fps):
    if video_fps <= 0 or frame_count <= 0:
        return []
    step = video_fps / sample_fps
    return sorted({int(round(k * step)) for k in range(int(frame_count / step) + 1) if round(k * step) < frame_count})


def extract_event(mp4, out_dir, sample_fps):
    event = os.path.splitext(os.path.basename(mp4))[0]
    capture = cv2.VideoCapture(mp4)
    if not capture.isOpened():
        raise RuntimeError(f'cannot open {mp4}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    wanted = set(sample_indices(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), fps, sample_fps))
    os.makedirs(os.path.join(out_dir, event), exist_ok=True)
    rows, index = [], 0
    while wanted:
        ok, bgr = capture.read()
        if not ok:
            break
        if index in wanted:
            wanted.discard(index)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for quadrant, tile in enumerate(detector.split_recorded_grid(rgb)):
                crop = detector.gpu_downscale_tile(tile)
                camera = detector.QUADRANT_NAMES[quadrant]
                name = f'{event}/{index:05d}_{camera}.png'
                cv2.imwrite(os.path.join(out_dir, name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                rows.append({'crop': name, 'event': event, 'frame': index, 't_ms': int(round(index * 1000 / fps)),
                             'quadrant': quadrant, 'camera': camera,
                             'mean_luma': round(float((crop.reshape(-1, 3) @ LUMA).mean()), 2)})
        index += 1
    capture.release()
    return rows, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--fps', type=float, default=1.0)
    args = parser.parse_args()

    videos = sorted(glob.glob(os.path.join(args.events, 'event_*.mp4')))
    if not videos:
        raise SystemExit(f'no event_*.mp4 in {args.events}')
    crops, events = [], {}
    for mp4 in videos:
        rows, fps = extract_event(mp4, args.out, args.fps)
        crops.extend(rows)
        events[os.path.splitext(os.path.basename(mp4))[0]] = {'video_fps': round(fps, 3), 'crops': len(rows)}
        print(f'{os.path.basename(mp4)}: {len(rows)} crops at {fps:.2f} fps video')
    with open(os.path.join(args.out, 'index.json'), 'w') as f:
        json.dump({'sample_fps': args.fps, 'events': events, 'crops': crops}, f, indent=1)
    print(f'{len(crops)} crops from {len(videos)} events -> {args.out}')


if __name__ == '__main__':
    main()
