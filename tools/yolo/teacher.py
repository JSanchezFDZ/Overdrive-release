"""Pseudo ground truth for the mosaic-crop dataset from a large detector on native tiles.

The on-car detector sees each camera as a 320x240 crop. This script decodes the
same frames as frames.py, runs a large Ultralytics model (default yolo26x) on
the full-resolution 1280x960 tile, dewarped like the production side cameras,
and maps confident person/vehicle/bike boxes into the 320x240 crop space the
candidates are scored in. It is a reference with its own errors, not human
labels; disagreements still need a look.

python3 -I teacher.py --events DIR --crops DIR --out teacher.json [--weights yolo26x.pt] [--conf 0.5]

Each finished event is saved in OUT.parts/, so an interrupted run resumes where it stopped.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402

TRUTH_CLASSES = (d.CLASS_PERSON, d.CLASS_BICYCLE, d.CLASS_CAR, d.CLASS_MOTORCYCLE, d.CLASS_BUS, d.CLASS_TRUCK)


def dewarp_native(tile_rgb, quadrant):
    """FisheyeDewarp's mapping at the tile's own resolution (the formula is resolution-free)."""
    strength = d.DEWARP_STRENGTH[quadrant]
    if strength <= 0:
        return tile_rgb
    h, w = tile_rgb.shape[:2]
    flat = np.ascontiguousarray(tile_rgb).reshape(-1)
    lut = d.dewarp_lut(strength, w, h)
    return flat[lut[:, None] + np.arange(3, dtype=np.int32)[None, :]].reshape(h, w, 3)


def to_crop_space(box_xyxy, tile_w, tile_h, crop_w=320, crop_h=240):
    sx, sy = crop_w / tile_w, crop_h / tile_h
    x1, y1, x2, y2 = box_xyxy
    x, y = int(x1 * sx), int(y1 * sy)
    return x, y, max(0, int(x2 * sx) - x), max(0, int(y2 * sy) - y)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events', required=True)
    parser.add_argument('--crops', required=True, help='frames.py output (index.json gives the sampled frames)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--weights', default='yolo26x.pt')
    parser.add_argument('--conf', type=float, default=0.5)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    with open(os.path.join(args.crops, 'index.json')) as f:
        index = json.load(f)
    wanted = {}
    for row in index['crops']:
        wanted.setdefault(row['event'], set()).add(row['frame'])

    parts_dir = args.out + '.parts'
    os.makedirs(parts_dir, exist_ok=True)
    truth = {}
    for mp4 in sorted(glob.glob(os.path.join(args.events, 'event_*.mp4'))):
        event = os.path.splitext(os.path.basename(mp4))[0]
        part = os.path.join(parts_dir, f'{event}.json')
        if os.path.exists(part):  # resume: each finished event is saved on its own
            with open(part) as f:
                truth.update(json.load(f))
            print(f'{event}: cached', flush=True)
            continue
        event_truth = {}
        frames_needed = set(wanted.get(event, ()))
        capture = cv2.VideoCapture(mp4)
        frame_index = 0
        while frames_needed:
            ok, bgr = capture.read()
            if not ok:
                break
            if frame_index in frames_needed:
                frames_needed.discard(frame_index)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tiles = [dewarp_native(t, q) for q, t in enumerate(d.split_recorded_grid(rgb))]
                results = model.predict([cv2.cvtColor(t, cv2.COLOR_RGB2BGR) for t in tiles], imgsz=1280,
                                        conf=args.conf, classes=list(TRUTH_CLASSES), device=args.device,
                                        verbose=False)
                for quadrant, (tile, result) in enumerate(zip(tiles, results)):
                    th, tw = tile.shape[:2]
                    boxes = []
                    for xyxy, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                                               result.boxes.conf.cpu().numpy()):
                        boxes.append([int(cls), round(float(conf), 3), *to_crop_space(xyxy, tw, th)])
                    event_truth[f'{event}/{frame_index:05d}_{d.QUADRANT_NAMES[quadrant]}.png'] = boxes
            frame_index += 1
        capture.release()
        with open(part + '.tmp', 'w') as f:
            json.dump(event_truth, f)
        os.replace(part + '.tmp', part)
        truth.update(event_truth)
        print(f'{event}: done', flush=True)

    missing = [row['crop'] for row in index['crops'] if row['crop'] not in truth]
    if missing:
        raise SystemExit(f'{len(missing)} crops without truth, e.g. {missing[:3]}')
    with open(args.out, 'w') as f:
        json.dump({'weights': os.path.basename(args.weights), 'conf': args.conf, 'imgsz': 1280,
                   'dewarp': 'production side-camera mapping at native resolution', 'boxes': truth}, f)
    print(f'{len(truth)} crops -> {args.out}')


if __name__ == '__main__':
    main()
