"""Builds the foveated-path dataset from recorded sentry events.

Reproduces the production foveated crop selection offline. Per sampled frame
and quadrant, the essence of the native V2 block motion decides whether a
foveated crop would be requested and where its centre lands: stride-4 luma
samples of the 320x240 mosaic (motion_sampled_luma.h: rows and columns at
multiples of 4, luma (R + 2*G + B) >> 2), a changed sample needs |dluma| > 30
and the brighter/(darker+1) >= 1.3 ratio gate, a 32 px block is active at
>= 12 changed samples of 64 (6 of 32 on the clipped 16 px bottom row), the
largest 4-connected component's centroid in block coordinates is the crop
centre, and the normal detection zone keeps only centroidY >= 2
(motion_pipeline_v2.cpp:1253).

FoveatedCropper.crop's legacy 4-strip math then places the window on the RAW
native 1280x960 tile (this path never dewarps: SurveillanceEngineGpu.java
"A3 SIDE-CAM FISHEYE DEWARP" comment). Two windows are derived per sample:
the shipped 640x640 and the 640x480 candidate, same centre, clamped to the
tile. The stored PNG is the union slice of both windows plus each window's
row offset within it, so either arm is rebuilt bit-exactly later.

Accepted approximations (1 fps sampling instead of the 10 Hz production
cadence): no stage-3 temporal decay, no edge-gradient gate, no shadow
discrimination, no NEAR wide-crop gate, and every motion quadrant emits a
sample instead of one per AI tick. Both arms see the same samples, so the
candidate-vs-today comparison is unaffected.

python3 -I foveated.py --events DIR --crops DIR --out DIR

Writes OUT/<event>/<frame>_<camera>.png (union slice) and OUT/index.json.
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

BLOCK_SIZE = 32
GRID_COLS, GRID_ROWS = 10, 8
QUAD_W, QUAD_H = 320, 240
# Default native tile (this car's 1280x960 strip). Deriving per event from the
# recorded frame is the source of truth; these constants only back the module
# API for callers that have no video in hand.
TILE_W, TILE_H = 1280, 960
WIN_W, WIN_H_TODAY, WIN_H_CAND = 640, 640, 480

LUMA_DIFF_THRESHOLD = 30    # MotionPipelineV2.Config.shadowThreshold
LUMA_RATIO_THRESHOLD = 1.3  # Config.lumaRatioThreshold
DENSITY_THRESHOLD = 12      # Config.densityThreshold, of 64 stride-4 samples
MAX_DISTANCE_ROW = 2        # Config.maxDistanceRow, normal zone


def luma_plane(rgb):
    """motion_sampled_luma.h packHistory: (R + 2*G + B) >> 2, uint8."""
    r = rgb[..., 0].astype(np.uint32)
    g = rgb[..., 1].astype(np.uint32)
    b = rgb[..., 2].astype(np.uint32)
    return ((r + 2 * g + b) >> 2).astype(np.uint8)


def sampled_luma(mosaic_rgb):
    """The stride-4 sampled plane: rows and columns at multiples of 4, 60x80."""
    return luma_plane(mosaic_rgb)[::4, ::4]


def ratio_gate(a, b):
    """motion_sampled_luma.h RatioGate.passes: brighter / (darker + 1) >= 1.3."""
    darker = np.minimum(a, b).astype(np.float32)
    brighter = np.maximum(a, b).astype(np.float32)
    return brighter / (darker + 1.0) >= LUMA_RATIO_THRESHOLD


def partial_row_density(rows):
    """The cpp scales the density for the 32-sample bottom row, rounding up."""
    return -(-DENSITY_THRESHOLD * rows * 8 // 64)


def active_blocks(prev, cur):
    """Stage-2 essence per block: >= density changed stride-4 samples. 8x10 bool."""
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    for by in range(GRID_ROWS):
        rows = 8 if by < GRID_ROWS - 1 else 4
        density = DENSITY_THRESHOLD if rows == 8 else partial_row_density(rows)
        for bx in range(GRID_COLS):
            p = prev[by * 8:by * 8 + rows, bx * 8:bx * 8 + 8]
            c = cur[by * 8:by * 8 + rows, bx * 8:bx * 8 + 8]
            diff = np.abs(c.astype(np.int16) - p.astype(np.int16)) > LUMA_DIFF_THRESHOLD
            grid[by, bx] = bool((diff & ratio_gate(p, c)).sum() >= density)
    return grid


def largest_component(grid):
    """Stage 4: largest 4-connected component -> (size, centroid_x, centroid_y) or None.

    Centroid in block coordinates, the clipped bottom row centred at 6.75
    (motion_pipeline_v2.cpp stage4_connectedComponents).
    """
    best = None
    visited = np.zeros_like(grid, dtype=bool)
    for sy in range(GRID_ROWS):
        for sx in range(GRID_COLS):
            if not grid[sy, sx] or visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = True
            size, sum_x, sum_y = 0, 0.0, 0.0
            while stack:
                y, x = stack.pop()
                size += 1
                sum_x += x
                row_h = min(BLOCK_SIZE, QUAD_H - y * BLOCK_SIZE)
                sum_y += y + row_h / 64.0 - 0.5
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < GRID_ROWS and 0 <= nx < GRID_COLS and grid[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if best is None or size > best[0]:
                best = (size, sum_x / size, sum_y / size)
    return best


def motion_centroid(prev, cur):
    """None when this quadrant would not request a foveated crop this tick."""
    comp = largest_component(active_blocks(prev, cur))
    if comp is None:
        return None
    size, cx, cy = comp
    if MAX_DISTANCE_ROW > 0 and cy < MAX_DISTANCE_ROW:
        return None  # normal-zone rejection, motion_pipeline_v2.cpp:1253
    return size, cx, cy


def foveated_window(centroid_x, centroid_y, win_w, win_h, tile_w=TILE_W, tile_h=TILE_H):
    """FoveatedCropper.crop legacy 4-strip window, in RAW tile pixels.

    Production maps the block centroid with (c + 0.5) * 32 on the 320x240
    quadrant, normalizes by 320/240, scales to the tile (its own strip size:
    1280x960 on this car, 1280x720 on other profiles), centres the window
    there and clamps it to the role bounds (the tile). The shader samples
    the window 1:1, so the offline cut is the same pixels; the centre rounds
    to the nearest texel (< 1 px shift, identical for both arms).
    """
    cx = (centroid_x + 0.5) * BLOCK_SIZE * (tile_w / QUAD_W)
    cy = (centroid_y + 0.5) * BLOCK_SIZE * (tile_h / QUAD_H)
    left = int(round(cx - win_w / 2.0))
    # Production biases the window UP by a quarter of its height: the motion
    # centroid usually sits at the hips/legs, so the centroid sits at 75 % of
    # the window height to keep an upright person's head in frame.
    top = int(round(cy - win_h * 0.75))
    left = max(0, min(left, tile_w - win_w))
    top = max(0, min(top, tile_h - win_h))
    return left, top


def tile_size_from_frame(frame_rgb):
    """Native tile (w, h) of one recorded 2x2 grid frame; validates the window fits.

    The recorder writes the full mosaic, so the tile is half the frame on each
    axis. BOTH foveated windows are cut from the tile, so the tile must hold
    the taller one (640x640), not just the candidate (adversarial-review
    round 2: a tile passing only the 480 check silently truncated the 640
    cut). Raise instead of silently truncating.
    """
    th, tw = frame_rgb.shape[0] // 2, frame_rgb.shape[1] // 2
    if tw < WIN_W or th < max(WIN_H_TODAY, WIN_H_CAND):
        raise ValueError(
            f'tile {tw}x{th} cannot hold the foveated windows '
            f'{WIN_W}x{WIN_H_TODAY}/{WIN_W}x{WIN_H_CAND}')
    return tw, th


def union_slice(tile, top_today, top_cand, left):
    """PNG payload: the vertical union of both windows (same left, same width)."""
    top = min(top_today, top_cand)
    bottom = max(top_today + WIN_H_TODAY, top_cand + WIN_H_CAND)
    return tile[top:bottom, left:left + WIN_W].copy(), top


def extract_event(mp4, out_dir, wanted_frames, fps):
    event = os.path.splitext(os.path.basename(mp4))[0]
    capture = cv2.VideoCapture(mp4)
    if not capture.isOpened():
        raise RuntimeError(f'cannot open {mp4}')
    os.makedirs(os.path.join(out_dir, event), exist_ok=True)
    tile_w = tile_h = None
    wanted = set(wanted_frames)
    rows, index, prev = [], 0, None
    while wanted:
        ok, bgr = capture.read()
        if not ok:
            break
        if index in wanted:
            wanted.discard(index)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if tile_w is None:
                tile_w, tile_h = tile_size_from_frame(rgb)
            tiles = d.split_recorded_grid(rgb)
            mosaics = [d.gpu_downscale_tile(t) for t in tiles]
            sampled = [sampled_luma(m) for m in mosaics]
            if prev is not None:
                for q, tile in enumerate(tiles):
                    found = motion_centroid(prev[q], sampled[q])
                    if found is None:
                        continue
                    size, cx, cy = found
                    left, top_today = foveated_window(cx, cy, WIN_W, WIN_H_TODAY, tile_w, tile_h)
                    _, top_cand = foveated_window(cx, cy, WIN_W, WIN_H_CAND, tile_w, tile_h)
                    png, slice_top = union_slice(tile, top_today, top_cand, left)
                    name = f'{event}/{index:05d}_{d.QUADRANT_NAMES[q]}.png'
                    cv2.imwrite(os.path.join(out_dir, name), cv2.cvtColor(png, cv2.COLOR_RGB2BGR))
                    rows.append({
                        'sample': name, 'event': event, 'frame': index,
                        't_ms': int(round(index * 1000 / fps)), 'quadrant': q,
                        'camera': d.QUADRANT_NAMES[q], 'component_size': size,
                        'centroid': [round(cx, 4), round(cy, 4)],
                        'win_today': [left, top_today], 'win_cand': [left, top_cand],
                        'slice_top': slice_top, 'tile': [tile_w, tile_h],
                        'mean_luma': round(float(luma_plane(mosaics[q]).mean()), 2),
                    })
            prev = sampled
        index += 1
    capture.release()
    return rows, (tile_w, tile_h)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events', required=True)
    parser.add_argument('--crops', required=True, help='frames.py output (index.json gives the sampled frames)')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    with open(os.path.join(args.crops, 'index.json')) as f:
        index = json.load(f)
    wanted = {}
    for row in index['crops']:
        wanted.setdefault(row['event'], set()).add(row['frame'])

    samples, events = [], {}
    for mp4 in sorted(glob.glob(os.path.join(args.events, 'event_*.mp4'))):
        event = os.path.splitext(os.path.basename(mp4))[0]
        rows, tile = extract_event(mp4, args.out, wanted.get(event, ()), index['events'][event]['video_fps'])
        samples.extend(rows)
        events[event] = {'samples': len(rows), 'tile': list(tile) if tile[0] else None}
        print(f'{event}: {len(rows)} foveated samples', flush=True)
    with open(os.path.join(args.out, 'index.json'), 'w') as f:
        json.dump({'windows': {'today': [WIN_W, WIN_H_TODAY], 'cand': [WIN_W, WIN_H_CAND]},
                   'events': events, 'samples': samples}, f, indent=1)
    print(f'{len(samples)} foveated samples from {len(events)} events -> {args.out}')


if __name__ == '__main__':
    main()
