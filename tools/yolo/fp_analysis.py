"""Targeted downstream analysis for candidate-only detector boxes.

Selects candidate extras against the teacher that the shipped model does not
also emit (same class group, IoU < 0.5), then applies three offline checks:
the production motion-block spatial filter (one-block dilation and the
bottom-band fail-safe), a conservative ActorTracker mirror (IoU 0.20 tracks,
vehicle static after two stable observations, three-observation escalation
floor, vehicles alert only when approaching and close), and event context.

Motion masks use the same 1 fps V2 approximation as foveated.py. This is not a
full replay: armed-session history before each recording is unavailable, and
production observes more than one frame per second. In particular, baseline
seed hits before an event cannot be proven from these clips; static-track and
confidence evidence is reported separately instead of claiming exact baseline
behaviour.

python3 -I fp_analysis.py --report e13_truth.json --truth teacher.json
                       --events DIR --crops DIR --out report.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402
import foveated as f  # noqa: E402
from compare import iou  # noqa: E402

BLOCK = 32
LEGACY_COVERED_HEIGHT = 224
TRACK_MATCH_IOU = 0.20
STATIC_AREA_DRIFT = 0.10
STATIC_CENTROID_DRIFT_X = 10 / 320
STATIC_CENTROID_DRIFT_Y = 10 / 240
MIN_ESCALATION_FRAMES = 3


def as_det(row):
    return d.Detection(row['class'], row['cand_conf'], *row['box'])


def unique_extras(report, candidate, group=d.GROUP_VEHICLE):
    """Candidate/teacher extras without an equivalent shipped-model box."""
    shipped = {crop: [d.Detection(c, cf, x, y, w, h) for c, cf, x, y, w, h in ds]
               for crop, ds in report['detections']['shipped_yolo26n.tflite'].items()}
    out = []
    for row in report['candidates'][candidate]['disagreements']:
        if row['kind'] != 'extra' or d.class_group(row['class']) != group:
            continue
        det = as_det(row)
        best = max([iou(det, s) for s in shipped.get(row['crop'], [])
                    if d.class_group(s.class_id) == group] + [0.0])
        if best < 0.5:
            out.append((row, best))
    return out


def det_to_raw(det, quadrant):
    """FisheyeDewarp.mapDetectionsToSource: production's dewarped->raw box mapping.

    Exactly the call the engine makes after detect() on a dewarped crop: the
    forward dewarp transform at the box's 4 corners + 4 edge midpoints, in
    continuous coordinates, Math.round + clamps. Not the 4-corner LUT sampling
    (quantized to pixel centers, corners only), which undersized boxes by up
    to ~8% per axis on side cameras.
    """
    return d.map_detections_to_source([det], 320, 240, quadrant)[0]


def motion_filter_pass(det, active_grid):
    """SurveillanceEngineGpu's normal spatial filter on a raw mosaic box.

    None means no previous sampled frame, hence no offline verdict. An empty
    grid follows production's no-motion-data fail-open fallback.
    """
    if active_grid is None:
        return None
    left, top = int(det.x), int(det.y)
    right, bottom = int(det.x + det.w), int(det.y + det.h)
    if right <= left or bottom <= top or bottom > LEGACY_COVERED_HEIGHT:
        return True
    if not active_grid.any():
        return True
    dl, dr, dt, db = left - BLOCK, right + BLOCK, top - BLOCK, bottom + BLOCK
    for by in range(active_grid.shape[0]):
        for bx in range(active_grid.shape[1]):
            if not active_grid[by, bx]:
                continue
            block_bottom = min((by + 1) * BLOCK, 240)
            if dl < (bx + 1) * BLOCK and dr > bx * BLOCK and dt < block_bottom and db > by * BLOCK:
                return True
    return False


def proximity(det):
    ratio = det.w / 320
    if ratio >= 0.60:
        return 'very_close'
    if ratio >= 0.35:
        return 'close'
    if ratio >= 0.15:
        return 'mid'
    return 'far'


def trend(observations):
    """ActorTracker.computeTrend over at most the latest six observations.

    Centroids use Java's INTEGER division (ActorTracker: qcy = qy + qh / 2 with
    int operands) -- a half-pixel difference on odd-height boxes is exactly the
    5/240 dCy threshold, verified against the real Java by the parity test.
    """
    if len(observations) < 2:
        return 'unknown'
    history = observations[-6:]
    first, last = history[0], history[-1]
    area0 = first.w * first.h
    if area0 <= 0:
        return 'unknown'
    change = (last.w * last.h - area0) / area0
    dcy = ((last.y + last.h // 2) - (first.y + first.h // 2)) / 240
    if change > 0.10 and dcy >= 5 / 240:
        return 'approaching'
    if change < -0.10 and dcy <= -5 / 240:
        return 'receding'
    return 'stable'


def track_verdict(observations):
    """Peak vehicle severity and static evidence for one chronological track."""
    stable_frames = 0
    peak = 'notice'
    for index, det in enumerate(observations):
        if index:
            prev = observations[index - 1]
            area_drift = abs(det.w * det.h - prev.w * prev.h) / max(1, prev.w * prev.h)
            dx = abs((det.x + det.w // 2 - prev.x - prev.w // 2) / 320)
            dy = abs((det.y + det.h // 2 - prev.y - prev.h // 2) / 240)
            stable_frames = stable_frames + 1 if (
                area_drift < STATIC_AREA_DRIFT and dx < STATIC_CENTROID_DRIFT_X
                and dy < STATIC_CENTROID_DRIFT_Y) else 0
        static = stable_frames >= 2
        severity = 'notice'
        if not static and trend(observations[:index + 1]) == 'approaching' \
                and proximity(det) in ('close', 'very_close'):
            severity = 'alert'
        if index + 1 < MIN_ESCALATION_FRAMES:
            severity = 'notice'
        if severity == 'alert':
            peak = 'alert'
    return {
        'observations': len(observations),
        'frames': len(observations),
        'max_conf': round(max(o.confidence for o in observations), 3),
        'peak_severity': peak,
        'stable_frames_at_end': stable_frames,
        'static_at_end': stable_frames >= 2,
        'baseline_conf_seen': any(o.confidence >= 0.4 for o in observations),
    }


def detections_by_frame(track_rows, crop_rows, quadrant):
    """One camera only: frame numbers alone are not unique across quadrants."""
    return {int(name.split('/')[1][:5]): dets
            for name, dets in track_rows.items() if crop_rows[name]['quadrant'] == quadrant}


def trace_track(target_frame, target_det, by_frame, max_gap_frames=1):
    """Greedy IoU>=0.20 trace in both directions, with ActorTracker's 8 s TTL.

    max_gap_frames is 8 * video_fps on recorded events. Missing one sampled
    frame does not kill a live track; exceeding the TTL does.
    """
    frames = sorted(by_frame)
    matched = {target_frame: target_det}

    def best_match(det, candidates):
        choices = [(iou(det, c), c) for c in candidates]
        choices = [(score, c) for score, c in choices if score >= TRACK_MATCH_IOU]
        return max(choices, key=lambda p: p[0])[1] if choices else None

    current = target_det
    last_seen = target_frame
    for frame in [x for x in frames if x < target_frame][::-1]:
        if last_seen - frame > max_gap_frames:
            break
        candidate = best_match(current, by_frame[frame])
        if candidate is None:
            continue
        current = candidate
        matched[frame] = current
        last_seen = frame
    current = target_det
    last_seen = target_frame
    for frame in [x for x in frames if x > target_frame]:
        if frame - last_seen > max_gap_frames:
            break
        candidate = best_match(current, by_frame[frame])
        if candidate is None:
            continue
        current = candidate
        matched[frame] = current
        last_seen = frame
    return [matched[x] for x in sorted(matched)]


def decode_motion_grids(events_dir, crops_index, wanted):
    """active-block grids keyed by crop name for the requested (frame, quadrant)."""
    wanted_by_event = defaultdict(set)
    for crop in wanted:
        event, filename = crop.split('/')
        frame = int(filename[:5])
        quadrant = d.QUADRANT_NAMES.index(filename[6:-4])
        wanted_by_event[event].add((frame, quadrant))
    sampled_frames = defaultdict(list)
    for row in crops_index['crops']:
        if row['event'] in wanted_by_event:
            sampled_frames[row['event']].append(row['frame'])
    grids = {}
    for event, pairs in sorted(wanted_by_event.items()):
        mp4 = os.path.join(events_dir, event + '.mp4')
        capture = cv2.VideoCapture(mp4)
        if not capture.isOpened():
            raise RuntimeError(f'cannot open {mp4}')
        needed_frames = sorted(sampled_frames[event])
        needed = set(needed_frames)
        remaining = set(pairs)
        prev = None
        index = 0
        while remaining:
            ok, bgr = capture.read()
            if not ok:
                break
            if index in needed:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sampled = [f.sampled_luma(d.gpu_downscale_tile(t)) for t in d.split_recorded_grid(rgb)]
                if prev is not None:
                    for frame, quadrant in list(remaining):
                        if frame == index:
                            crop = f'{event}/{frame:05d}_{d.QUADRANT_NAMES[quadrant]}.png'
                            grids[crop] = f.active_blocks(prev[quadrant], sampled[quadrant])
                            remaining.discard((frame, quadrant))
                prev = sampled
            index += 1
        capture.release()
        for frame, quadrant in remaining:
            crop = f'{event}/{frame:05d}_{d.QUADRANT_NAMES[quadrant]}.png'
            grids[crop] = None
        print(f'{event}: motion grids for {len(pairs)} crops', flush=True)
    return grids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', required=True)
    parser.add_argument('--truth', required=True)
    parser.add_argument('--events', required=True)
    parser.add_argument('--crops', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    with open(args.report) as fh:
        report = json.load(fh)
    candidate = next(k for k in report['candidates'] if '480x640' in k)
    extras = unique_extras(report, candidate)
    with open(os.path.join(args.crops, 'index.json')) as fh:
        crops_index = json.load(fh)
    with open(args.truth) as fh:
        teacher = json.load(fh)['boxes']
    rows_by_crop = {r['crop']: r for r in crops_index['crops']}
    candidate_dets = {crop: [d.Detection(c, cf, x, y, w, h) for c, cf, x, y, w, h in ds]
                      for crop, ds in report['detections'][candidate].items()}
    grids = decode_motion_grids(args.events, crops_index, {x['crop'] for x, _ in extras})

    tracks = defaultdict(dict)
    for crop, dets in candidate_dets.items():
        event = crop.split('/')[0]
        quadrant = rows_by_crop[crop]['quadrant']
        raw = [det_to_raw(x, quadrant) for x in dets if d.class_group(x.class_id) == d.GROUP_VEHICLE]
        tracks[event][crop] = raw

    results = []
    for row, shipped_iou in extras:
        crop = row['crop']
        event = crop.split('/')[0]
        quadrant = rows_by_crop[crop]['quadrant']
        raw_det = det_to_raw(as_det(row), quadrant)
        by_frame = detections_by_frame(tracks[event], rows_by_crop, quadrant)
        video_fps = crops_index['events'][event]['video_fps']
        observations = trace_track(int(crop.split('/')[1][:5]), raw_det, by_frame,
                                   max_gap_frames=int(round(8 * video_fps)))
        verdict = track_verdict(observations)
        motion_pass = motion_filter_pass(raw_det, grids[crop])
        results.append({
            'crop': crop, 'class': row['class'], 'conf': row['cand_conf'],
            'box_dewarped': row['box'], 'box_raw': [raw_det.x, raw_det.y, raw_det.w, raw_det.h],
            'shipped_best_iou': round(shipped_iou, 3),
            'motion_filter_pass': motion_pass,
            'teacher_objects_same_event': any(k.startswith(event + '/') and bool(v) for k, v in teacher.items()),
            **verdict,
        })
    summary = {
        'unique_vehicle_extras': len(results),
        'by_camera': dict(Counter(rows_by_crop[x['crop']]['camera'] for x in results)),
        'motion_filter': dict(Counter(str(x['motion_filter_pass']) for x in results)),
        'peak_severity': dict(Counter(x['peak_severity'] for x in results)),
        'static_at_end': dict(Counter(str(x['static_at_end']) for x in results)),
        'baseline_conf_seen': dict(Counter(str(x['baseline_conf_seen']) for x in results)),
        'single_observation_tracks': sum(x['observations'] == 1 for x in results),
        'events_with_teacher_objects': dict(Counter(str(x['teacher_objects_same_event']) for x in results)),
        'residual_alerts': [x for x in results if x['peak_severity'] == 'alert'],
    }
    with open(args.out, 'w') as fh:
        json.dump({'summary': summary, 'results': results}, fh, indent=1)
    print(json.dumps(summary, indent=1))
    print(f'report -> {args.out}')


if __name__ == '__main__':
    main()
