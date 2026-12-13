"""Scores the foveated-path arms against the teacher on the foveated dataset.

Arm "today" is the production foveated path: the shipped 640x640 model on the
640x640 raw window. Arm "cand" is the single-model candidate: the 640x480
model on the 640x480 window. Teacher boxes (teacher.py: 320x240 crop space,
side cameras dewarped at native resolution) are mapped back to RAW tile
space; each arm is scored on the teacher objects whose centre falls inside
its own window, with the production gates relative to that window (the
minRelH applies to the crop the detector actually sees).

Also reports the pure window-geometry cost (teacher objects inside the 640x640
window but outside the 640x480 one) and an exact McNemar test on persons
inside both windows and passing both arms' size gates, which isolates model
quality from window geometry.

python3 -I foveated_eval.py --fov DIR --truth teacher.json --today shipped.tflite --cand cand.tflite
                       [--conf 0.25] [--min-rel-h 0.08] [--iou 0.5] [--out report.json]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from math import comb

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402
from compare import Tally, best_overlap_conf, match  # noqa: E402

GROUPS = (d.GROUP_PERSON, d.GROUP_VEHICLE, d.GROUP_BIKE)
HEIGHT_BUCKETS = ((0.60, 'very_close'), (0.35, 'close'), (0.15, 'mid'), (0.0, 'far'))
ARMS = ('today', 'cand')
WIN_WH = {'today': (640, 640), 'cand': (640, 480)}
DEFAULT_TILE = (1280, 960)


def height_bucket(det, tile_h):
    """Same tiers as compare.py, on the crop-equivalent height (box_h / tile_h)."""
    rel = det.h / tile_h
    return next(name for floor, name in HEIGHT_BUCKETS if rel >= floor)


def det_keys(camera, det, tile_h, light=None):
    bucket = height_bucket(det, tile_h)
    keys = ('all', f'camera:{camera}', f'height:{bucket}', f'camera:{camera}|height:{bucket}')
    return keys if light is None else (*keys, f'light:{light}')


def luma_bucket(mean_luma):
    return 'dark' if mean_luma < 60 else 'dim' if mean_luma < 110 else 'bright'


def truth_to_raw(boxes, quadrant, tile_w, tile_h):
    """teacher.py boxes (320x240 crop space, dewarped sides) -> RAW tile space.

    Front/rear scale by tile/crop linearly. Side cameras scale the box into
    the dewarped native tile and then apply the production dewarp-to-source
    box mapping (FisheyeDewarp.mapDetectionsToSource: 4 corners + 4 edge
    midpoints, continuous coordinates, Math.round + clamps) -- not the
    4-corner LUT sampling, which undersized boxes by up to ~8% per axis.
    """
    out = []
    sx, sy = tile_w / 320.0, tile_h / 240.0
    for cls, conf, x, y, w, h in boxes:
        if d.DEWARP_STRENGTH[quadrant] <= 0:
            x1, y1 = int(x * sx), int(y * sy)
            out.append(d.Detection(cls, conf, x1, y1,
                                   max(0, int((x + w) * sx) - x1), max(0, int((y + h) * sy) - y1)))
        else:
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            bx, by, bw, bh = d.map_box_to_source(x1, y1, x2, y2, tile_w, tile_h, quadrant)
            out.append(d.Detection(cls, conf, bx, by, bw, bh))
    return out


def centre_inside(det, left, top, win_w, win_h):
    return left <= det.x + det.w / 2 < left + win_w and top <= det.y + det.h / 2 < top + win_h


def clip_to_window(det, left, top, win_w, win_h):
    """The part of a tile-space truth box the window can actually see (tile coords).

    Membership stays centre-based (the teacher's co-visibility convention),
    but the size gate and the IoU match must judge the VISIBLE box: a teacher
    box extending past the window edge is detected only partially by
    production, and matching the full box against the visible part caps IoU
    below the threshold even for a perfect detection (adversarial-review
    round 2). Returns None when the intersection is empty.
    """
    x1, y1 = max(det.x, left), max(det.y, top)
    x2, y2 = min(det.x + det.w, left + win_w), min(det.y + det.h, top + win_h)
    if x2 <= x1 or y2 <= y1:
        return None
    return d.Detection(det.class_id, det.confidence, x1, y1, x2 - x1, y2 - y1)


def shifted(dets, dx, dy):
    return [d.Detection(x.class_id, x.confidence, x.x + dx, x.y + dy, x.w, x.h) for x in dets]


def exact_mcnemar(both, today_only, cand_only):
    """Two-sided exact binomial test on the discordant pairs."""
    n = today_only + cand_only
    if n == 0:
        return None
    tail = sum(comb(n, k) for k in range(0, min(today_only, cand_only) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fov', required=True, help='foveated.py output')
    parser.add_argument('--truth', required=True, help='teacher.py output')
    parser.add_argument('--today', required=True)
    parser.add_argument('--cand', required=True)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--min-rel-h', type=float, default=0.08)
    parser.add_argument('--iou', type=float, default=0.5)
    parser.add_argument('--out')
    args = parser.parse_args()

    with open(os.path.join(args.fov, 'index.json')) as f:
        rows = json.load(f)['samples']
    with open(args.truth) as f:
        truth_boxes = json.load(f)['boxes']

    gates = d.GateConfig(conf_threshold=args.conf, min_relative_height=args.min_rel_h,
                         detect_person=True, detect_car=True, detect_bike=True, detect_animal=False)
    wanted = d.wanted_class_mask(gates)
    models = {arm: d.TfliteModel(path) for arm, path in
              (('today', args.today), ('cand', args.cand))}

    tallies = {arm: defaultdict(Tally) for arm in ARMS}
    coverage = defaultdict(lambda: {'today': 0, 'cand': 0, 'lost_by_cand': 0})
    paired = {'both': 0, 'today_only': 0, 'cand_only': 0, 'neither': 0}
    detections = {arm: {} for arm in ARMS}
    timings = {arm: [] for arm in ARMS}

    for row in rows:
        bgr = cv2.imread(os.path.join(args.fov, row['sample']), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f'cannot read {row["sample"]}')
        png = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tile_w, tile_h = row.get('tile', DEFAULT_TILE)
        truth = [t for t in truth_to_raw(truth_boxes[row['sample']], row['quadrant'], tile_w, tile_h)
                 if t.class_id in wanted]
        light = luma_bucket(row['mean_luma'])
        arm_dets = {}
        for arm in ARMS:
            win_w, win_h = WIN_WH[arm]
            left, top = row['win_' + arm]
            crop = png[top - row['slice_top']:top - row['slice_top'] + win_h]
            started = time.perf_counter()
            # Match production's foveated gate: minRelH scaled by 640/qH so the
            # absolute pixel threshold is the same on the 640 and 480 windows.
            arm_gates = d.GateConfig(conf_threshold=gates.conf_threshold,
                                     min_relative_height=args.min_rel_h * (640.0 / win_h),
                                     detect_person=True, detect_car=True,
                                     detect_bike=True, detect_animal=False)
            dets, _, _ = models[arm].detect(crop, arm_gates)
            timings[arm].append((time.perf_counter() - started) * 1000)
            dets = shifted(dets, left, top)  # tile space, where the truth lives
            arm_dets[arm] = dets
            if dets:
                detections[arm][row['sample']] = [[x.class_id, round(x.confidence, 3), x.x, x.y, x.w, x.h]
                                                  for x in dets]
            gated = []
            for t in truth:
                if not centre_inside(t, left, top, win_w, win_h):
                    continue
                vis = clip_to_window(t, left, top, win_w, win_h)
                if vis is None:
                    continue
                # Production keeps minObjectSize in the same absolute units
                # as the old 640-row foveated crop, so on the 480-row window
                # the threshold is scaled by 640/win_h (SurveillanceEngineGpu
                # minRelH *= 640f/qH on the foveated path).
                effective_min_rel_h = args.min_rel_h * (640.0 / win_h)
                if d.passes_size_gate(t.class_id, vis.w, vis.h, win_w, win_h, effective_min_rel_h):
                    gated.append(vis)
            pairs = match(gated, dets, args.iou)
            matched_ref = {ri for ri, _, _ in pairs}
            matched_cand = {ci for _, ci, _ in pairs}
            for t in gated:
                group = d.class_group(t.class_id)
                for key in det_keys(row['camera'], t, tile_h, light):
                    tallies[arm][(key, group)].ref += 1
            for det in dets:
                group = d.class_group(det.class_id)
                for key in det_keys(row['camera'], det, tile_h, light):
                    tallies[arm][(key, group)].cand += 1
            for ri, ci, overlap in pairs:
                group = d.class_group(gated[ri].class_id)
                ref_keys = det_keys(row['camera'], gated[ri], tile_h, light)
                cand_keys = det_keys(row['camera'], dets[ci], tile_h, light)
                for key in ref_keys:
                    tallies[arm][(key, group)].matched_ref += 1
                for key in cand_keys:
                    tallies[arm][(key, group)].matched_cand += 1
                for key in set(ref_keys) & set(cand_keys):
                    tallies[arm][(key, group)].matched_both += 1
                # Pair-level stats are recorded once, on the reference box's keys.
                for key in ref_keys:
                    tally = tallies[arm][(key, group)]
                    tally.conf_delta.append(dets[ci].confidence - gated[ri].confidence)
                    tally.ious.append(overlap)
            for ri, t in enumerate(gated):
                if ri in matched_ref:
                    continue
                best = best_overlap_conf(t, dets, args.iou)
                for key in det_keys(row['camera'], t, tile_h, light):
                    tallies[arm][(key, d.class_group(t.class_id))].miss_best_conf.append(best)

        # window-geometry cost: ungated truth by centre, either window
        for t in truth:
            group = d.class_group(t.class_id)
            if group not in GROUPS:
                continue
            in_today = centre_inside(t, *row['win_today'], *WIN_WH['today'])
            in_cand = centre_inside(t, *row['win_cand'], *WIN_WH['cand'])
            if in_today:
                coverage[group]['today'] += 1
            if in_cand:
                coverage[group]['cand'] += 1
            if in_today and not in_cand:
                coverage[group]['lost_by_cand'] += 1

        # paired persons: centre inside both windows, visible part passing the
        # stricter (640) gate; each arm is matched against its own visible clip
        shared = []
        for t in truth:
            if t.class_id != d.CLASS_PERSON:
                continue
            if not (centre_inside(t, *row['win_today'], *WIN_WH['today'])
                    and centre_inside(t, *row['win_cand'], *WIN_WH['cand'])):
                continue
            vis_today = clip_to_window(t, *row['win_today'], *WIN_WH['today'])
            if vis_today is None:
                continue
            if not d.passes_size_gate(t.class_id, vis_today.w, vis_today.h,
                                      *WIN_WH['today'], args.min_rel_h):
                continue
            vis_cand = clip_to_window(t, *row['win_cand'], *WIN_WH['cand'])
            if vis_cand is None:
                continue
            # The paired test compares MODEL quality, not crop geometry: an
            # object whose candidate-window-visible part cannot pass the
            # candidate gate is un-detectable by construction, so counting it
            # would attribute a crop loss to the model (adversarial round 3).
            if not d.passes_size_gate(t.class_id, vis_cand.w, vis_cand.h,
                                      *WIN_WH['cand'], args.min_rel_h * (640.0 / WIN_WH['cand'][1])):
                continue
            shared.append((vis_today, vis_cand))
        if shared:
            found_today = {ri for ri, _, _ in
                           match([v for v, _ in shared], arm_dets['today'], args.iou)}
            found_cand = {ri for ri, _, _ in
                          match([v for _, v in shared], arm_dets['cand'], args.iou)}
            for ri in range(len(shared)):
                if ri in found_today and ri in found_cand:
                    paired['both'] += 1
                elif ri in found_today:
                    paired['today_only'] += 1
                elif ri in found_cand:
                    paired['cand_only'] += 1
                else:
                    paired['neither'] += 1

    by_arm = {}
    for arm in ARMS:
        by_key = defaultdict(dict)
        for (key, group), tally in sorted(tallies[arm].items()):
            if group in GROUPS:
                by_key[key][group] = tally.summary()
        by_arm[arm] = by_key
    report = {
        'samples': len(rows), 'min_iou': args.iou,
        'gates': {'conf': args.conf, 'min_rel_h': args.min_rel_h, 'classes': 'person,vehicle,bike'},
        'models': {arm: {'path': m.path, 'input_wh': [m.input_w, m.input_h]} for arm, m in models.items()},
        'coverage_ungated': {g: v for g, v in sorted(coverage.items())},
        'paired_persons_both_windows': paired,
        'mcnemar_p_persons': exact_mcnemar(paired['both'], paired['today_only'], paired['cand_only']),
        'arms': by_arm,
        'detections': detections,
        'mac_latency': {arm: {'n': len(t), 'p50_ms': round(float(np.percentile(t, 50)), 2),
                              'mean_ms': round(float(np.mean(t)), 2)} for arm, t in timings.items()},
    }
    print(f'{len(rows)} samples; gates conf {args.conf}, minRelH {args.min_rel_h}, IoU {args.iou}')
    for arm in ARMS:
        w, h = report['models'][arm]['input_wh']
        print(f'\n== arm {arm} ({w}x{h} window) vs teacher inside its window')
        print(f'{"slice":<24}{"group":<9}{"truth":>6}{"found":>6}{"miss":>6}{"extra":>6}{"recall%":>9}{"prec%":>8}')
        for key, groups in by_arm[arm].items():
            for group, s in groups.items():
                print(f'{key:<24}{group:<9}{s["ref"]:>6}{s["matched"]:>6}{s["misses"]:>6}{s["extras"]:>6}'
                      f'{str(s["recall_vs_ref_pct"]):>9}{str(s["precision_vs_ref_pct"]):>8}')
    print('\nwindow geometry (ungated teacher objects, centre inside):')
    for group, v in sorted(coverage.items()):
        print(f'  {group}: inside 640x640 {v["today"]}, inside 640x480 {v["cand"]}, lost {v["lost_by_cand"]}')
    print(f'\npaired persons inside both windows: {paired}  McNemar p = {report["mcnemar_p_persons"]}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=1)
        print(f'report -> {args.out}')


if __name__ == '__main__':
    main()
