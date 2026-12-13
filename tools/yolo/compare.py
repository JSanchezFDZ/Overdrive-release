"""Compares candidate detector models against a reference on the mosaic-crop dataset.

Runs every crop from frames.py through the production mirror (side-camera
dewarp, letterbox, end-to-end parse, size and class gates) once per model, then
matches candidate boxes to reference boxes (same class group, IoU >= --iou).
With no human labels, the reference model's output is the yardstick: a
reference box with no match is a candidate miss, a candidate box with no
match is a candidate extra.

python3 -I compare.py --crops DIR --ref A.tflite --cand B.tflite [--cand C.tflite]
                      [--conf 0.25] [--min-rel-h 0.08] [--limit N] [--out report.json]
python3 -I compare.py --crops DIR --truth teacher.json --ref A.tflite --cand B.tflite ...

With --truth (teacher.py output) every model, the reference included, is scored
against those boxes instead, after the same class and size gates the models get.

Defaults follow this car's config: conf 0.25, minObjectSize 0.08, person, car
and bike on, animal off, detection zone normal.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402

GROUPS = (d.GROUP_PERSON, d.GROUP_VEHICLE, d.GROUP_BIKE)
NEAR_MISS_CONF = 0.05


# ActorTracker proximity tiers by box height / tile height (PROX_MID, PROX_CLOSE, PROX_VERY_CLOSE).
HEIGHT_BUCKETS = ((0.60, 'very_close'), (0.35, 'close'), (0.15, 'mid'), (0.0, 'far'))


def height_bucket(det, tile_h=240):
    rel = det.h / tile_h
    return next(name for floor, name in HEIGHT_BUCKETS if rel >= floor)


def det_keys(row_keys, camera, det):
    bucket = height_bucket(det)
    return (*row_keys, f'height:{bucket}', f'camera:{camera}|height:{bucket}')


def luma_bucket(mean_luma):
    return 'dark' if mean_luma < 60 else 'dim' if mean_luma < 110 else 'bright'


def iou(a, b):
    ax2, ay2, bx2, by2 = a.x + a.w, a.y + a.h, b.x + b.w, b.y + b.h
    iw = max(0, min(ax2, bx2) - max(a.x, b.x))
    ih = max(0, min(ay2, by2) - max(a.y, b.y))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def match(ref, cand, min_iou):
    """Greedy one-to-one matching, highest reference confidence first, same class group only."""
    pairs, used = [], set()
    for ri in sorted(range(len(ref)), key=lambda i: -ref[i].confidence):
        group = d.class_group(ref[ri].class_id)
        best, best_iou = None, min_iou
        for ci, c in enumerate(cand):
            if ci in used or d.class_group(c.class_id) != group:
                continue
            overlap = iou(ref[ri], c)
            if overlap >= best_iou:
                best, best_iou = ci, overlap
        if best is not None:
            used.add(best)
            pairs.append((ri, best, best_iou))
    return pairs


def best_overlap_conf(det, candidates, min_iou):
    group = d.class_group(det.class_id)
    scores = [c.confidence for c in candidates if d.class_group(c.class_id) == group and iou(det, c) >= min_iou]
    return max(scores) if scores else 0.0


class Tally:
    def __init__(self):
        self.ref = self.cand = 0
        # Matched pairs are counted on EACH side's own bucket: a pair whose
        # boxes land in different height buckets contributes matched_ref to
        # the reference bucket and matched_cand to the candidate bucket, so
        # misses = ref - matched_ref >= 0 and extras = cand - matched_cand
        # in every bucket (adversarial-review finding #4). matched_both
        # counts only pairs whose BOTH boxes live in this bucket; it is the
        # honest intersection for agreement/union -- min(matched_ref,
        # matched_cand) would credit DIFFERENT pairs as one match
        # (adversarial-review round 3).
        self.matched_ref = self.matched_cand = self.matched_both = 0
        self.conf_delta, self.ious, self.miss_best_conf = [], [], []

    def summary(self):
        def pct(num, den):
            return None if den == 0 else round(100.0 * num / den, 2)
        union = self.ref + self.cand - self.matched_both
        return {
            'ref': self.ref, 'cand': self.cand, 'matched': self.matched_both,
            'matched_ref': self.matched_ref, 'matched_cand': self.matched_cand,
            'misses': self.ref - self.matched_ref, 'extras': self.cand - self.matched_cand,
            'recall_vs_ref_pct': pct(self.matched_ref, self.ref),
            'precision_vs_ref_pct': pct(self.matched_cand, self.cand),
            'agreement_pct': pct(self.matched_both, union),
            'conf_delta_median': round(float(np.median(self.conf_delta)), 4) if self.conf_delta else None,
            'conf_delta_mean': round(float(np.mean(self.conf_delta)), 4) if self.conf_delta else None,
            'iou_median': round(float(np.median(self.ious)), 3) if self.ious else None,
            'miss_best_low_conf': [round(x, 3) for x in sorted(self.miss_best_conf, reverse=True)],
        }


def load_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f'cannot read {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def detector_input(crop_rgb, quadrant):
    dewarped = d.dewarp_for_detector(crop_rgb, quadrant)
    return crop_rgb if dewarped is None else dewarped


def run(crops_dir, rows, models, gates, low_gates):
    results = {name: [] for name in models}
    timings = {name: [] for name in models}
    for row in rows:
        rgb = detector_input(load_rgb(os.path.join(crops_dir, row['crop'])), row['quadrant'])
        for name, model in models.items():
            started = time.perf_counter()
            dets, raw, letterbox = model.detect(rgb, gates)
            timings[name].append((time.perf_counter() - started) * 1000)
            h, w = rgb.shape[:2]
            low = d.parse_end_to_end(raw, w, h, letterbox, model.input_w, low_gates, model.input_h)
            results[name].append((dets, low))
    return results, timings


def compare(rows, ref_results, cand_results, min_iou):
    tallies = defaultdict(Tally)
    events = defaultdict(lambda: {'ref': set(), 'cand': set()})
    disagreements = []
    for row, (ref, ref_low), (cand, cand_low) in zip(rows, ref_results, cand_results):
        keys = ('all', f'camera:{row["camera"]}', f'light:{luma_bucket(row["mean_luma"])}')
        pairs = match(ref, cand, min_iou)
        matched_ref = {ri for ri, _, _ in pairs}
        matched_cand = {ci for _, ci, _ in pairs}
        camera = row['camera']
        for det in ref:
            group = d.class_group(det.class_id)
            events[row['event']]['ref'].add(group)
            for key in det_keys(keys, camera, det):
                tallies[(key, group)].ref += 1
        for det in cand:
            group = d.class_group(det.class_id)
            events[row['event']]['cand'].add(group)
            for key in det_keys(keys, camera, det):
                tallies[(key, group)].cand += 1
        for ri, ci, overlap in pairs:
            group = d.class_group(ref[ri].class_id)
            ref_keys = det_keys(keys, camera, ref[ri])
            cand_keys = det_keys(keys, camera, cand[ci])
            for key in ref_keys:
                tallies[(key, group)].matched_ref += 1
            for key in cand_keys:
                tallies[(key, group)].matched_cand += 1
            for key in set(ref_keys) & set(cand_keys):
                tallies[(key, group)].matched_both += 1
            # Pair-level stats are recorded once, on the reference box's buckets.
            for key in ref_keys:
                tally = tallies[(key, group)]
                tally.conf_delta.append(cand[ci].confidence - ref[ri].confidence)
                tally.ious.append(overlap)
        for ri, det in enumerate(ref):
            if ri in matched_ref:
                continue
            best = best_overlap_conf(det, cand_low, min_iou)
            group = d.class_group(det.class_id)
            for key in det_keys(keys, camera, det):
                tallies[(key, group)].miss_best_conf.append(best)
            disagreements.append({'crop': row['crop'], 'kind': 'miss', 'class': det.class_id,
                                  'ref_conf': round(det.confidence, 3), 'cand_best_low_conf': round(best, 3),
                                  'box': [det.x, det.y, det.w, det.h]})
        for ci, det in enumerate(cand):
            if ci in matched_cand:
                continue
            best = best_overlap_conf(det, ref_low, min_iou)
            disagreements.append({'crop': row['crop'], 'kind': 'extra', 'class': det.class_id,
                                  'cand_conf': round(det.confidence, 3), 'ref_best_low_conf': round(best, 3),
                                  'box': [det.x, det.y, det.w, det.h]})
    by_key = defaultdict(dict)
    for (key, group), tally in sorted(tallies.items()):
        if group in GROUPS:
            by_key[key][group] = tally.summary()
    event_diffs = {name: {'ref': sorted(v['ref'] & set(GROUPS)), 'cand': sorted(v['cand'] & set(GROUPS))}
                   for name, v in sorted(events.items()) if (v['ref'] & set(GROUPS)) != (v['cand'] & set(GROUPS))}
    return {'by_key': by_key, 'event_level_differences': event_diffs,
            'events_compared': len(events), 'disagreements': disagreements}


def load_truth(path, rows, gates):
    """teacher.py boxes as gated Detections, one (dets, dets) pair per row."""
    with open(path) as f:
        boxes = json.load(f)['boxes']
    wanted = d.wanted_class_mask(gates)
    results = []
    for row in rows:
        dets = [d.Detection(c, conf, x, y, w, h) for c, conf, x, y, w, h in boxes[row['crop']]
                if c in wanted and d.passes_size_gate(c, w, h, 320, 240, gates.min_relative_height)]
        results.append((dets, dets))
    return results


def latency_summary(values):
    arr = np.asarray(values)
    return {'n': int(arr.size), 'p50_ms': round(float(np.percentile(arr, 50)), 2),
            'p90_ms': round(float(np.percentile(arr, 90)), 2), 'mean_ms': round(float(arr.mean()), 2)}


def print_summary(report):
    for cand, result in report['candidates'].items():
        print(f'\n== {cand} vs {report["reference"]} (IoU >= {report["min_iou"]})')
        print(f'{"slice":<18}{"group":<9}{"ref":>6}{"cand":>6}{"match":>6}{"miss":>6}{"extra":>6}'
              f'{"recall%":>9}{"prec%":>8}{"agree%":>8}{"dconf":>8}')
        for key, groups in result['by_key'].items():
            for group, s in groups.items():
                print(f'{key:<18}{group:<9}{s["ref"]:>6}{s["cand"]:>6}{s["matched"]:>6}{s["misses"]:>6}'
                      f'{s["extras"]:>6}{str(s["recall_vs_ref_pct"]):>9}{str(s["precision_vs_ref_pct"]):>8}{str(s["agreement_pct"]):>8}'
                      f'{str(s["conf_delta_median"]):>8}')
        print(f'event-level differences: {len(result["event_level_differences"])} of {result["events_compared"]}')
        for event, diff in result['event_level_differences'].items():
            print(f'  {event}: ref={diff["ref"]} cand={diff["cand"]}')
    print('\nMac latency (1 thread, preprocessing + inference + parse):')
    for name, s in report['mac_latency'].items():
        print(f'  {name}: {s}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--crops', required=True)
    parser.add_argument('--ref', required=True)
    parser.add_argument('--cand', action='append', required=True)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--min-rel-h', type=float, default=0.08)
    parser.add_argument('--iou', type=float, default=0.5)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--truth', help='teacher.py output; score every model against it')
    parser.add_argument('--out')
    args = parser.parse_args()

    with open(os.path.join(args.crops, 'index.json')) as f:
        rows = json.load(f)['crops']
    if args.limit:
        rows = rows[:args.limit]
    gates = d.GateConfig(conf_threshold=args.conf, min_relative_height=args.min_rel_h,
                         detect_person=True, detect_car=True, detect_bike=True, detect_animal=False)
    low_gates = d.GateConfig(conf_threshold=NEAR_MISS_CONF, min_relative_height=0.0,
                             detect_person=True, detect_car=True, detect_bike=True, detect_animal=False)
    paths = {os.path.basename(p): p for p in [args.ref, *args.cand]}
    if len(paths) != 1 + len(args.cand):
        raise SystemExit('model file names must be distinct')
    models = {name: d.TfliteModel(path) for name, path in paths.items()}
    results, timings = run(args.crops, rows, models, gates, low_gates)

    ref_name = os.path.basename(args.ref)
    if args.truth:
        truth = load_truth(args.truth, rows, gates)
        scored = {name: compare(rows, truth, results[name], args.iou) for name in models}
        ref_name = f'truth:{os.path.basename(args.truth)}'
    else:
        scored = {os.path.basename(c): compare(rows, results[ref_name], results[os.path.basename(c)], args.iou)
                  for c in args.cand}
    detections = {name: {row['crop']: [[x.class_id, round(x.confidence, 3), x.x, x.y, x.w, x.h] for x in dets]
                         for row, (dets, _) in zip(rows, per_crop) if dets}
                  for name, per_crop in results.items()}
    report = {
        'reference': ref_name, 'crops': len(rows), 'min_iou': args.iou,
        'height_buckets': 'box height / 240: far < 0.15 <= mid < 0.35 <= close < 0.60 <= very_close; '
                          'every box counts in its own bucket and a matched pair contributes '
                          'matched_ref to the reference bucket and matched_cand to the candidate '
                          'bucket, so misses and extras never go negative (pair conf/IoU stats '
                          'once, on the reference bucket)',
        'gates': {'conf': args.conf, 'min_rel_h': args.min_rel_h, 'classes': 'person,vehicle,bike'},
        'models': {name: {'path': m.path, 'input_wh': [m.input_w, m.input_h]} for name, m in models.items()},
        'mac_latency': {name: latency_summary(t) for name, t in timings.items()},
        'candidates': scored,
        'detections': detections,
    }
    print_summary(report)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=1)
        print(f'\nreport -> {args.out}')


if __name__ == '__main__':
    main()
