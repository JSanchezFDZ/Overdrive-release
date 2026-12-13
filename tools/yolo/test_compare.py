"""Tests for compare.py's matching and scoring.

python3 -I -m pytest tools/yolo/test_compare.py
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compare as c  # noqa: E402
import detector as d  # noqa: E402
import foveated_eval as fe  # noqa: E402


def det(cls, conf, x, y, w, h):
    return d.Detection(cls, conf, x, y, w, h)


def test_iou_identical_disjoint_and_half():
    a = det(0, 0.9, 0, 0, 10, 10)
    assert c.iou(a, a) == 1.0
    assert c.iou(a, det(0, 0.9, 20, 20, 10, 10)) == 0.0
    assert c.iou(a, det(0, 0.9, 5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_match_is_one_to_one_and_prefers_confident_reference():
    ref = [det(2, 0.5, 0, 0, 10, 10), det(2, 0.9, 1, 0, 10, 10)]
    cand = [det(2, 0.8, 1, 0, 10, 10)]
    pairs = c.match(ref, cand, 0.5)
    assert [(ri, ci) for ri, ci, _ in pairs] == [(1, 0)]


def test_match_requires_same_class_group():
    assert c.match([det(0, 0.9, 0, 0, 10, 10)], [det(2, 0.9, 0, 0, 10, 10)], 0.5) == []
    # car and truck are the same group
    assert len(c.match([det(2, 0.9, 0, 0, 10, 10)], [det(7, 0.9, 0, 0, 10, 10)], 0.5)) == 1


def test_compare_counts_misses_extras_and_events():
    rows = [{'crop': 'e1/0_front.png', 'event': 'e1', 'camera': 'front', 'mean_luma': 120}]
    ref = [([det(0, 0.9, 0, 0, 10, 40), det(2, 0.8, 50, 50, 60, 30)], [])]
    cand = [([det(2, 0.7, 50, 50, 60, 30), det(1, 0.6, 200, 100, 10, 30)],
             [det(0, 0.1, 0, 0, 10, 40)])]
    result = c.compare(rows, ref, cand, 0.5)
    person = result['by_key']['all']['person']
    vehicle = result['by_key']['all']['vehicle']
    assert (person['ref'], person['matched'], person['misses']) == (1, 0, 1)
    assert person['miss_best_low_conf'] == [0.1]
    assert (vehicle['matched'], vehicle['recall_vs_ref_pct'], vehicle['conf_delta_median']) == (1, 100.0, -0.1)
    assert result['by_key']['all']['bike']['extras'] == 1
    assert result['event_level_differences'] == {'e1': {'ref': ['person', 'vehicle'], 'cand': ['bike', 'vehicle']}}


def test_load_truth_applies_class_and_size_gates(tmp_path):
    rows = [{'crop': 'e1/0_front.png'}]
    boxes = {'e1/0_front.png': [[0, 0.9, 0, 0, 10, 40], [0, 0.9, 0, 0, 10, 10], [16, 0.9, 0, 0, 50, 50]]}
    path = tmp_path / 'truth.json'
    path.write_text(json.dumps({'boxes': boxes}))
    gates = d.GateConfig(min_relative_height=0.08, detect_person=True, detect_car=True, detect_bike=True)
    (dets, _), = c.load_truth(str(path), rows, gates)
    assert dets == [det(0, 0.9, 0, 0, 10, 40)]  # 10 px person < 0.08*240, dog not wanted


def test_height_buckets_follow_actor_tracker_tiers():
    assert [c.height_bucket(det(0, 0.9, 0, 0, 10, h)) for h in (35, 36, 84, 143, 144, 240)] == \
        ['far', 'mid', 'close', 'close', 'very_close', 'very_close']


def test_compare_slices_by_reference_box_height():
    rows = [{'crop': 'e1/0_left.png', 'event': 'e1', 'camera': 'left', 'mean_luma': 120}]
    ref = [([det(0, 0.9, 0, 0, 40, 150), det(0, 0.9, 200, 0, 10, 40)], [])]
    cand = [([det(0, 0.8, 0, 0, 40, 150)], [])]
    by_key = c.compare(rows, ref, cand, 0.5)['by_key']
    assert by_key['height:very_close']['person']['recall_vs_ref_pct'] == 100.0
    assert by_key['camera:left|height:mid']['person']['misses'] == 1


def test_matched_pair_spanning_two_buckets_never_going_negative():
    # Adversarial-review finding #4: a pair whose boxes land in different
    # height buckets must not produce a phantom extra in one bucket and a
    # phantom miss in the other. The Codex example: ref h=90 (close), cand
    # h=80 (mid), IoU 0.889 -> matched.
    rows = [{'crop': 'e1/0_front.png', 'event': 'e1', 'camera': 'front', 'mean_luma': 120}]
    ref = [([det(0, 0.9, 0, 0, 100, 90)], [])]
    cand = [([det(0, 0.8, 0, 0, 100, 80)], [])]
    by_key = c.compare(rows, ref, cand, 0.5)['by_key']
    close = by_key['height:close']['person']   # the reference box's bucket
    mid = by_key['height:mid']['person']       # the candidate box's bucket
    assert (close['ref'], close['cand'], close['matched_ref'], close['matched_cand']) == (1, 0, 1, 0)
    assert (close['misses'], close['extras']) == (0, 0)
    assert (mid['ref'], mid['cand'], mid['matched_ref'], mid['matched_cand']) == (0, 1, 0, 1)
    assert (mid['misses'], mid['extras']) == (0, 0)
    assert (close['recall_vs_ref_pct'], close['precision_vs_ref_pct']) == (100.0, None)
    assert (mid['recall_vs_ref_pct'], mid['precision_vs_ref_pct']) == (None, 100.0)
    # global slice still sees exactly one matched pair
    alls = by_key['all']['person']
    assert (alls['ref'], alls['cand'], alls['matched']) == (1, 1, 1)
    assert alls['extras'] == 0 and alls['misses'] == 0


def test_matched_pair_conf_stats_recorded_once():
    # conf_delta/ious belong to the pair, not to each bucket: only the
    # reference box's buckets carry them.
    rows = [{'crop': 'e1/0_front.png', 'event': 'e1', 'camera': 'front', 'mean_luma': 120}]
    ref = [([det(0, 0.9, 0, 0, 100, 90)], [])]
    cand = [([det(0, 0.8, 0, 0, 100, 80)], [])]
    by_key = c.compare(rows, ref, cand, 0.5)['by_key']
    stats = [by_key[k]['person']['conf_delta_median'] for k in ('height:close', 'height:mid', 'all')]
    assert stats == [-0.1, None, -0.1]  # conf only on the reference box's buckets
    assert by_key['all']['person']['iou_median'] == 0.889


def test_tally_equal_bucket_pair_keeps_legacy_matched():
    # Same-bucket pair: matched_ref == matched_cand, matched (the legacy key)
    # and the agreement math read exactly like the pre-fix counter.
    t = c.Tally()
    t.ref = t.cand = t.matched_ref = t.matched_cand = t.matched_both = 1
    s = t.summary()
    assert (s['matched'], s['misses'], s['extras']) == (1, 0, 0)
    assert s['agreement_pct'] == 100.0


def test_cross_bucket_agreement_counts_only_wholly_in_bucket_pairs():
    # Round-3 finding: two people swapping height buckets (ref 35/36, cand
    # 36/35) both match, but NO pair lives wholly in one bucket, so far/mid
    # must show matched=0 and agreement 0 -- min(matched_ref, matched_cand)
    # used to credit one DIFFERENT pair per bucket as a match.
    rows = [{'crop': 'e1/0_front.png', 'event': 'e1', 'camera': 'front', 'mean_luma': 120}]
    ref = [([det(0, 0.9, 0, 0, 20, 35), det(0, 0.8, 100, 0, 20, 36)], [])]
    cand = [([det(0, 0.85, 0, 0, 20, 36), det(0, 0.75, 100, 0, 20, 35)], [])]
    by_key = c.compare(rows, ref, cand, 0.5)['by_key']
    far = by_key['height:far']['person']
    mid = by_key['height:mid']['person']
    alls = by_key['all']['person']
    assert (far['matched_ref'], far['matched_cand'], far['matched']) == (1, 1, 0)
    assert far['agreement_pct'] == 0.0
    assert (mid['matched_ref'], mid['matched_cand'], mid['matched']) == (1, 1, 0)
    assert mid['agreement_pct'] == 0.0
    assert alls['matched'] == 2 and alls['agreement_pct'] == 100.0
    # misses/extras stay per-side coherent
    assert (far['misses'], far['extras'], mid['misses'], mid['extras']) == (0, 0, 0, 0)


def test_paired_gate_applies_to_both_arms():
    # Round-3 finding on foveated_eval: the McNemar shared set gated only on
    # the today-visible clip; an object whose candidate-visible part fails
    # the candidate gate got counted and could show as today_only although
    # the candidate cannot possibly detect it.
    t = d.Detection(0, 0.9, 320, 688, 40, 60)  # centre 718: inside [160,800) and [240,720)
    vis_today = fe.clip_to_window(t, 0, 160, 640, 640)
    vis_cand = fe.clip_to_window(t, 0, 240, 640, 480)
    assert vis_today is not None and vis_cand is not None
    assert d.passes_size_gate(0, vis_today.w, vis_today.h, 640, 640, 0.08)
    assert not d.passes_size_gate(0, vis_cand.w, vis_cand.h, 640, 480, 0.08)  # 32/480 = 6.67% < 8%
    # the shared-set construction in foveated_eval.main rejects it:
    shared_kept = vis_cand is not None and d.passes_size_gate(
        t.class_id, vis_cand.w, vis_cand.h, 640, 480, 0.08)
    assert not shared_kept
