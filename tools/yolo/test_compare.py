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
