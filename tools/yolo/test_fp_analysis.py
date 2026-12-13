"""Tests for fp_analysis.py.

python3 -I -m pytest tools/yolo/test_fp_analysis.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402
import fp_analysis as fp  # noqa: E402


def det(x=100, y=80, w=40, h=60, conf=0.5, cls=2):
    return d.Detection(cls, conf, x, y, w, h)


def test_motion_filter_empty_grid_fails_open():
    assert fp.motion_filter_pass(det(), np.zeros((8, 10), dtype=bool)) is True
    assert fp.motion_filter_pass(det(), None) is None


def test_motion_filter_requires_nearby_active_block():
    grid = np.zeros((8, 10), dtype=bool)
    grid[0, 0] = True  # far from the box at (100, 80)
    assert fp.motion_filter_pass(det(), grid) is False
    grid[2, 2] = True  # block (64..96, 64..96), adjacent within one-block dilation
    assert fp.motion_filter_pass(det(), grid) is True


def test_motion_filter_bottom_band_fail_safe():
    grid = np.zeros((8, 10), dtype=bool)
    assert fp.motion_filter_pass(det(y=200, h=40), grid) is True


def test_three_stable_vehicle_observations_are_static_notice():
    verdict = fp.track_verdict([det(w=200), det(w=200), det(w=200)])
    assert verdict['static_at_end'] is True
    assert verdict['stable_frames_at_end'] == 2
    assert verdict['peak_severity'] == 'notice'


def test_close_approaching_vehicle_needs_three_observations_for_alert():
    observations = [det(y=50, w=100, h=50), det(y=56, w=116, h=58), det(y=63, w=136, h=68)]
    verdict = fp.track_verdict(observations)
    assert verdict['peak_severity'] == 'alert'
    assert verdict['static_at_end'] is False
    assert fp.track_verdict(observations[:2])['peak_severity'] == 'notice'


def test_large_static_vehicle_never_escalates():
    verdict = fp.track_verdict([det(w=220), det(w=220), det(w=220), det(w=220)])
    assert verdict['peak_severity'] == 'notice'
    assert verdict['baseline_conf_seen'] is True


def test_trace_track_stops_at_first_unmatched_frame():
    target = det(x=100)
    by_frame = {1: [det(x=0)], 2: [det(x=102)], 3: [target], 4: [det(x=101)], 5: [det(x=250)]}
    observations = fp.trace_track(3, target, by_frame)
    assert [(x.x, x.y) for x in observations] == [(102, 80), (100, 80), (101, 80)]


def test_trace_track_keeps_live_track_across_short_gap():
    target = det(x=100)
    by_frame = {1: [det(x=102)], 3: [target], 5: [det(x=101)], 20: [det(x=100)]}
    observations = fp.trace_track(3, target, by_frame, max_gap_frames=8)
    assert len(observations) == 3  # the 17-frame gap exceeds the TTL
    assert [x.x for x in observations] == [102, 100, 101]


def test_det_to_raw_front_is_identity():
    original = det()
    mapped = fp.det_to_raw(original, 0)
    assert (mapped.x, mapped.y, mapped.w, mapped.h) == (original.x, original.y, original.w, original.h)


def test_detections_by_frame_does_not_mix_cameras():
    rows = {
        'e/00001_front.png': {'quadrant': 0},
        'e/00001_right.png': {'quadrant': 1},
        'e/00002_right.png': {'quadrant': 1},
    }
    front, right = det(x=0), det(x=100)
    tracks = {'e/00001_front.png': [front], 'e/00001_right.png': [right], 'e/00002_right.png': [right]}
    by_frame = fp.detections_by_frame(tracks, rows, 1)
    assert by_frame == {1: [right], 2: [right]}


def test_det_to_raw_matches_production_java_golden():
    # The engine maps dewarped-space boxes back to raw mosaic space with
    # FisheyeDewarp.mapDetectionsToSource (JVM-pinned in test_detector.py).
    # Golden here for the (20,20,280,180) adversarial-review example the old
    # 4-corner LUT sampling misread as (32,31,256,162).
    raw = fp.det_to_raw(d.Detection(2, 0.9, 20, 20, 280, 180), 1)
    assert (raw.x, raw.y, raw.w, raw.h) == (25, 17, 270, 188)


def test_det_to_raw_front_camera_is_identity():
    det = d.Detection(2, 0.9, 10, 20, 30, 40)
    assert fp.det_to_raw(det, 0) == det
    assert fp.det_to_raw(det, 2) == det
