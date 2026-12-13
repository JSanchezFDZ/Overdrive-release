"""Tests for fp_analysis.py.

python3 -I -m pytest tools/yolo/test_fp_analysis.py
"""
import os
import pytest
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402
import fp_analysis as fp  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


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


TRACK_DRIVER = r'''
package com.overdrive.app.surveillance;
public final class TrackParityDriver {
    public static void main(String[] args) throws Exception {
        java.util.List<String> lines = java.nio.file.Files.readAllLines(java.nio.file.Paths.get(args[0]));
        ActorTracker t = new ActorTracker();
        int frame = 0;
        for (String line : lines) {
            if (line.equals("NEW")) { t = new ActorTracker(); frame = 0; continue; }
            String[] p = line.trim().split("\\s+");
            java.util.List<com.overdrive.app.ai.Detection> dets = java.util.List.of(
                new com.overdrive.app.ai.Detection(2, .8f, Integer.parseInt(p[0]),
                    Integer.parseInt(p[1]), Integer.parseInt(p[2]), Integer.parseInt(p[3])));
            for (Actor a : t.update(dets, 0, 320, 240, 1000L, 1000L + (frame + 1) * 500L)) {
                System.out.println("frame " + frame + " " + a.peakSeverity);
            }
            frame++;
        }
    }
}
'''

# Sequences pinned from the adversarial review: codex_example ALERTs in the
# real Java only when the centroid uses INTEGER division (ActorTracker
# qcy = qy + qh / 2); approaching_close alerts either way; static and single
# and receding tracks stay NOTICE.
PARITY_SEQUENCES = [
    [(100, 50, 120, 41), (100, 51, 130, 44), (100, 51, 140, 48)],
    [(100, 50, 100, 50), (100, 56, 116, 58), (100, 63, 136, 68)],
    [(50, 50, 200, 100)] * 4,
    [(100, 50, 121, 43), (100, 51, 131, 45), (100, 51, 141, 49)],
    [(100, 50, 120, 41)],
    [(100, 100, 200, 100), (100, 60, 180, 90), (100, 30, 160, 80)],
]


@pytest.mark.skipif(shutil.which('javac') is None, reason='needs a JDK')
def test_track_verdict_peak_severity_matches_production_java():
    import test_detector
    source_dir = os.path.join(REPO, 'app/src/main/java/com/overdrive/app/surveillance')
    with tempfile.TemporaryDirectory() as tmp:
        for rel, text in (('com/overdrive/app/surveillance/TrackParityDriver.java', TRACK_DRIVER),
                          ('com/overdrive/app/ai/Detection.java', test_detector.DETECTION_SHIM)):
            path = os.path.join(tmp, 'src', rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as fh:
                fh.write(text)
        classes = os.path.join(tmp, 'classes')
        subprocess.run(['javac', '-d', classes,
                        os.path.join(source_dir, 'ActorTracker.java'),
                        os.path.join(source_dir, 'Actor.java'),
                        os.path.join(source_dir, 'SeverityClassifier.java'),
                        os.path.join(tmp, 'src/com/overdrive/app/surveillance/TrackParityDriver.java'),
                        os.path.join(tmp, 'src/com/overdrive/app/ai/Detection.java')], check=True)
        seq_file = os.path.join(tmp, 'seq.txt')
        with open(seq_file, 'w') as fh:
            for boxes in PARITY_SEQUENCES:
                fh.write('NEW\n')
                for x, y, w, h in boxes:
                    fh.write(f'{x} {y} {w} {h}\n')
        out = os.path.join(tmp, 'out.txt')
        subprocess.run(['java', '-cp', classes, 'com.overdrive.app.surveillance.TrackParityDriver',
                        seq_file], check=True, stdout=open(out, 'w'))
        java_frames = [line.split()[-1] for line in open(out) if line.startswith('frame ')]
    assert len(java_frames) == sum(len(s) for s in PARITY_SEQUENCES)
    index = 0
    for boxes in PARITY_SEQUENCES:
        for i in range(len(boxes)):
            verdict = fp.track_verdict([d.Detection(2, 0.8, x, y, w, h) for x, y, w, h in boxes[:i + 1]])
            assert verdict['peak_severity'].upper() == java_frames[index], \
                (index, verdict['peak_severity'], java_frames[index])
            index += 1
