"""Tests for detector.py, the offline mirror of the production detector path.

python3 -I -m pytest tools/yolo/test_detector.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PERSON_GATES = d.GateConfig(conf_threshold=0.25, min_relative_height=0.12, detect_person=True,
                            detect_car=True, detect_bike=True)


def e2e_rows(*rows):
    out = np.zeros((300, 6), dtype=np.float32)
    for i, row in enumerate(rows):
        out[i] = row
    return out


@pytest.mark.parametrize('w,h,size,expected', [
    (320, 240, 640, d.Letterbox(0.0, 80.0, 640, 480)),
    (320, 240, 320, d.Letterbox(0.0, 40.0, 320, 240)),
    (240, 320, 640, d.Letterbox(80.0, 0.0, 480, 640)),
    (1280, 960, 320, d.Letterbox(0.0, 40.0, 320, 240)),
])
def test_letterbox_geometry_matches_kotlin_formula(w, h, size, expected):
    assert d.letterbox_geometry(w, h, size) == expected


def test_normalization_is_float32_division_by_255():
    for value in (0, 1, 114, 128, 254, 255):
        assert d._NORMALIZED[value] == np.float32(value) / np.float32(255)


def test_prepare_input_320_model_pads_without_resizing():
    crop = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    tensor, geom = d.prepare_input(crop, 320)
    assert tensor.shape == (1, 320, 320, 3) and tensor.dtype == np.float32
    assert geom == d.Letterbox(0.0, 40.0, 320, 240)
    np.testing.assert_array_equal(tensor[0, 40:280], d._NORMALIZED[crop])
    assert np.all(tensor[0, :40] == d._NORMALIZED[d.LETTERBOX_PAD])
    assert np.all(tensor[0, 280:] == d._NORMALIZED[d.LETTERBOX_PAD])


def test_prepare_input_640_model_upscales_content_into_letterbox():
    crop = np.full((240, 320, 3), 200, dtype=np.uint8)
    tensor, geom = d.prepare_input(crop, 640)
    assert geom == d.Letterbox(0.0, 80.0, 640, 480)
    assert np.all(tensor[0, 80:560] == d._NORMALIZED[200])
    assert np.all(tensor[0, :80] == d._NORMALIZED[d.LETTERBOX_PAD])


def test_prepare_input_square_at_model_size_is_identity():
    crop = np.random.default_rng(2).integers(0, 256, (640, 640, 3), dtype=np.uint8)
    tensor, geom = d.prepare_input(crop, 640)
    assert geom is None
    np.testing.assert_array_equal(tensor[0], d._NORMALIZED[crop])


def test_parse_pixel_units_letterboxed_box_maps_back_to_crop():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows([100, 180, 300, 480, 0.9, d.CLASS_PERSON])
    dets = d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)
    assert dets == [d.Detection(d.CLASS_PERSON, pytest.approx(0.9), 50, 50, 100, 150)]


def test_parse_normalized_units_give_the_same_box():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows(np.array([100, 180, 300, 480, 0.9 * 640, 0], dtype=np.float32) / 640)
    rows[0, 4], rows[0, 5] = 0.9, d.CLASS_PERSON
    dets = d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)
    assert [(x.x, x.y, x.w, x.h) for x in dets] == [(50, 50, 100, 150)]


def test_parse_320_model_on_mosaic_crop_has_unit_scale():
    geom = d.letterbox_geometry(320, 240, 320)
    rows = e2e_rows([50, 90, 150, 240, 0.8, d.CLASS_PERSON])
    dets = d.parse_end_to_end(rows, 320, 240, geom, 320, PERSON_GATES)
    assert [(x.x, x.y, x.w, x.h) for x in dets] == [(50, 50, 100, 150)]


def test_parse_clips_boxes_into_the_content_area():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows([-10, 20, 700, 600, 0.9, d.CLASS_CAR])
    dets = d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)
    assert [(x.x, x.y, x.w, x.h) for x in dets] == [(0, 0, 320, 240)]


def test_parse_confidence_gate_and_padding_rows():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows([100, 180, 300, 480, 0.24, d.CLASS_PERSON], [100, 180, 300, 480, 0.25, d.CLASS_PERSON])
    dets = d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)
    assert len(dets) == 1 and dets[0].confidence == pytest.approx(0.25)


def test_parse_implausible_classes_need_055():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows([0, 80, 640, 560, 0.54, d.CLASS_TRAIN], [0, 80, 640, 560, 0.55, d.CLASS_BOAT])
    dets = d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)
    assert [x.class_id for x in dets] == [d.CLASS_BOAT]


def test_parse_drops_unwanted_classes():
    geom = d.letterbox_geometry(320, 240, 640)
    gates = d.GateConfig(detect_person=True, detect_car=False, detect_bike=False, detect_animal=False)
    rows = e2e_rows([0, 80, 640, 560, 0.9, d.CLASS_CAR], [0, 80, 640, 560, 0.9, 16],
                    [0, 80, 640, 560, 0.9, d.CLASS_MOTORCYCLE], [0, 80, 640, 560, 0.9, d.CLASS_PERSON])
    assert [x.class_id for x in d.parse_end_to_end(rows, 320, 240, geom, 640, gates)] == [d.CLASS_PERSON]


@pytest.mark.parametrize('class_id,box,passes', [
    # person: height >= 0.12 * 240 = 28.8 px  -> crop px = model px / 2
    (d.CLASS_PERSON, (0, 80, 20, 80 + 58), True),     # 29 px tall
    (d.CLASS_PERSON, (0, 80, 20, 80 + 56), False),    # 28 px tall
    # vehicle: width >= 0.12 * 1.33 * 320 = 51.07 px
    (d.CLASS_CAR, (0, 80, 104, 90), True),            # 52 px wide
    (d.CLASS_CAR, (0, 80, 100, 90), False),           # 50 px wide
    # bike: height >= 0.12 * 0.7 * 240 = 20.16 px
    (d.CLASS_BICYCLE, (0, 80, 10, 80 + 42), True),    # 21 px tall
    (d.CLASS_BICYCLE, (0, 80, 10, 80 + 40), False),   # 20 px tall
])
def test_parse_size_gates_per_class(class_id, box, passes):
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows([*box, 0.9, class_id])
    assert bool(d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)) == passes


def test_parse_rounds_dequantized_class_ids():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows([0, 80, 640, 560, 0.9, 1.9999])
    assert [x.class_id for x in d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)] == [d.CLASS_CAR]


def test_parse_ghost_cap_keeps_first_50():
    geom = d.letterbox_geometry(320, 240, 640)
    rows = e2e_rows(*[[0, 80, 640, 560, 0.9 - i * 0.001, d.CLASS_CAR] for i in range(60)])
    dets = d.parse_end_to_end(rows, 320, 240, geom, 640, PERSON_GATES)
    assert len(dets) == 50 and dets[0].confidence > dets[-1].confidence


def test_class_group_matches_actor_group_of():
    assert d.class_group(0) == d.GROUP_PERSON
    assert [d.class_group(c) for c in (2, 5, 7)] == [d.GROUP_VEHICLE] * 3
    assert [d.class_group(c) for c in (1, 3)] == [d.GROUP_BIKE] * 2
    assert d.class_group(16) == d.GROUP_ANIMAL
    assert [d.class_group(c) for c in (4, 6, 8)] == [d.GROUP_UNKNOWN] * 3


def test_gpu_downscale_blends_the_2x2_block_at_4i_plus_1():
    tile = np.random.default_rng(3).integers(0, 256, (960, 1280, 3), dtype=np.uint8)
    out = d.gpu_downscale_tile(tile)
    assert out.shape == (240, 320, 3)
    for j, i in [(0, 0), (17, 203), (239, 319), (120, 160)]:
        block = tile[4 * j + 1:4 * j + 3, 4 * i + 1:4 * i + 3].astype(np.float64)
        np.testing.assert_array_equal(out[j, i], np.floor(block.mean(axis=(0, 1)) + 0.5).astype(np.uint8))


def test_split_recorded_grid_order_is_front_right_rear_left():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[:2, :2], frame[:2, 2:], frame[2:, :2], frame[2:, 2:] = 1, 2, 3, 4
    assert [int(t[0, 0, 0]) for t in d.split_recorded_grid(frame)] == [1, 2, 3, 4]


def test_dewarp_only_side_cameras():
    crop = np.zeros((240, 320, 3), dtype=np.uint8)
    assert d.dewarp_for_detector(crop, 0) is None
    assert d.dewarp_for_detector(crop, 2) is None
    assert d.dewarp_for_detector(crop, 1).shape == crop.shape
    assert d.dewarp_for_detector(crop, 3).shape == crop.shape


def test_dewarp_center_pixel_is_fixed():
    crop = np.random.default_rng(4).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    np.testing.assert_array_equal(d.dewarp_for_detector(crop, 1)[120, 160], crop[120, 160])


DEWARP_DRIVER = r'''
package com.overdrive.app.surveillance;
public final class DewarpParityDriver {
    public static void main(String[] args) throws Exception {
        byte[] rgb = java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(args[0]));
        byte[] out = FisheyeDewarp.dewarpForDetector(rgb, 320, 240, Integer.parseInt(args[2]));
        java.nio.file.Files.write(java.nio.file.Paths.get(args[1]), out);
    }
}
'''

DETECTION_SHIM = r'''
package com.overdrive.app.ai;
public final class Detection {
    private final int classId, x, y, w, h; private final float confidence;
    public Detection(int classId, float confidence, int x, int y, int w, int h) {
        this.classId = classId; this.confidence = confidence; this.x = x; this.y = y; this.w = w; this.h = h;
    }
    public int getClassId() { return classId; } public float getConfidence() { return confidence; }
    public int getX() { return x; } public int getY() { return y; } public int getW() { return w; } public int getH() { return h; }
}
'''


@pytest.mark.skipif(shutil.which('javac') is None, reason='needs a JDK')
@pytest.mark.parametrize('quadrant', [1, 3])
def test_dewarp_is_byte_identical_to_production_java(quadrant):
    source = os.path.join(REPO, 'app/src/main/java/com/overdrive/app/surveillance/FisheyeDewarp.java')
    crop = np.random.default_rng(5).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        for rel, text in (('com/overdrive/app/surveillance/DewarpParityDriver.java', DEWARP_DRIVER),
                          ('com/overdrive/app/ai/Detection.java', DETECTION_SHIM)):
            path = os.path.join(tmp, 'src', rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                f.write(text)
        classes = os.path.join(tmp, 'classes')
        subprocess.run(['javac', '-d', classes, source,
                        os.path.join(tmp, 'src/com/overdrive/app/surveillance/DewarpParityDriver.java'),
                        os.path.join(tmp, 'src/com/overdrive/app/ai/Detection.java')], check=True)
        src_bin, out_bin = os.path.join(tmp, 'in.rgb'), os.path.join(tmp, 'out.rgb')
        crop.tofile(src_bin)
        subprocess.run(['java', '-cp', classes, 'com.overdrive.app.surveillance.DewarpParityDriver',
                        src_bin, out_bin, str(quadrant)], check=True)
        java_out = np.fromfile(out_bin, dtype=np.uint8).reshape(240, 320, 3)
    np.testing.assert_array_equal(d.dewarp_for_detector(crop, quadrant), java_out)


def test_rectangular_model_with_matching_aspect_needs_no_letterbox():
    assert not d.needs_letterbox(320, 240, 640, 480)
    assert d.needs_letterbox(320, 240, 640, 640)
    assert d.needs_letterbox(640, 640, 640, 480)
    crop = np.full((240, 320, 3), 90, dtype=np.uint8)
    tensor, geom = d.prepare_input(crop, 640, 480)
    assert geom is None and tensor.shape == (1, 480, 640, 3)
    assert np.all(tensor == d._NORMALIZED[90])


def test_rectangular_model_parse_scales_each_axis():
    rows = e2e_rows([100, 100, 300, 400, 0.9, d.CLASS_PERSON])
    dets = d.parse_end_to_end(rows, 320, 240, None, 640, PERSON_GATES, 480)
    assert [(x.x, x.y, x.w, x.h) for x in dets] == [(50, 50, 100, 150)]
    norm = e2e_rows([100 / 640, 100 / 480, 300 / 640, 400 / 480, 0.9, d.CLASS_PERSON])
    dets = d.parse_end_to_end(norm, 320, 240, None, 640, PERSON_GATES, 480)
    assert [(x.x, x.y, x.w, x.h) for x in dets] == [(50, 50, 100, 150)]


def test_square_crop_into_rectangular_model_is_letterboxed_horizontally():
    assert d.letterbox_geometry(640, 640, 640, 480) == d.Letterbox(80.0, 0.0, 480, 480)
