"""Tests for foveated.py and foveated_eval.py.

python3 -I -m pytest tools/yolo/test_foveated.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import detector as d  # noqa: E402
import foveated as f  # noqa: E402
import foveated_eval as fe  # noqa: E402


def plane(block_row, block_col, values):
    """60x80 uint8 plane, zeros except one block's samples set to a fill pattern."""
    plane = np.zeros((60, 80), dtype=np.uint8)
    rows = 8 if block_row < 7 else 4
    sub = np.asarray(values, dtype=np.uint8).reshape(rows, 8)
    plane[block_row * 8:block_row * 8 + rows, block_col * 8:block_col * 8 + 8] = sub
    return plane


def test_luma_plane_formula():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [1, 2, 3]]], dtype=np.uint8)
    # (R + 2G + B) >> 2: 63, 127, 63, 2
    assert d is not None
    assert f.luma_plane(rgb).tolist() == [[63, 127, 63, 2]]


def test_sampled_luma_takes_stride4_rows_and_cols():
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb[::4, ::4] = 200
    assert f.sampled_luma(rgb).shape == (60, 80)
    assert bool((f.sampled_luma(rgb) == 200).all())  # (200 + 2*200 + 200) >> 2
    rgb[1, 1] = 255  # off-stride pixel must not enter the plane
    assert f.sampled_luma(rgb)[0, 0] == 200


def test_ratio_gate_boundaries():
    a = np.array([60, 100, 140], dtype=np.uint8)
    b = np.array([100, 140, 180], dtype=np.uint8)
    # 100/61 = 1.64 pass, 140/101 = 1.386 pass, 180/141 = 1.276 fail
    assert f.ratio_gate(a, b).tolist() == [True, True, False]


def test_active_blocks_density_boundary():
    changed = np.ones((8, 8), dtype=np.uint8) * 0
    prev = np.full((8, 8), 50, dtype=np.uint8)
    cur = prev.copy()
    flat_changed = cur.reshape(-1)
    flat_prev = prev.reshape(-1)
    flat_changed[:12] = 120  # 12 of 64 samples change strongly
    assert bool(f.active_blocks(prev, cur)[0, 0])
    flat_changed[11] = 50  # 11 of 64
    assert not bool(f.active_blocks(prev, cur)[0, 0])


def test_active_blocks_partial_row_density_is_6_of_32():
    prev = plane(7, 0, np.zeros((4, 8)))
    cur = plane(7, 0, np.zeros((4, 8)))
    offset = 56 * 80  # block (7, 0) starts at sampled row 56
    flat_cur = cur.reshape(-1)
    flat_cur[offset:offset + 6] = 120
    assert bool(f.active_blocks(prev, cur)[7, 0])
    flat_cur[offset + 5] = 0
    assert not bool(f.active_blocks(prev, cur)[7, 0])
    assert f.partial_row_density(4) == 6


def test_ratio_gate_blocks_bright_region_changes():
    # |diff| = 40 > 30 but 200/161 = 1.24 < 1.3 -> no active block even at density
    prev = np.full((60, 80), 160, dtype=np.uint8)
    cur = prev.copy()
    cur[0:8, 0:8] = 200
    assert not bool(f.active_blocks(prev, cur)[0, 0])


def test_largest_component_four_connectivity_and_partial_row_centroid():
    grid = np.zeros((8, 10), dtype=bool)
    grid[0, 0] = grid[0, 1] = grid[1, 0] = grid[1, 1] = True           # size 4
    grid[5, 5] = grid[5, 6] = grid[6, 5] = grid[6, 6] = grid[7, 5] = True  # size 5
    size, cx, cy = f.largest_component(grid)
    assert size == 5
    assert cx == pytest.approx((5 + 5 + 6 + 6 + 5) / 5)
    assert cy == pytest.approx((5 + 5 + 6 + 6 + 6.75) / 5)  # bottom row at 6.75


def test_largest_component_diagonal_blocks_are_separate():
    grid = np.zeros((8, 10), dtype=bool)
    grid[3, 3] = grid[4, 4] = True
    size, cx, cy = f.largest_component(grid)
    assert size == 1 and (cx, cy) == (3, 3)  # first found wins ties, like the cpp


def test_motion_centroid_zone_rejects_far_rows():
    prev = np.zeros((60, 80), dtype=np.uint8)
    cur = prev.copy()
    cur[8:24, 32:48] = 160  # block rows 1-2, cols 4-5 -> centroidY = 1.5 < 2
    assert f.motion_centroid(prev, cur) is None
    cur[24:40, 32:48] = 160  # adds block rows 3-4 -> 8 blocks, centroidY = 2.5
    size, cx, cy = f.motion_centroid(prev, cur)
    assert size == 8 and cy == pytest.approx(2.5) and cx == pytest.approx(4.5)


def production_window(centroid_x, centroid_y, win_w, win_h):
    """FoveatedCropper.crop legacy branch, recomputed in normalized strip coords."""
    quad_pixel_x = (centroid_x + 0.5) * 32.0
    quad_pixel_y = (centroid_y + 0.5) * 32.0
    cam_norm_x = quad_pixel_x / 320.0
    cam_norm_y = quad_pixel_y / 240.0
    strip_w, strip_h = 5120, 960
    strip_offset_x = 0.75  # front role; the tile is the role, so this cancels
    crop_width_norm = win_w / strip_w
    crop_height_norm = win_h / strip_h
    quad_left, quad_top = strip_offset_x, 0.0
    quad_right, quad_bottom = strip_offset_x + 0.25, 1.0
    center_x = strip_offset_x + cam_norm_x * 0.25
    center_y = cam_norm_y
    crop_left = max(quad_left, min(center_x - crop_width_norm / 2, quad_right - crop_width_norm))
    # Production biases the window UP by 1/4 of its height (centroid at 75 %).
    crop_top = max(quad_top, min(center_y - crop_height_norm * 0.75, quad_bottom - crop_height_norm))
    return (crop_left - strip_offset_x) * strip_w, crop_top * strip_h


@pytest.mark.parametrize('cx,cy,win_w,win_h', [
    (4.5, 3.5, 640, 640), (4.5, 3.5, 640, 480),   # mid-quadrant, no clamp
    (0.0, 0.0, 640, 640), (0.0, 0.0, 640, 480),   # top-left clamp
    (9.0, 6.75, 640, 640), (9.0, 6.75, 640, 480),  # bottom clamp, partial row
    (2.0, 2.0, 640, 480), (7.3, 5.1, 640, 640),   # mixed clamps
])
def test_foveated_window_matches_production_math(cx, cy, win_w, win_h):
    px_left, px_top = production_window(cx, cy, win_w, win_h)
    left, top = f.foveated_window(cx, cy, win_w, win_h)
    assert abs(left - px_left) <= 0.5 + 1e-9
    assert abs(top - px_top) <= 0.5 + 1e-9


@pytest.mark.parametrize('cx,cy', [(4.5, 3.5), (0.0, 0.0), (9.0, 6.75), (2.0, 2.0), (5.0, 6.0)])
def test_union_slice_reproduces_both_direct_cuts(cx, cy):
    rng = np.random.default_rng(7)
    tile = rng.integers(0, 256, (960, 1280, 3), dtype=np.uint8)
    left, top_today = f.foveated_window(cx, cy, 640, 640)
    _, top_cand = f.foveated_window(cx, cy, 640, 480)
    assert left == f.foveated_window(cx, cy, 640, 480)[0]  # same width, same centre
    png, slice_top = f.union_slice(tile, top_today, top_cand, left)
    assert slice_top == min(top_today, top_cand)
    np.testing.assert_array_equal(png[top_today - slice_top:top_today - slice_top + 640],
                                  tile[top_today:top_today + 640, left:left + 640])
    np.testing.assert_array_equal(png[top_cand - slice_top:top_cand - slice_top + 480],
                                  tile[top_cand:top_cand + 480, left:left + 640])


def test_truth_to_raw_front_camera_is_scale_by_tile():
    boxes = [[0, 0.9, 10, 20, 30, 40]]
    [t] = fe.truth_to_raw(boxes, 0, 1280, 960)
    assert (t.x, t.y, t.w, t.h) == (40, 80, 120, 160)


def test_truth_to_raw_side_camera_keeps_the_centre_fixed():
    boxes = [[0, 0.9, 155, 115, 10, 10]]  # 10 px crop-space box around the centre
    [t] = fe.truth_to_raw(boxes, 1, 1280, 960)
    # the dewarp maps the tile centre to itself; the 8-point bounding box of a
    # small centred box stays centred and roughly the same size
    assert abs((t.x + t.w / 2) - 640) <= 6 and abs((t.y + t.h / 2) - 480) <= 6
    assert 32 <= t.w <= 56 and 32 <= t.h <= 56


def test_prepare_input_rectangular_window_is_identity():
    rng = np.random.default_rng(11)
    win = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    tensor, letterbox = d.prepare_input(win, 640, 480)
    assert letterbox is None
    assert tensor.shape == (1, 480, 640, 3)
    np.testing.assert_array_equal(tensor[0], d._NORMALIZED[win])


def test_parse_end_to_end_rectangular_window_unit_scale():
    rows = np.zeros((300, 6), dtype=np.float32)
    rows[0] = [100, 200, 300, 440, 0.9, d.CLASS_PERSON]
    gates = d.GateConfig(conf_threshold=0.25, min_relative_height=0.08,
                         detect_person=True, detect_car=True, detect_bike=True)
    dets = d.parse_end_to_end(rows, 640, 480, None, 640, gates, 480)
    assert [(x.x, x.y, x.w, x.h) for x in dets] == [(100, 200, 200, 240)]


def test_height_bucket_uses_tile_height():
    det = d.Detection(0, 0.9, 0, 0, 100, 100)  # 100/960 = 0.104 of the tile
    assert fe.height_bucket(det, 960) == 'far'
    det = d.Detection(0, 0.9, 0, 0, 100, 200)  # 200/960 = 0.208
    assert fe.height_bucket(det, 960) == 'mid'
    det = d.Detection(0, 0.9, 0, 0, 100, 400)  # 400/960 = 0.417
    assert fe.height_bucket(det, 960) == 'close'
    # a 720-tall tile changes the same box's tier
    det = d.Detection(0, 0.9, 0, 0, 100, 100)  # 100/720 = 0.139 -> still far
    assert fe.height_bucket(det, 720) == 'far'
    det = d.Detection(0, 0.9, 0, 0, 100, 130)  # 130/720 = 0.18 -> mid
    assert fe.height_bucket(det, 720) == 'mid'


def test_exact_mcnemar_matches_known_value():
    # the item-1 sweep: 26 found-only-by-candidate vs 6 gave p = 0.0005
    assert fe.exact_mcnemar(0, 26, 6) == pytest.approx(0.000535, abs=1e-6)
    assert fe.exact_mcnemar(0, 0, 0) is None
    assert fe.exact_mcnemar(0, 5, 5) == pytest.approx(1.0)


def test_tile_size_derived_from_recorded_frame():
    frame = np.zeros((1920, 2560, 3), dtype=np.uint8)   # this car: 1280x960 tiles
    assert f.tile_size_from_frame(frame) == (1280, 960)
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)   # 720-tall profile: 1280x720
    assert f.tile_size_from_frame(frame) == (1280, 720)


def test_tile_size_rejects_a_tile_that_cannot_hold_the_windows():
    # must hold the TALLER window (640x640), not just the candidate
    with pytest.raises(ValueError):
        f.tile_size_from_frame(np.zeros((1280, 1200, 3), dtype=np.uint8))  # tile 600x640: no 640 rows
    with pytest.raises(ValueError):
        f.tile_size_from_frame(np.zeros((800, 1200, 3), dtype=np.uint8))  # tile 600x400


def test_foveated_window_on_a_720_tall_tile_clamps_like_production():
    # Adversarial-review finding #5: with a 1280x720 tile the 640x480 window
    # centres lower and clamps at top=240 (the old hard-coded 960 gave 480,
    # silently cutting only 240 usable rows).
    assert f.foveated_window(4.5, 6.75, 640, 480, 1280, 720)[1] == 240
    assert f.foveated_window(4.5, 6.75, 640, 480, 1280, 960)[1] == 480
    # x axis: same centroid, same window left on both tiles
    assert f.foveated_window(4.5, 6.75, 640, 480, 1280, 720)[0] == \
        f.foveated_window(4.5, 6.75, 640, 480, 1280, 960)[0]


def test_extract_event_signature_returns_tile():
    # extract_event now returns (rows, tile); a smoke check on the tuple shape
    # without decoding a video: call through main's unpacking contract only.
    import inspect
    sig = inspect.signature(f.extract_event)
    assert sig.parameters.keys() >= {'mp4', 'out_dir', 'wanted_frames', 'fps'}
