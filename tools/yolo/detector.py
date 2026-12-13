"""Offline mirror of the production YOLO detector path, for evaluation on a desktop.

Every function names the production code it mirrors. Arithmetic that decides a
pixel or a box edge is done in float32, in the same order as the Java/Kotlin
source, so results match the device bit for bit where the source is pure Java
(FisheyeDewarp) and to within one bilinear rounding step where Android's
Bitmap scaler is involved (letterbox resize).
"""
from dataclasses import dataclass

import cv2
import numpy as np

F32 = np.float32

# YoloDetector.kt companion object
LETTERBOX_PAD = 114
CLASS_PERSON, CLASS_BICYCLE, CLASS_CAR, CLASS_MOTORCYCLE = 0, 1, 2, 3
CLASS_AIRPLANE, CLASS_BUS, CLASS_TRAIN, CLASS_TRUCK, CLASS_BOAT = 4, 5, 6, 7, 8
CLASS_BIRD, CLASS_GIRAFFE = 14, 23
IMPLAUSIBLE_CLASSES = (CLASS_TRAIN, CLASS_BOAT, CLASS_AIRPLANE)
VEHICLE_CLASSES = (CLASS_CAR, CLASS_BUS, CLASS_TRUCK, CLASS_TRAIN, CLASS_BOAT, CLASS_AIRPLANE)

# Actor.groupOf (surveillance/Actor.java:304-309)
GROUP_PERSON, GROUP_VEHICLE, GROUP_BIKE, GROUP_ANIMAL, GROUP_UNKNOWN = 'person', 'vehicle', 'bike', 'animal', 'unknown'

# MotionPipelineV2.QUADRANT_NAMES order; FisheyeDewarp.QUADRANT_STRENGTH
QUADRANT_NAMES = ('front', 'right', 'rear', 'left')
DEWARP_STRENGTH = (0.0, 0.5, 0.0, 0.5)
DEWARP_ASPECT = F32(0.75)

# 1/255 as NormalizedRgbInput builds it: division, not a rounded reciprocal.
_NORMALIZED = (np.arange(256, dtype=F32) / F32(255.0)).astype(F32)


@dataclass(frozen=True)
class Detection:
    """com.overdrive.app.ai.Detection: box in the crop's own pixel space."""
    class_id: int
    confidence: float
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Letterbox:
    """YoloDetector.LetterboxGeometry."""
    pad_x: float
    pad_y: float
    content_w: int
    content_h: int


@dataclass(frozen=True)
class GateConfig:
    """Arguments the engine passes to detect() (SurveillanceEngineGpu.java:5759)."""
    conf_threshold: float = 0.25
    min_relative_height: float = 0.12
    detect_person: bool = True
    detect_car: bool = True
    detect_animal: bool = False
    detect_bike: bool = False


def class_group(class_id: int) -> str:
    """Actor.groupOf."""
    if class_id == CLASS_PERSON:
        return GROUP_PERSON
    if class_id in (CLASS_CAR, CLASS_BUS, CLASS_TRUCK):
        return GROUP_VEHICLE
    if class_id in (CLASS_BICYCLE, CLASS_MOTORCYCLE):
        return GROUP_BIKE
    if CLASS_BIRD <= class_id <= CLASS_GIRAFFE:
        return GROUP_ANIMAL
    return GROUP_UNKNOWN


def _java_round(value) -> int:
    """Math.round(float): floor(x + 0.5)."""
    return int(np.floor(F32(value) + F32(0.5)))


def _clamp(value, lo, hi):
    return lo if value < lo else hi if value > hi else value


def split_recorded_grid(frame_rgb: np.ndarray) -> list:
    """Split a recorded 2x2 grid frame into tiles in QUADRANT_NAMES order.

    The recorder writes Front=TL, Right=TR, Rear=BL, Left=BR (GpuDownscaler
    buildFragmentShader comment, and the event sidecar's grid.tiles order).
    """
    h, w = frame_rgb.shape[:2]
    if h % 2 or w % 2:
        raise ValueError(f'grid frame must have even dimensions, got {w}x{h}')
    th, tw = h // 2, w // 2
    return [frame_rgb[:th, :tw], frame_rgb[:th, tw:], frame_rgb[th:, :tw], frame_rgb[th:, tw:]]


def gpu_downscale_tile(tile_rgb: np.ndarray, out_w: int = 320, out_h: int = 240) -> np.ndarray:
    """GpuDownscaler: one GL_LINEAR texture2D tap per output pixel, no mipmaps.

    Output pixel i samples source coordinate (i + 0.5) * scale; texel centers sit
    at k + 0.5, so the tap blends the two nearest texels on each axis. For the
    1280x960 -> 320x240 case that is the 2x2 block starting at 4i+1, equal
    weights. Result quantized to 8 bits with round-half-up (the GPU's exact
    unorm rounding on mediump is not observable from here: +-1 LSB).
    """
    src = tile_rgb.astype(np.float64)
    in_h, in_w = src.shape[:2]

    def axis_taps(n_out, n_in):
        coord = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
        lo = np.clip(np.floor(coord).astype(np.int64), 0, n_in - 1)
        hi = np.clip(lo + 1, 0, n_in - 1)
        frac = coord - np.floor(coord)
        return lo, hi, frac

    ylo, yhi, fy = axis_taps(out_h, in_h)
    xlo, xhi, fx = axis_taps(out_w, in_w)
    fy = fy[:, None, None]
    fx = fx[None, :, None]
    top = src[ylo][:, xlo] * (1 - fx) + src[ylo][:, xhi] * fx
    bottom = src[yhi][:, xlo] * (1 - fx) + src[yhi][:, xhi] * fx
    out = top * (1 - fy) + bottom * fy
    return np.floor(out + 0.5).clip(0, 255).astype(np.uint8)


def dewarp_lut(strength: float, w: int, h: int) -> np.ndarray:
    """FisheyeDewarp.lutFor: flat source RGB byte offsets, float32 math in Java order."""
    k1 = F32(0.30) * F32(strength)
    k2 = F32(0.10) * F32(strength)
    a2 = DEWARP_ASPECT * DEWARP_ASPECT
    zoom = F32(1) + k1 * a2 + k2 * a2 * a2
    ys = np.arange(h, dtype=F32)[:, None]
    xs = np.arange(w, dtype=F32)[None, :]
    ny = ((ys + F32(0.5)) / F32(h)) * F32(2) - F32(1)
    nya = ny * DEWARP_ASPECT
    nx = ((xs + F32(0.5)) / F32(w)) * F32(2) - F32(1)
    r2 = nx * nx + nya * nya
    inv = F32(1) / (F32(1) + k1 * r2 + k2 * r2 * r2)
    sx = nx * inv * zoom
    sy = (nya * inv * zoom) / DEWARP_ASPECT
    px = np.clip(((sx * F32(0.5) + F32(0.5)) * F32(w)).astype(np.int32), 0, w - 1)
    py = np.clip(((sy * F32(0.5) + F32(0.5)) * F32(h)).astype(np.int32), 0, h - 1)
    return ((py * w + px) * 3).astype(np.int32).reshape(-1)


def dewarp_for_detector(crop_rgb: np.ndarray, quadrant: int):
    """FisheyeDewarp.dewarpForDetector: dewarped copy, or None when the quadrant is not dewarped."""
    strength = DEWARP_STRENGTH[quadrant] if 0 <= quadrant < len(DEWARP_STRENGTH) else 0.0
    if strength <= 0:
        return None
    h, w = crop_rgb.shape[:2]
    flat = np.ascontiguousarray(crop_rgb).reshape(-1)
    lut = dewarp_lut(strength, w, h)
    idx = lut[:, None] + np.arange(3, dtype=np.int32)[None, :]
    return flat[idx].reshape(h, w, 3)


def map_box_to_source(x1, y1, x2, y2, w: int, h: int, quadrant: int):
    """FisheyeDewarp.mapDetectionsToSource for one xyxy box: dewarped -> raw space.

    The same forward sampling transform that built the dewarp LUT, evaluated
    at the box's 4 corners + 4 edge midpoints (a radial transform's extremes
    can lie mid-edge), then the bounding box of the mapped points. Continuous
    coordinates -- NOT the LUT's quantized pixel centers -- and Java's
    Math.round + clamps, in the Java float32 order.
    """
    strength = DEWARP_STRENGTH[quadrant] if 0 <= quadrant < len(DEWARP_STRENGTH) else 0.0
    if strength <= 0:
        rx1, ry1 = int(x1), int(y1)
        return rx1, ry1, max(0, int(x2) - rx1), max(0, int(y2) - ry1)
    k1 = F32(0.30) * F32(strength)
    k2 = F32(0.10) * F32(strength)
    a2 = DEWARP_ASPECT * DEWARP_ASPECT
    zoom = F32(1) + k1 * a2 + k2 * a2 * a2
    mx, my = (F32(x1) + F32(x2)) * F32(0.5), (F32(y1) + F32(y2)) * F32(0.5)
    pts = ((x1, y1), (x2, y1), (x1, y2), (x2, y2), (mx, y1), (mx, y2), (x1, my), (x2, my))
    sxs, sys = [], []
    for px, py in pts:
        nx = (F32(px) / F32(w)) * F32(2) - F32(1)
        nya = ((F32(py) / F32(h)) * F32(2) - F32(1)) * DEWARP_ASPECT
        r2 = nx * nx + nya * nya
        inv = F32(1) / (F32(1) + k1 * r2 + k2 * r2 * r2)
        sxs.append(((nx * inv * zoom) * F32(0.5) + F32(0.5)) * F32(w))
        sys.append((((nya * inv * zoom) / DEWARP_ASPECT) * F32(0.5) + F32(0.5)) * F32(h))
    bx = _clamp(_java_round(min(sxs)), 0, w - 1)
    by = _clamp(_java_round(min(sys)), 0, h - 1)
    bw = _clamp(_java_round(max(sxs)) - bx, 0, w - bx)
    bh = _clamp(_java_round(max(sys)) - by, 0, h - by)
    return bx, by, bw, bh


def map_detections_to_source(dets, w: int, h: int, quadrant: int) -> list:
    """FisheyeDewarp.mapDetectionsToSource: dewarped-crop-space boxes -> raw space.

    The engine calls this right after detect() whenever the detector input was
    dewarped (SurveillanceEngineGpu A3), so downstream consumers (motion
    filter, baseline, tracker, thumbnails) only ever see raw-space boxes.
    """
    return [Detection(det.class_id, det.confidence, *map_box_to_source(
        det.x, det.y, det.x + det.w, det.y + det.h, w, h, quadrant)) for det in dets]


def letterbox_geometry(width: int, height: int, input_w: int, input_h: int = None) -> Letterbox:
    """YoloDetector.LetterboxGeometry.fit; input_h defaults to input_w for legacy square models."""
    input_h = input_w if input_h is None else input_h
    scale = min(F32(input_w) / F32(width), F32(input_h) / F32(height))
    content_w = _clamp(_java_round(F32(width) * scale), 1, input_w)
    content_h = _clamp(_java_round(F32(height) * scale), 1, input_h)
    return Letterbox(float((input_w - content_w) // 2), float((input_h - content_h) // 2), content_w, content_h)


def needs_letterbox(width: int, height: int, input_w: int, input_h: int) -> bool:
    """YoloDetector.detect routing: letterbox unless the crop IS the model canvas.

    Production routes on (width != inputWidth || height != inputHeight), so a
    square source under a rectangular canvas (e.g. a 640x640 rollback asset
    under the shipped 640x480 model) is padded, never stretched.
    """
    return width != input_w or height != input_h


def _bilinear(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """ResizeOp(BILINEAR) -> Bitmap.createScaledBitmap(filter=true); identity when sizes match."""
    if rgb.shape[1] == out_w and rgb.shape[0] == out_h:
        return rgb
    return cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def prepare_input(rgb: np.ndarray, input_w: int, input_h: int = None):
    """YoloDetector.detect preprocessing for a float-input model.

    Returns (NHWC float32 tensor [1, H, W, 3], Letterbox or None).
    """
    input_h = input_w if input_h is None else input_h
    h, w = rgb.shape[:2]
    if needs_letterbox(w, h, input_w, input_h):
        geom = letterbox_geometry(w, h, input_w, input_h)
        canvas = np.full((input_h, input_w, 3), LETTERBOX_PAD, dtype=np.uint8)
        resized = _bilinear(rgb, geom.content_w, geom.content_h)
        px, py = int(geom.pad_x), int(geom.pad_y)
        canvas[py:py + geom.content_h, px:px + geom.content_w] = resized
        image, letterbox = canvas, geom
    else:
        image, letterbox = _bilinear(rgb, input_w, input_h), None
    return _NORMALIZED[image][None, ...], letterbox


def passes_size_gate(class_id: int, obj_w: int, obj_h: int, img_w: int, img_h: int, min_relative_height) -> bool:
    """The quadrant-relative distance filter of both YoloDetector parsers."""
    min_rel_h = F32(min_relative_height)
    rel_h = F32(obj_h) / F32(img_h) if img_h > 0 else F32(0)
    rel_w = F32(obj_w) / F32(img_w) if img_w > 0 else F32(0)
    if class_id == CLASS_PERSON:
        return bool(rel_h >= min_rel_h)
    if class_id in (CLASS_CAR, CLASS_BUS, CLASS_TRUCK, CLASS_TRAIN):
        return bool(rel_w >= min_rel_h * F32(1.33))
    if class_id in (CLASS_BICYCLE, CLASS_MOTORCYCLE):
        return bool(rel_h >= min_rel_h * F32(0.7))
    return bool(rel_h >= min_rel_h)


def wanted_class_mask(gates: GateConfig) -> set:
    """YoloDetector.wantedClassMask."""
    wanted = set()
    if gates.detect_person:
        wanted.add(CLASS_PERSON)
    if gates.detect_car:
        wanted.update(VEHICLE_CLASSES)
    if gates.detect_bike:
        wanted.update((CLASS_BICYCLE, CLASS_MOTORCYCLE))
    if gates.detect_animal:
        wanted.update(range(CLASS_BIRD, CLASS_GIRAFFE + 1))
    return wanted


def parse_end_to_end(output: np.ndarray, img_w: int, img_h: int, letterbox, input_w: int,
                     gates: GateConfig, input_h: int = None) -> list:
    """YoloDetector.parseOutputEndToEnd + summarizeDetections (ghost cap), rows (x1, y1, x2, y2, score, class)."""
    input_h = input_w if input_h is None else input_h
    rows = np.asarray(output, dtype=F32).reshape(-1, 6)
    conf = F32(gates.conf_threshold)
    scale_x = F32(img_w) / F32(letterbox.content_w if letterbox else input_w)
    scale_y = F32(img_h) / F32(letterbox.content_h if letterbox else input_h)
    implausible_min_conf = max(conf, F32(0.55))
    wanted = wanted_class_mask(gates)

    pixel_units = False
    for row in rows:
        if row[4] < conf:
            continue
        if row[2] > F32(1.5) or row[3] > F32(1.5):
            pixel_units = True
            break

    detections = []
    for row in rows:
        score = row[4]
        class_id = _java_round(row[5])
        if score < conf:
            continue
        if class_id < 0 or class_id >= 64:
            continue
        if class_id in IMPLAUSIBLE_CLASSES and score < implausible_min_conf:
            continue
        if class_id not in wanted:
            continue
        x1, y1, x2, y2 = row[0], row[1], row[2], row[3]
        if not pixel_units:
            iw, ih = F32(input_w), F32(input_h)
            x1, y1, x2, y2 = x1 * iw, y1 * ih, x2 * iw, y2 * ih
        if letterbox:
            pad_x, pad_y = F32(letterbox.pad_x), F32(letterbox.pad_y)
            cw, ch = F32(letterbox.content_w), F32(letterbox.content_h)
            x1 = _clamp(x1, pad_x, pad_x + cw) - pad_x
            x2 = _clamp(x2, pad_x, pad_x + cw) - pad_x
            y1 = _clamp(y1, pad_y, pad_y + ch) - pad_y
            y2 = _clamp(y2, pad_y, pad_y + ch) - pad_y
        obj_x = _clamp(int(F32(x1 * scale_x)), 0, img_w)
        obj_y = _clamp(int(F32(y1 * scale_y)), 0, img_h)
        obj_w = _clamp(int(F32((x2 - x1) * scale_x)), 0, img_w - obj_x)
        obj_h = _clamp(int(F32((y2 - y1) * scale_y)), 0, img_h - obj_y)
        if not passes_size_gate(class_id, obj_w, obj_h, img_w, img_h, gates.min_relative_height):
            continue
        detections.append(Detection(class_id, float(score), obj_x, obj_y, obj_w, obj_h))
    return detections[:50]


class TfliteModel:
    """One LiteRT interpreter on the CPU, single thread (DaemonThreads.INFERENCE_THREADS = 1)."""

    def __init__(self, path: str, num_threads: int = 1):
        from ai_edge_litert.interpreter import Interpreter
        self.path = path
        self.interpreter = Interpreter(model_path=path, num_threads=num_threads)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        out = self.interpreter.get_output_details()[0]
        shape = inp['shape']
        if len(shape) != 4 or shape[3] != 3 or inp['dtype'] != np.float32:
            raise ValueError(f'{path}: expected float NHWC RGB input, got {shape} {inp["dtype"]}')
        if len(out['shape']) != 3 or out['shape'][2] != 6:
            raise ValueError(f'{path}: expected end-to-end [1, D, 6] output, got {out["shape"]}')
        self.input_h, self.input_w = int(shape[1]), int(shape[2])
        self._in_index = inp['index']
        self._out_index = out['index']

    def raw(self, tensor: np.ndarray) -> np.ndarray:
        self.interpreter.set_tensor(self._in_index, tensor)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self._out_index)[0].copy()

    def detect(self, rgb: np.ndarray, gates: GateConfig):
        """YoloDetector.detect for an RGB888 crop; returns (detections, raw output rows, letterbox)."""
        tensor, letterbox = prepare_input(rgb, self.input_w, self.input_h)
        raw = self.raw(tensor)
        h, w = rgb.shape[:2]
        return parse_end_to_end(raw, w, h, letterbox, self.input_w, gates, self.input_h), raw, letterbox
