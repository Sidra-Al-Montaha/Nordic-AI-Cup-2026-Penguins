import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ultralytics import YOLO

from dtos import (
    OBJECT_CLASSES,
    DroneFlybyPredictionDto,
    DroneFlybyPredictRequestDto,
    DroneFlybyPredictResponseDto,
    RequestedViewDto,
)
from utils import clip_bbox_to_frame, decode_view, view_bbox_to_global

logger = logging.getLogger(__name__)

MODEL_PATH = Path(
    "runs/detect/training/runs/camera_views_rare_15/weights/best.pt"
)
DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.10
TRACK_MAX_AGE = 3
INSPECTION_COOLDOWN = 6


@dataclass
class Track:
    track_id: int
    object_id: str
    bbox: Tuple[float, float, float, float]
    confidence: float
    last_seen_frame: int
    previous_bbox: Optional[Tuple[float, float, float, float]] = None
    previous_seen_frame: Optional[int] = None
    last_inspected_frame: int = -1000


@dataclass
class SequenceState:
    tracks: List[Track] = field(default_factory=list)
    next_track_id: int = 1
    search_index: int = 0


_model: Optional[YOLO] = None
_sequences: Dict[str, SequenceState] = {}


def get_model() -> YOLO:
    global _model

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        logger.info("Loading model from %s", MODEL_PATH)
        _model = YOLO(str(MODEL_PATH))

    return _model


def warmup_model() -> None:
    """Load the model and warm up Apple GPU inference before evaluation."""
    model = get_model()
    blank_image = np.zeros((540, 960, 3), dtype=np.uint8)

    model.predict(
        source=blank_image,
        imgsz=960,
        device=DEVICE,
        verbose=False,
    )

    logger.info("YOLO model is loaded and warmed up")


def state_for(request: DroneFlybyPredictRequestDto) -> SequenceState:
    """Use a new memory when a new evaluator sequence starts."""
    if request.frame_index == 0:
        _sequences[request.sequence_id] = SequenceState()

    return _sequences.setdefault(request.sequence_id, SequenceState())


def predict(request):
    image = decode_view(request.view)
    state = state_for(request)
    try:
        detections = detect(image, request)
        annotations = update_tracks(state, detections, request)
    except Exception:
        logger.exception("Detector or tracker failed on frame %s", request.frame)
        annotations = []
    return DroneFlybyPredictResponseDto(
        request_id=request.request_id,
        frame=request.frame,
        annotations=annotations,
        requested_view=choose_next_view(request, state),
    )

def detect(
    image: np.ndarray,
    request: DroneFlybyPredictRequestDto,
) -> List[Tuple[str, Tuple[float, float, float, float], float]]:
    """Run YOLO and convert boxes from the camera view to the full frame."""
    model = get_model()

    result = model.predict(
        source=image,
        imgsz=960,
        conf=CONFIDENCE_THRESHOLD,
        iou=0.5,
        device=DEVICE,
        verbose=False,
        max_det=100,
    )[0]

    if result.boxes is None:
        return []

    image_height, image_width = image.shape[:2]
    detections = []

    for local_box, class_number, confidence in zip(
        result.boxes.xyxy.cpu().tolist(),
        result.boxes.cls.cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
    ):
        class_index = int(class_number)

        if not 0 <= class_index < len(OBJECT_CLASSES):
            continue

        x1, y1, x2, y2 = local_box
        view_bbox = (
            x1 / image_width,
            y1 / image_height,
            x2 / image_width,
            y2 / image_height,
        )

        global_bbox = clip_bbox_to_frame(
            view_bbox_to_global(
                view_bbox,
                request.view.source_region_xyxy,
                request.original_width,
                request.original_height,
            )
        )

        if global_bbox is None:
            continue

        detections.append(
            (OBJECT_CLASSES[class_index], global_bbox, float(confidence))
        )

    return detections


def predicted_bbox(
    track: Track,
    target_frame: int,
) -> Tuple[float, float, float, float]:
    """Move a remembered box forward using its latest observed movement."""
    if track.previous_bbox is None or track.previous_seen_frame is None:
        return track.bbox

    observed_frame_gap = track.last_seen_frame - track.previous_seen_frame
    target_frame_gap = target_frame - track.last_seen_frame

    if observed_frame_gap <= 0 or target_frame_gap <= 0:
        return track.bbox

    velocity = tuple(
        (current - previous) / observed_frame_gap
        for current, previous in zip(track.bbox, track.previous_bbox)
    )

    return tuple(
        current + velocity_part * target_frame_gap
        for current, velocity_part in zip(track.bbox, velocity)
    )


def center_distance_pixels(
    first: Tuple[float, float, float, float],
    second: Tuple[float, float, float, float],
    request: DroneFlybyPredictRequestDto,
) -> float:
    first_x = (first[0] + first[2]) * 0.5 * request.original_width
    first_y = (first[1] + first[3]) * 0.5 * request.original_height
    second_x = (second[0] + second[2]) * 0.5 * request.original_width
    second_y = (second[1] + second[3]) * 0.5 * request.original_height

    return math.hypot(first_x - second_x, first_y - second_y)


def match_track(
    state: SequenceState,
    class_name: str,
    bbox: Tuple[float, float, float, float],
    request: DroneFlybyPredictRequestDto,
    unavailable_track_ids: set,
) -> Optional[Track]:
    """Find the nearest recent track of the same class."""
    candidates = []

    for track in state.tracks:
        if track.track_id in unavailable_track_ids:
            continue

        if track.object_id != class_name:
            continue

        age = request.frame - track.last_seen_frame
        if age > TRACK_MAX_AGE:
            continue

        expected_box = predicted_bbox(track, request.frame)
        distance = center_distance_pixels(expected_box, bbox, request)

        if distance <= 180:
            candidates.append((distance, track))

    if not candidates:
        return None

    return min(candidates, key=lambda item: item[0])[1]


def update_tracks(
    state: SequenceState,
    detections: List[Tuple[str, Tuple[float, float, float, float], float]],
    request: DroneFlybyPredictRequestDto,
) -> List[DroneFlybyPredictionDto]:
    """Update direct detections, then emit recent predicted tracks."""
    unavailable_track_ids = set()

    for class_name, bbox, confidence in sorted(
        detections,
        key=lambda item: item[2],
        reverse=True,
    ):
        track = match_track(
            state,
            class_name,
            bbox,
            request,
            unavailable_track_ids,
        )

        if track is None:
            track = Track(
                track_id=state.next_track_id,
                object_id=class_name,
                bbox=bbox,
                confidence=confidence,
                last_seen_frame=request.frame,
            )
            state.next_track_id += 1
            state.tracks.append(track)
        else:
            track.previous_bbox = track.bbox
            track.previous_seen_frame = track.last_seen_frame
            track.bbox = bbox
            track.confidence = confidence
            track.last_seen_frame = request.frame

        unavailable_track_ids.add(track.track_id)

    annotations = []
    surviving_tracks = []

    for track in state.tracks:
        age = request.frame - track.last_seen_frame

        if age > TRACK_MAX_AGE:
            continue

        output_bbox = predicted_bbox(track, request.frame)
        output_bbox = clip_bbox_to_frame(output_bbox)

        if output_bbox is None:
            continue

        output_confidence = track.confidence * (0.85 ** age)

        annotations.append(
            DroneFlybyPredictionDto(
                object_id=track.object_id,
                bbox=list(output_bbox),
                confidence=float(output_confidence),
            )
        )

        surviving_tracks.append(track)

    state.tracks = surviving_tracks
    return annotations


_SEARCH_POSITIONS = (
    (1920, 1080),
    (2880, 1080),
    (2880, 1620),
    (1920, 1620),
    (960, 1620),
    (960, 1080),
    (960, 540),
    (1920, 540),
    (2880, 540),
)


def safe_move(
    request: DroneFlybyPredictRequestDto,
    target_level: int,
    target_x: int,
    target_y: int,
) -> Optional[RequestedViewDto]:
    """Clamp and shorten a move so it obeys the evaluator constraints."""
    bounds = request.camera_constraints.bounds_for_level(target_level)

    if bounds is None:
        return None

    target_x = min(max(target_x, bounds.minimum_center_x), bounds.maximum_center_x)
    target_y = min(max(target_y, bounds.minimum_center_y), bounds.maximum_center_y)

    current = request.view
    maximum_distance = request.camera_constraints.maximum_center_delta * 0.95

    if target_level != 0:
        dx = target_x - current.center_x
        dy = target_y - current.center_y
        distance = math.hypot(dx, dy)

        if distance > maximum_distance:
            scale = maximum_distance / distance
            target_x = int(round(current.center_x + dx * scale))
            target_y = int(round(current.center_y + dy * scale))

            target_x = min(max(target_x, bounds.minimum_center_x), bounds.maximum_center_x)
            target_y = min(max(target_y, bounds.minimum_center_y), bounds.maximum_center_y)

    return RequestedViewDto(
        resolution_level=target_level,
        center_x=int(target_x),
        center_y=int(target_y),
    )


def next_search_view(
    request: DroneFlybyPredictRequestDto,
    state: SequenceState,
) -> Optional[RequestedViewDto]:
    target_x, target_y = _SEARCH_POSITIONS[
        state.search_index % len(_SEARCH_POSITIONS)
    ]
    state.search_index += 1

    return safe_move(request, 1, target_x, target_y)

def choose_next_view(request, state):
  current = request.view

  # First move from full frame to Level 1.
  if current.resolution_level == 0:
    return safe_move(request, 1, 1920, 1080)

  # Never use Level 2 for this experiment.
  if current.resolution_level == 2:
    return safe_move(request, 1, current.center_x, current.center_y)

  # Systematic Level-1 coverage grid.
  positions = [
      (960, 540),
      (1920, 540),
      (2880, 540),
      (960, 1080),
      (1920, 1080),
      (2880, 1080),
      (960, 1620),
      (1920, 1620),
      (2880, 1620),
  ]
  
  # Ensure search_index exists on state to prevent attribute errors
  if not hasattr(state, "search_index"):
    state.search_index = 0

  target_x, target_y = positions[state.search_index % len(positions)]
  state.search_index += 1
  return safe_move(request, 1, target_x, target_y)
