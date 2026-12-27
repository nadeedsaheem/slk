"""Unit tests for ByteTrack lifecycle, occlusion recovery, and ID guarantees (Stage 1)."""

from __future__ import annotations

from matchvision.config import TrackingConfig
from matchvision.tracking.bytetrack import ByteTracker


def _det(xyxy: list[float], conf: float = 0.9, cls: str = "person") -> dict:
    return {"xyxy": xyxy, "confidence": conf, "class_name": cls}


def test_lifecycle_new_active_lost_terminated() -> None:
    cfg = TrackingConfig(min_hits=2, track_buffer_sec=0.2, match_iou_thresh=0.25)
    tracker = ByteTracker(cfg, fps=10.0)  # max_lost_frames = 2

    # Frame 0: NEW
    out0 = tracker.update([_det([10, 10, 30, 50])], frame_index=0, timestamp_sec=0.0, scene_segment_id=0)
    assert len(out0) == 1
    assert out0[0].state == "new"
    tid = out0[0].track_id

    # Frame 1: confirmed -> ACTIVE
    out1 = tracker.update([_det([12, 10, 32, 50])], frame_index=1, timestamp_sec=0.1, scene_segment_id=0)
    assert out1[0].track_id == tid
    assert out1[0].state == "active"
    assert out1[0].hits == 2

    # Frame 2 & 3: missed -> LOST
    out2 = tracker.update([], frame_index=2, timestamp_sec=0.2, scene_segment_id=0)
    assert len(out2) == 1
    assert out2[0].state == "lost"
    assert out2[0].is_predicted is True

    out3 = tracker.update([], frame_index=3, timestamp_sec=0.3, scene_segment_id=0)
    assert len(out3) == 1
    assert out3[0].state == "lost"

    # Frame 4: exceeds track_buffer_sec (0.2s) -> TERMINATED
    out4 = tracker.update([], frame_index=4, timestamp_sec=0.4, scene_segment_id=0)
    assert out4 == []


def test_second_stage_low_confidence_recovers_occluded_track() -> None:
    cfg = TrackingConfig(
        min_hits=1,
        track_high_thresh=0.5,
        track_low_thresh=0.25,
        track_buffer_sec=1.0,
    )
    tracker = ByteTracker(cfg, fps=30.0)

    out0 = tracker.update([_det([50, 50, 80, 110], conf=0.9)], 0, 0.0, 0)
    tid = out0[0].track_id

    # Low-confidence detection (0.30) keeps the SAME track alive during occlusion.
    out1 = tracker.update([_det([52, 50, 82, 110], conf=0.30)], 1, 1 / 30, 0)
    assert len(out1) == 1
    assert out1[0].track_id == tid
    assert out1[0].state == "active"
    assert out1[0].is_predicted is False


def test_track_without_new_updates_existing_but_blocks_new_ids() -> None:
    cfg = TrackingConfig(min_hits=1, track_buffer_sec=1.0)
    tracker = ByteTracker(cfg, fps=30.0)

    out0 = tracker.update([_det([10, 10, 30, 50], conf=0.9)], 0, 0.0, 0, allow_new_tracks=True)
    tid = out0[0].track_id

    # Uncertain frame: existing track updates, far-away detection does NOT spawn a new ID.
    out1 = tracker.update(
        [_det([12, 10, 32, 50], conf=0.9), _det([200, 200, 230, 260], conf=0.95)],
        frame_index=1,
        timestamp_sec=1 / 30,
        scene_segment_id=0,
        allow_new_tracks=False,
    )
    assert len(out1) == 1
    assert out1[0].track_id == tid
    assert tracker.total_unique_track_ids == 1


def test_reset_clears_tracks_without_restarting_id_counter() -> None:
    cfg = TrackingConfig(min_hits=1, track_buffer_sec=1.0)
    tracker = ByteTracker(cfg, fps=30.0)

    out0 = tracker.update([_det([10, 10, 30, 50])], 0, 0.0, 0)
    assert out0[0].track_id == 1

    terminated = tracker.reset()
    assert terminated == 1
    assert tracker.active_or_lost_count == 0

    out1 = tracker.update([_det([10, 10, 30, 50])], 10, 0.33, 1)
    assert out1[0].track_id == 2
    assert tracker.total_unique_track_ids == 2
