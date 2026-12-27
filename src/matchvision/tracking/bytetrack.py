"""ByteTrack baseline short-term multi-object tracker (two-stage IoU association).

Key guarantees:
  - Track lifecycle: new -> active -> lost -> terminated.
  - Lost buffer is configured in seconds (`track_buffer_sec`) and converted using
    actual processing FPS, plus checked against elapsed timestamps.
  - Explicit `allow_new_tracks=False` (`track_without_new`) updates existing tracks
    on uncertain frames without spawning new identities.
  - `track_id` is globally unique across the entire tracking run: `reset()` clears
    active/lost tracks at scene boundaries, NEVER resetting `_next_track_id`.
"""

from __future__ import annotations

from dataclasses import dataclass

from matchvision.config import TrackingConfig
from matchvision.tracking.association import match_tracks_and_detections
from matchvision.tracking.kalman import KalmanBoxTracker
from matchvision.tracking.models import TrackRecord


@dataclass
class _TrackState:
    track_id: int
    scene_segment_id: int
    class_name: str
    kalman: KalmanBoxTracker
    confidence: float
    state: str  # "new" | "active" | "lost" | "terminated"
    age_frames: int
    hits: int
    time_since_update: int
    last_seen_timestamp_sec: float
    is_predicted: bool

    def to_record(self, frame_index: int, timestamp_sec: float) -> TrackRecord:
        x1, y1, x2, y2 = (round(float(v), 2) for v in self.kalman.xyxy)
        cx = round((x1 + x2) * 0.5, 2)
        cy = round((y1 + y2) * 0.5, 2)
        foot_x = cx
        foot_y = round(y2, 2)
        return TrackRecord(
            track_id=self.track_id,
            scene_segment_id=self.scene_segment_id,
            state=self.state,
            class_name=self.class_name,
            xyxy=[x1, y1, x2, y2],
            center_xy=[cx, cy],
            foot_xy=[foot_x, foot_y],
            confidence=round(float(self.confidence), 4),
            age_frames=self.age_frames,
            hits=self.hits,
            time_since_update=self.time_since_update,
            is_predicted=self.is_predicted,
            frame_index=frame_index,
            timestamp_sec=round(timestamp_sec, 4),
        )


class ByteTracker:
    """Short-term ByteTrack tracker with time-based lost buffer and scene resets."""

    def __init__(self, config: TrackingConfig, fps: float) -> None:
        self.config = config
        self.fps = max(1.0, float(fps))
        self.max_lost_frames = max(1, int(round(config.track_buffer_sec * self.fps)))
        # Globally monotonic ID counter (never reset across scene boundaries).
        self._next_track_id = 1
        self._tracks: list[_TrackState] = []
        self._terminated_count = 0

    @property
    def active_or_lost_count(self) -> int:
        return len(self._tracks)

    @property
    def total_unique_track_ids(self) -> int:
        return self._next_track_id - 1

    def reset(self) -> int:
        """Terminate all current active/lost tracks without resetting track ID counter.

        Returns the number of tracks terminated by this reset.
        """
        terminated = len(self._tracks)
        self._terminated_count += terminated
        self._tracks.clear()
        return terminated

    def _split_detections(
        self,
        detections: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        """Partition detections into high-confidence and low-confidence pools."""
        high: list[dict] = []
        low: list[dict] = []
        for det in detections:
            conf = float(det["confidence"])
            if conf >= self.config.track_high_thresh:
                high.append(det)
            elif conf >= self.config.track_low_thresh:
                low.append(det)
        return high, low

    def _promote_or_confirm(self, track: _TrackState, det: dict, timestamp_sec: float) -> None:
        track.kalman.update(det["xyxy"])
        track.confidence = float(det["confidence"])
        track.hits += 1
        track.time_since_update = 0
        track.last_seen_timestamp_sec = timestamp_sec
        track.is_predicted = False
        if track.state == "lost":
            track.state = "active"
        elif track.state == "new" and track.hits >= self.config.min_hits:
            track.state = "active"

    def update(
        self,
        detections: list[dict],
        frame_index: int,
        timestamp_sec: float,
        scene_segment_id: int,
        allow_new_tracks: bool = True,
        include_lost: bool = True,
    ) -> list[TrackRecord]:
        """Run one ByteTrack predict + two-stage association step.

        Args:
            detections: List of dicts with keys `xyxy`, `confidence`, `class_name`.
            frame_index: Normalized video frame index (monotonically increasing within segment).
            timestamp_sec: Normalized video timestamp in seconds.
            scene_segment_id: Current scene segment identifier.
            allow_new_tracks: If False (`track_without_new`), updates existing tracks
                without spawning new track identities on uncertain frames.
            include_lost: Whether to include `lost` (predicted) tracks in returned records.
        """
        # 1. Predict all existing tracks forward by one step.
        for track in self._tracks:
            track.kalman.predict()
            track.age_frames += 1
            track.time_since_update += 1
            track.is_predicted = True

        confirmed_pool = [t for t in self._tracks if t.state in {"active", "lost"}]
        unconfirmed_pool = [t for t in self._tracks if t.state == "new"]
        high_dets, low_dets = self._split_detections(detections)

        # 2. Stage 1: match confirmed (active + lost) tracks with high-confidence detections.
        matched_1, unmatched_trks_1, unmatched_high = match_tracks_and_detections(
            [t.kalman.xyxy for t in confirmed_pool],
            [d["xyxy"] for d in high_dets],
            iou_thresh=self.config.match_iou_thresh,
        )
        for t_idx, d_idx in matched_1:
            self._promote_or_confirm(confirmed_pool[t_idx], high_dets[d_idx], timestamp_sec)

        # 3. Stage 2: match remaining active/lost tracks with low-confidence detections.
        remaining_tracks = [confirmed_pool[i] for i in unmatched_trks_1]
        matched_2, unmatched_trks_2, _ = match_tracks_and_detections(
            [t.kalman.xyxy for t in remaining_tracks],
            [d["xyxy"] for d in low_dets],
            iou_thresh=self.config.second_match_iou_thresh,
        )
        for t_idx, d_idx in matched_2:
            self._promote_or_confirm(remaining_tracks[t_idx], low_dets[d_idx], timestamp_sec)

        # Mark still-unmatched confirmed tracks as LOST.
        for t_idx in unmatched_trks_2:
            trk = remaining_tracks[t_idx]
            trk.state = "lost"

        # 4. Match unconfirmed (NEW) tracks with remaining high-confidence detections.
        rem_high_dets = [high_dets[i] for i in unmatched_high]
        matched_u, unmatched_u, unmatched_high_final = match_tracks_and_detections(
            [t.kalman.xyxy for t in unconfirmed_pool],
            [d["xyxy"] for d in rem_high_dets],
            iou_thresh=self.config.unconfirmed_match_iou_thresh,
        )
        for t_idx, d_idx in matched_u:
            self._promote_or_confirm(unconfirmed_pool[t_idx], rem_high_dets[d_idx], timestamp_sec)

        # 5. Spawn new tracks ONLY when allowed (`allow_new_tracks=True`).
        if allow_new_tracks:
            for d_idx in unmatched_high_final:
                det = rem_high_dets[d_idx]
                if float(det["confidence"]) < self.config.new_track_thresh:
                    continue
                initial_state = "active" if self.config.min_hits <= 1 else "new"
                new_track = _TrackState(
                    track_id=self._next_track_id,
                    scene_segment_id=scene_segment_id,
                    class_name=str(det["class_name"]),
                    kalman=KalmanBoxTracker(det["xyxy"]),
                    confidence=float(det["confidence"]),
                    state=initial_state,
                    age_frames=1,
                    hits=1,
                    time_since_update=0,
                    last_seen_timestamp_sec=timestamp_sec,
                    is_predicted=False,
                )
                self._next_track_id += 1
                self._tracks.append(new_track)

        # 6. Prune expired tracks using both frame buffer AND elapsed timestamp buffer.
        unmatched_new_ids = {unconfirmed_pool[i].track_id for i in unmatched_u}
        surviving: list[_TrackState] = []
        for track in self._tracks:
            if track.track_id in unmatched_new_ids:
                # Unconfirmed track missed on its next frame -> terminate immediately.
                track.state = "terminated"
                self._terminated_count += 1
                continue
            elapsed_sec = timestamp_sec - track.last_seen_timestamp_sec
            if (
                track.time_since_update > self.max_lost_frames
                or elapsed_sec > self.config.track_buffer_sec + 1e-6
            ):
                track.state = "terminated"
                self._terminated_count += 1
                continue
            surviving.append(track)

        self._tracks = surviving

        # 7. Emit current records.
        records: list[TrackRecord] = []
        for track in self._tracks:
            if track.state == "lost" and not include_lost:
                continue
            records.append(track.to_record(frame_index=frame_index, timestamp_sec=timestamp_sec))
        return records
