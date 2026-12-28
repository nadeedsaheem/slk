"""Phase M4.6: Append-only LocalFileIdentityStore for global player identities and manual reviews.

Design guarantees:
  - Every initial assignment and manual correction is appended to `identity_audit_log.jsonl`.
  - Previous assignments, evidence, timestamps, and reviewers are never overwritten or deleted.
  - Current effective assignments are reconstructed deterministically by replaying the audit log.
  - Optional temporal-overlap validation prevents manual edits from accidentally creating
    simultaneous duplicate global_player_ids unless explicitly forced.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class AuditEvent:
    """Immutable append-only record in the global identity audit log."""

    event_id: str
    event_type: str  # "initial_assignment" | "manual_correction" | "manual_confirm" | "manual_reject"
    timestamp_utc: str
    tracklet_id: str
    previous_global_player_id: str | None
    previous_status: str | None
    new_global_player_id: str | None
    new_status: str  # "matched" | "unresolved" | "ambiguous" | "rejected"
    confidence: float
    actor: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    rejected_alternatives: list[dict[str, Any]] = field(default_factory=list)
    forced_override: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


class LocalFileIdentityStore:
    """File-backed identity store with append-only audit history and review queue."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.assignments_path = self.store_dir / "global_identities.jsonl"
        self.audit_log_path = self.store_dir / "identity_audit_log.jsonl"
        self.review_queue_path = self.store_dir / "review_queue.jsonl"
        self.summary_path = self.store_dir / "identity_summary.json"

    def write_initial_run(
        self,
        assignments: list[dict[str, Any]],
        review_queue: list[dict[str, Any]],
        summary: dict[str, Any],
        actor: str = "global_matcher_m4_6",
    ) -> None:
        """Write initial assignment snapshot, review queue, summary, and append audit events."""
        _write_jsonl(self.assignments_path, assignments)
        _write_jsonl(self.review_queue_path, review_queue)
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        for item in assignments:
            event = AuditEvent(
                event_id=f"evt_{uuid.uuid4().hex[:12]}",
                event_type="initial_assignment",
                timestamp_utc=_utc_now_iso(),
                tracklet_id=str(item["tracklet_id"]),
                previous_global_player_id=None,
                previous_status=None,
                new_global_player_id=item.get("global_player_id"),
                new_status=str(item.get("status", "unresolved")),
                confidence=float(item.get("confidence", 0.0)),
                actor=actor,
                reason=str(item.get("decision_reason", "initial_m4_6_match")),
                evidence=dict(item.get("evidence", {})),
                rejected_alternatives=list(item.get("rejected_alternatives", [])),
                notes=str(item.get("notes", "")),
            )
            _append_jsonl(self.audit_log_path, event.to_dict())

    def get_audit_events(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.audit_log_path)

    def get_tracklet_history(self, tracklet_id: str) -> list[dict[str, Any]]:
        return [e for e in self.get_audit_events() if e.get("tracklet_id") == tracklet_id]

    def resolve_current_assignments(self) -> dict[str, dict[str, Any]]:
        """Replay the append-only audit log to produce the latest state per tracklet."""
        current: dict[str, dict[str, Any]] = {}
        for event in self.get_audit_events():
            tid = str(event["tracklet_id"])
            current[tid] = {
                "tracklet_id": tid,
                "global_player_id": event.get("new_global_player_id"),
                "status": event.get("new_status"),
                "confidence": event.get("confidence"),
                "last_event_id": event.get("event_id"),
                "last_event_type": event.get("event_type"),
                "last_actor": event.get("actor"),
                "last_reason": event.get("reason"),
                "last_timestamp_utc": event.get("timestamp_utc"),
                "history_length": current.get(tid, {}).get("history_length", 0) + 1,
            }
        return current

    def apply_manual_correction(
        self,
        tracklet_id: str,
        new_global_player_id: str | None,
        reviewer: str,
        reason: str,
        new_status: str | None = None,
        confidence: float = 1.0,
        notes: str = "",
        tracklet_spans: dict[str, tuple[int, int]] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Append a manual correction/rejection/confirmation without losing prior history."""
        current_map = self.resolve_current_assignments()
        prev = current_map.get(tracklet_id)
        prev_gid = prev.get("global_player_id") if prev else None
        prev_status = prev.get("status") if prev else None

        if new_status is None:
            new_status = "matched" if new_global_player_id else "unresolved"

        if new_status == "matched" and new_global_player_id is None:
            raise ValueError("Cannot set status='matched' with new_global_player_id=None.")

        # Optional temporal exclusivity guard against simultaneous duplicate assignments
        if new_global_player_id and tracklet_spans and tracklet_id in tracklet_spans:
            s_a, e_a = tracklet_spans[tracklet_id]
            for other_tid, other_state in current_map.items():
                if other_tid == tracklet_id:
                    continue
                if other_state.get("global_player_id") != new_global_player_id:
                    continue
                if other_tid not in tracklet_spans:
                    continue
                s_b, e_b = tracklet_spans[other_tid]
                if max(s_a, s_b) <= min(e_a, e_b):
                    if not force:
                        raise ValueError(
                            f"Temporal overlap violation: assigning '{new_global_player_id}' "
                            f"to {tracklet_id} ({s_a}-{e_a}) overlaps {other_tid} ({s_b}-{e_b}). "
                            f"Use force=True only for deliberate audit override."
                        )

        event_type = "manual_correction"
        if new_status == "rejected":
            event_type = "manual_reject"
        elif new_global_player_id == prev_gid and new_status == "matched":
            event_type = "manual_confirm"

        event = AuditEvent(
            event_id=f"evt_{uuid.uuid4().hex[:12]}",
            event_type=event_type,
            timestamp_utc=_utc_now_iso(),
            tracklet_id=tracklet_id,
            previous_global_player_id=prev_gid,
            previous_status=prev_status,
            new_global_player_id=new_global_player_id,
            new_status=new_status,
            confidence=round(float(confidence), 4),
            actor=reviewer,
            reason=reason,
            evidence={"manual_review": True, "previous_event_id": prev.get("last_event_id") if prev else None},
            forced_override=bool(force),
            notes=notes,
        )
        _append_jsonl(self.audit_log_path, event.to_dict())
        return event.to_dict()
