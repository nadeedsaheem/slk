"""Lazy-loaded Ultralytics YOLO detector wrapper (no heavy imports on local Windows)."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from matchvision.config import DetectionConfig
from matchvision.detection.models import Detection

logger = logging.getLogger("matchvision.detection.detector")


class DetectionDependencyError(RuntimeError):
    """Raised when optional GPU/ML dependencies (torch/ultralytics) are not installed."""


def _resolve_device(requested: str, torch_module: Any) -> str:
    if requested != "auto":
        return requested
    return "cuda:0" if torch_module.cuda.is_available() else "cpu"


class YOLODetector:
    """Thin wrapper around pretrained Ultralytics YOLO models (e.g., yolo11n.pt, yolo11s.pt).

    Preserves COCO class names (e.g., `person`, `sports_ball`) without relabeling
    `person` as `player`. Imports `torch` and `ultralytics` lazily only when
    `load_model()` is called.
    """

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        self._model: Any = None
        self.device: str = config.device

    def load_model(self) -> None:
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectionDependencyError(
                "YOLO detection requires optional ML dependencies (`torch`, `ultralytics`). "
                "Install them in Google Colab with: pip install -e '.[ml]'"
            ) from exc

        self.device = _resolve_device(self.config.device, torch)
        logger.info("Loading YOLO model '%s' on device '%s'...", self.config.model_name, self.device)
        self._model = YOLO(self.config.model_name)

    def predict_batch(
        self,
        frames: list[np.ndarray],
    ) -> tuple[list[list[Detection]], float]:
        """Run inference on a batch of BGR frames.

        Returns (per_frame_detections, total_inference_ms).
        """
        if self._model is None:
            self.load_model()

        use_half = bool(self.config.half and str(self.device).startswith("cuda"))
        target_classes = sorted(self.config.class_map.keys())

        t0 = time.perf_counter()
        results = self._model.predict(
            source=frames,
            imgsz=self.config.imgsz,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            classes=target_classes,
            device=self.device,
            half=use_half,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        batch_detections: list[list[Detection]] = []
        for res in results:
            frame_dets: list[Detection] = []
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxys = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for xyxy, conf, cls_id in zip(xyxys, confs, clss, strict=False):
                    class_name = self.config.class_map.get(int(cls_id))
                    if class_name is None:
                        continue
                    frame_dets.append(
                        Detection(
                            xyxy=[round(float(v), 2) for v in xyxy.tolist()],
                            confidence=round(float(conf), 4),
                            class_id=int(cls_id),
                            class_name=class_name,
                        )
                    )
            batch_detections.append(frame_dets)

        return batch_detections, inference_ms
