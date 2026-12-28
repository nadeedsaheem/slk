"""Modular OCR backend protocol and lazy-loaded PaddleOCR adapter.

Keeps local Windows environments lightweight: `paddleocr` is imported ONLY when
`PaddleOCRBackend.load()` is invoked (intended for Google Colab GPU execution).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger("matchvision.classification.ocr_backend")


class OCRDependencyError(RuntimeError):
    """Raised when an optional OCR library (e.g., paddleocr) is not installed."""


@dataclass(frozen=True)
class OCRResult:
    """Normalized OCR detection result in pixel coordinates."""

    text: str
    confidence: float
    bbox_xyxy: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class OCRBackend(Protocol):
    """Swappable OCR engine interface used by both jersey OCR and helper tools."""

    name: str

    def read_text(self, image_bgr: np.ndarray) -> list[OCRResult]:
        """Run text detection + recognition on a BGR image."""
        ...


def _quad_to_xyxy(quad: Any) -> list[float]:
    arr = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    return [
        round(float(arr[:, 0].min()), 2),
        round(float(arr[:, 1].min()), 2),
        round(float(arr[:, 0].max()), 2),
        round(float(arr[:, 1].max()), 2),
    ]


class PaddleOCRBackend:
    """Lazy-loaded PaddleOCR adapter supporting both v2 and v3 result formats."""

    name = "paddleocr"

    def __init__(
        self,
        lang: str = "en",
        use_gpu: bool = True,
        min_confidence: float = 0.35,
    ) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self.min_confidence = min_confidence
        self._engine: Any = None

    def load(self) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRDependencyError(
                "PaddleOCR is not installed. Install it in Google Colab with:\n"
                "  pip install paddleocr paddlepaddle-gpu  # (or paddlepaddle for CPU)"
            ) from exc

        logger.info("Initializing PaddleOCR (lang=%s, use_gpu=%s)...", self.lang, self.use_gpu)
        try:
            # PaddleOCR 2.x signature
            self._engine = PaddleOCR(
                use_angle_cls=False, lang=self.lang, use_gpu=self.use_gpu, show_log=False
            )
        except (TypeError, ValueError):
            # PaddleOCR 3.x signature fallback (disable broken OneDNN/PIR & slow doc unwarping)
            device = "gpu" if self.use_gpu else "cpu"
            self._engine = PaddleOCR(
                lang=self.lang,
                device=device,
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )

    def read_text(self, image_bgr: np.ndarray) -> list[OCRResult]:
        if self._engine is None:
            self.load()

        if image_bgr is None or image_bgr.size == 0:
            return []

        if hasattr(self._engine, "predict"):
            raw = self._engine.predict(image_bgr)
        else:
            raw = self._engine.ocr(image_bgr, cls=False)
        return self._parse_output(raw)

    def _parse_output(self, raw: Any) -> list[OCRResult]:
        results: list[OCRResult] = []
        if not raw:
            return results

        # PaddleOCR v3 dict-style output
        first = raw[0] if isinstance(raw, list) else raw
        if isinstance(first, dict) and "rec_texts" in first:
            texts = first.get("rec_texts", [])
            scores = first.get("rec_scores", [])
            polys = first.get("rec_polys", first.get("dt_polys", []))
            for text, score, poly in zip(texts, scores, polys, strict=False):
                conf = float(score)
                if conf < self.min_confidence or not str(text).strip():
                    continue
                results.append(OCRResult(text=str(text).strip(), confidence=round(conf, 4), bbox_xyxy=_quad_to_xyxy(poly)))
            return results

        # PaddleOCR v2 nested list output: [[ [quad, (text, conf)], ... ]]
        lines = raw[0] if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list) else []
        for entry in lines:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            quad, text_info = entry[0], entry[1]
            if not isinstance(text_info, (list, tuple)) or len(text_info) < 2:
                continue
            text, conf = str(text_info[0]).strip(), float(text_info[1])
            if conf < self.min_confidence or not text:
                continue
            results.append(OCRResult(text=text, confidence=round(conf, 4), bbox_xyxy=_quad_to_xyxy(quad)))
        return results


class EasyOCRBackend:
    """Lazy-loaded EasyOCR adapter (PyTorch-based, avoids PaddlePaddle OneDNN issues)."""

    name = "easyocr"

    def __init__(
        self,
        lang: str = "en",
        use_gpu: bool = True,
        min_confidence: float = 0.35,
    ) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self.min_confidence = min_confidence
        self._reader: Any = None

    def load(self) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise OCRDependencyError(
                "EasyOCR is not installed. Install it in Google Colab with: pip install easyocr"
            ) from exc

        logger.info("Initializing EasyOCR (lang=%s, use_gpu=%s)...", self.lang, self.use_gpu)
        self._reader = easyocr.Reader([self.lang], gpu=self.use_gpu, verbose=False)

    def read_text(self, image_bgr: np.ndarray) -> list[OCRResult]:
        if self._reader is None:
            self.load()
        if image_bgr is None or image_bgr.size == 0:
            return []

        raw = self._reader.readtext(image_bgr)
        results: list[OCRResult] = []
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            quad, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            if conf < self.min_confidence or not text:
                continue
            results.append(
                OCRResult(text=text, confidence=round(conf, 4), bbox_xyxy=_quad_to_xyxy(quad))
            )
        return results


def create_ocr_backend(
    backend_name: str = "paddleocr",
    lang: str = "en",
    use_gpu: bool = True,
    min_confidence: float = 0.35,
) -> OCRBackend:
    """Factory helper returning a configured modular OCR backend."""
    normalized = backend_name.lower().strip()
    if normalized == "paddleocr":
        return PaddleOCRBackend(lang=lang, use_gpu=use_gpu, min_confidence=min_confidence)
    if normalized == "easyocr":
        return EasyOCRBackend(lang=lang, use_gpu=use_gpu, min_confidence=min_confidence)
    raise ValueError(
        f"Unsupported OCR backend '{backend_name}'. Supported: ('paddleocr', 'easyocr')."
    )
