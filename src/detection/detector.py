"""Real-time YOLO object detector with configurable classes, thresholds, and resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from src.detection.model_loader import DeviceInfo, get_class_names, load_yolo_model


@dataclass(frozen=True)
class Detection:
    """Single object detection result in image pixel coordinates."""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


def deduplicate_detections(
    detections: Sequence[Detection],
    iou_threshold: float = 0.55,
    containment_threshold: float = 0.72,
) -> List[Detection]:
    """Suppress duplicate or nested detections across different COCO classes on the same object."""
    if len(detections) <= 1:
        return list(detections)

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []

    for cand in ordered:
        ax1, ay1, ax2, ay2 = cand.bbox
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        duplicate = False
        for ref in kept:
            bx1, by1, bx2, by2 = ref.bbox
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0.0:
                continue
            area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
            iou = inter / (area_a + area_b - inter)
            containment = inter / min(area_a, area_b)
            if iou >= iou_threshold or containment >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class ObjectDetector:
    """Configurable YOLO-based detector for conveyor belt objects."""

    def __init__(
        self,
        model_path: str = "models/yolo11n.pt",
        model_name: str = "yolo11n.pt",
        device: str = "auto",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_resolution: Union[int, Sequence[int]] = (640, 640),
        target_classes: Optional[Sequence[Union[str, int]]] = None,
        excluded_classes: Optional[Sequence[Union[str, int]]] = ("person",),
        max_detections: int = 50,
        half_precision: bool = True,
        agnostic_nms_iou: float = 0.55,
        containment_thresh: float = 0.72,
        model: Optional[Any] = None,
        device_info: Optional[DeviceInfo] = None,
    ) -> None:
        if model is None:
            self.model, self.device_info = load_yolo_model(
                model_path=model_path,
                model_name=model_name,
                requested_device=device,
            )
        else:
            self.model = model
            self.device_info = device_info or DeviceInfo(
                device="cpu",
                requested=device,
                cuda_available=False,
                gpu_name=None,
                vram_gb=None,
                half_supported=False,
            )

        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_resolution = self._normalize_imgsz(input_resolution)
        self.max_detections = int(max_detections)
        self.half_precision = bool(half_precision and self.device_info.half_supported)
        self.agnostic_nms_iou = float(agnostic_nms_iou)
        self.containment_thresh = float(containment_thresh)

        self.class_names: Dict[int, str] = get_class_names(self.model)
        self._name_to_id: Dict[str, int] = {v.lower(): k for k, v in self.class_names.items()}
        self._allowed_class_ids: Optional[Set[int]] = None
        self._excluded_class_ids: Set[int] = set()
        self.configure_classes(target_classes or [], excluded_classes or [])

        # Warm up CUDA kernels once so first live frame has no compilation latency spike
        if self.device_info.device.startswith("cuda"):
            try:
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                self.model.predict(
                    source=dummy,
                    imgsz=self.input_resolution,
                    device=self.device_info.device,
                    verbose=False,
                )
            except Exception:
                pass

    @staticmethod
    def _normalize_imgsz(res: Union[int, Sequence[int]]) -> Union[int, Tuple[int, int]]:
        if isinstance(res, int):
            return int(res)
        vals = [int(v) for v in res]
        if len(vals) == 1:
            return vals[0]
        if len(vals) >= 2:
            # Ultralytics expects (height, width) when passing a tuple
            return (vals[1], vals[0])
        return 640

    def set_confidence(self, conf: float) -> None:
        self.confidence_threshold = min(0.99, max(0.01, float(conf)))

    def set_resolution(self, width: int, height: Optional[int] = None) -> None:
        if height is None:
            self.input_resolution = int(width)
        else:
            self.input_resolution = (int(height), int(width))

    def _resolve_class_tokens(self, tokens: Iterable[Union[str, int]]) -> Set[int]:
        resolved: Set[int] = set()
        for item in tokens:
            if isinstance(item, int) or (isinstance(item, str) and item.strip().isdigit()):
                resolved.add(int(item))
            elif isinstance(item, str):
                key = item.strip().lower()
                if key in self._name_to_id:
                    resolved.add(self._name_to_id[key])
        return resolved

    def configure_classes(
        self,
        target_classes: Sequence[Union[str, int]],
        excluded_classes: Sequence[Union[str, int]],
    ) -> None:
        """Configure included and excluded object classes."""
        target_ids = self._resolve_class_tokens(target_classes)
        self._excluded_class_ids = self._resolve_class_tokens(excluded_classes)
        self._allowed_class_ids = target_ids if target_ids else None

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Run object detection on a single BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
            supports_half_arg = "half" in DEFAULT_CFG_DICT
        except Exception:
            supports_half_arg = False

        predict_kwargs: Dict[str, Any] = {
            "source": frame_bgr,
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "imgsz": self.input_resolution,
            "device": self.device_info.device,
            "max_det": self.max_detections,
            "verbose": False,
        }
        if supports_half_arg and self.half_precision:
            predict_kwargs["half"] = True
        if self._allowed_class_ids is not None:
            filtered = sorted(self._allowed_class_ids - self._excluded_class_ids)
            if filtered:
                predict_kwargs["classes"] = filtered

        results = self.model.predict(**predict_kwargs)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)

        detections: List[Detection] = []
        for box, conf, cls_id in zip(xyxy, confs, clss):
            cid = int(cls_id)
            if cid in self._excluded_class_ids:
                continue
            if self._allowed_class_ids is not None and cid not in self._allowed_class_ids:
                continue
            cname = self.class_names.get(cid, str(cid))
            detections.append(
                Detection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(conf),
                    class_id=cid,
                    class_name=cname,
                )
            )

        return deduplicate_detections(
            detections,
            iou_threshold=self.agnostic_nms_iou,
            containment_threshold=self.containment_thresh,
        )
