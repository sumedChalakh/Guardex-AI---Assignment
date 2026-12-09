"""Model loading, device resolution (CUDA/CPU fallback), and weight management."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.utils.logger import setup_logger

logger = setup_logger("guardex.model_loader")


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved compute device metadata."""

    device: str  # "cuda:0" or "cpu"
    requested: str
    cuda_available: bool
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    half_supported: bool


def resolve_device(requested_device: str = "auto") -> DeviceInfo:
    """Resolve compute device with automatic CPU fallback when CUDA is unavailable."""
    req = (requested_device or "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None

    if cuda_ok:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
        except Exception as exc:
            logger.warning("CUDA reported available but querying device failed: %s", exc)
            cuda_ok = False

    if req == "cpu":
        return DeviceInfo(
            device="cpu",
            requested=req,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            half_supported=False,
        )

    if req in {"auto", "cuda", "cuda:0", "0", "gpu"}:
        if cuda_ok:
            return DeviceInfo(
                device="cuda:0",
                requested=req,
                cuda_available=True,
                gpu_name=gpu_name,
                vram_gb=vram_gb,
                half_supported=True,
            )
        if req != "auto":
            logger.warning("CUDA requested ('%s') but unavailable; falling back to CPU.", req)
        return DeviceInfo(
            device="cpu",
            requested=req,
            cuda_available=False,
            gpu_name=None,
            vram_gb=None,
            half_supported=False,
        )

    logger.warning("Unrecognized device '%s'; falling back to auto resolution.", req)
    return resolve_device("auto")


def load_yolo_model(
    model_path: str | Path = "models/yolo11n.pt",
    model_name: str = "yolo11n.pt",
    requested_device: str = "auto",
) -> tuple[Any, DeviceInfo]:
    """Load an Ultralytics YOLO model, downloading official weights if missing."""
    from ultralytics import YOLO

    device_info = resolve_device(requested_device)
    target_path = Path(model_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if not target_path.exists():
        logger.info("Model weights not found at %s. Downloading official '%s'...", target_path, model_name)
        model = YOLO(model_name)
        # Ultralytics typically saves downloaded weights in the current working directory
        cwd_weights = Path(model_name)
        if cwd_weights.exists() and cwd_weights.resolve() != target_path.resolve():
            shutil.move(str(cwd_weights), str(target_path))
            model = YOLO(str(target_path))
        elif getattr(model, "ckpt_path", None):
            ckpt = Path(str(model.ckpt_path))
            if ckpt.exists() and ckpt.resolve() != target_path.resolve():
                shutil.copy2(str(ckpt), str(target_path))
                model = YOLO(str(target_path))
    else:
        model = YOLO(str(target_path))

    try:
        model.to(device_info.device)
    except Exception as exc:
        logger.warning("Failed to move model to %s (%s). Falling back to CPU.", device_info.device, exc)
        device_info = resolve_device("cpu")
        model.to("cpu")

    logger.info(
        "Loaded model '%s' on %s (GPU=%s, VRAM=%s GB)",
        target_path.name,
        device_info.device,
        device_info.gpu_name or "None",
        device_info.vram_gb or 0.0,
    )
    return model, device_info


def get_class_names(model: Any) -> Dict[int, str]:
    """Extract {class_id: class_name} mapping from a loaded YOLO model."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {idx: str(v) for idx, v in enumerate(names)}
    return {}
