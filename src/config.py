from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_rel(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def to_rel_posix(path: str | Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            p = p.relative_to(PROJECT_ROOT)
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def ensure_dir(path: str | Path) -> Path:
    p = resolve_rel(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    p = resolve_rel(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_json(data: Any, path: str | Path) -> Path:
    p = resolve_rel(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return p


def load_json(path: str | Path) -> Any:
    p = resolve_rel(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_count"] = torch.cuda.device_count()
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_total_vram_mb"] = round(props.total_memory / (1024 * 1024), 2)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            info["gpu_free_vram_mb"] = round(free_bytes / (1024 * 1024), 2)
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        import ultralytics

        info["ultralytics_version"] = ultralytics.__version__
    except Exception as exc:
        info["ultralytics_error"] = str(exc)

    return info
