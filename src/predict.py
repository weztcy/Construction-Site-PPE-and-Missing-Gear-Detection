from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import ensure_dir, load_json, resolve_rel, save_json, sha256_file, to_rel_posix
from src.prepare import boxes_letterbox_to_orig, letterbox_image


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PPE_CLASSES = {"helmet", "gloves", "vest", "boots", "goggles"}
NO_PPE_CLASSES = {"no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"}
CONTEXT_CLASSES = {"Person", "forklift"}


def color_for_class(cname: str) -> tuple[int, int, int]:
    """BGR colors distinguishing PPE (green), missing-gear no_* (red/orange), and context (blue/amber)."""
    if cname in PPE_CLASSES:
        return (72, 200, 64)  # Green
    if cname in NO_PPE_CLASSES:
        return (48, 64, 245)  # Red
    return (235, 165, 45)  # Blue/cyan-ish for context


def draw_overlay(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw bounding boxes, labels, confidence, and a legend distinguishing PPE vs no_* vs context."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 400)))
    font_scale = max(0.45, min(0.85, min(h, w) / 900.0))

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox_xyxy"])
        cname = det["class_name"]
        conf = det["confidence"]
        col = color_for_class(cname)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thickness)
        label = f"{cname} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ly = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ly - th - 6), (min(w, x1 + tw + 6), ly + 2), col, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ly - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Legend box at top-left
    legend_items = [
        ("APD (helmet/vest/gloves/boots/goggles)", (72, 200, 64)),
        ("Tanpa APD (no_*)", (48, 64, 245)),
        ("Konteks (Person/forklift)", (235, 165, 45)),
    ]
    pad_x, pad_y = 10, 10
    row_h = 22
    box_w = min(w - 20, 355)
    box_h = 12 + len(legend_items) * row_h
    overlay = canvas.copy()
    cv2.rectangle(overlay, (pad_x, pad_y), (pad_x + box_w, pad_y + box_h), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    for idx, (text, col) in enumerate(legend_items):
        cy = pad_y + 18 + idx * row_h
        cv2.rectangle(canvas, (pad_x + 8, cy - 10), (pad_x + 22, cy + 2), col, -1)
        cv2.putText(
            canvas,
            text,
            (pad_x + 30, cy + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )

    return canvas


def load_protocol_predictor(protocol_path: str | Path) -> dict[str, Any]:
    from ultralytics import YOLO

    proto = load_json(protocol_path)
    sel = proto["selected_model"]
    ckpt_path = resolve_rel(sel["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != sel["checkpoint_sha256"]:
        raise ValueError(
            f"Checkpoint hash mismatch: expected {sel['checkpoint_sha256']}, got {actual_sha}"
        )
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(ckpt_path))
    return {
        "protocol": proto,
        "model": model,
        "device": device,
        "imgsz": int(sel["imgsz"]),
        "conf_threshold": float(sel["conf_threshold"]),
        "nms_iou": float(sel["nms_iou"]),
        "max_det": int(sel["max_det"]),
        "class_names": proto["classes"],
        "letterbox_color": tuple(
            int(c) for c in proto["preprocessing"].get("letterbox_color", [114, 114, 114])
        ),
    }


def predict_single_image(
    predictor: dict[str, Any],
    image_path: Path,
    conf_override: float | None = None,
    allowed_classes: set[str] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run deterministic letterbox preprocessing + YOLO inference + unpadding back to original dims."""
    with Image.open(image_path) as im:
        im_t = ImageOps.exif_transpose(im).convert("RGB")
        orig_rgb = np.asarray(im_t)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    orig_h, orig_w = orig_bgr.shape[:2]

    imgsz = predictor["imgsz"]
    lb_color = predictor["letterbox_color"]
    lb_bgr, ratio, pad = letterbox_image(orig_bgr, (imgsz, imgsz), color=lb_color)

    conf_t = predictor["conf_threshold"] if conf_override is None else float(conf_override)
    res_list = predictor["model"].predict(
        source=lb_bgr,
        imgsz=imgsz,
        conf=conf_t,
        iou=predictor["nms_iou"],
        max_det=predictor["max_det"],
        device=predictor["device"],
        verbose=False,
    )
    res = res_list[0]
    class_names = predictor["class_names"]
    detections: list[dict[str, Any]] = []

    if res.boxes is not None and len(res.boxes) > 0:
        lb_xyxy = res.boxes.xyxy.cpu().numpy()
        orig_xyxy = boxes_letterbox_to_orig(lb_xyxy, ratio, pad, orig_w, orig_h)
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cid in zip(orig_xyxy, confs, clss):
            cname = class_names[int(cid)]
            if allowed_classes is not None and cname not in allowed_classes:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.tolist())
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                {
                    "class_id": int(cid),
                    "class_name": cname,
                    "confidence": round(float(conf), 6),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                }
            )

    detections.sort(key=lambda d: -d["confidence"])
    overlay_bgr = draw_overlay(orig_bgr, detections)
    payload = {
        "image_name": image_path.name,
        "source_path": to_rel_posix(image_path),
        "original_dimensions": {"width": orig_w, "height": orig_h},
        "preprocessing": {
            "imgsz": imgsz,
            "letterbox_ratio": round(ratio, 6),
            "letterbox_pad_xy": [round(pad[0], 2), round(pad[1], 2)],
            "normalize_range": predictor["protocol"]["preprocessing"].get("normalize_range", [0.0, 1.0]),
        },
        "conf_threshold": conf_t,
        "detection_count": len(detections),
        "detections": detections,
    }
    return payload, overlay_bgr


def _unique_output_stem(src_path: Path, seen_stems: set[str]) -> str:
    stem = src_path.stem
    if stem not in seen_stems:
        seen_stems.add(stem)
        return stem
    short_hash = hashlib.sha256(str(src_path).encode("utf-8")).hexdigest()[:8]
    unique = f"{stem}_{short_hash}"
    seen_stems.add(unique)
    return unique


def run_predict(
    protocol_path: str,
    input_path: str,
    output_dir: str,
    conf_override: float | None = None,
) -> dict[str, Any]:
    in_p = resolve_rel(input_path)
    out_p = ensure_dir(output_dir)
    overlays_dir = ensure_dir(out_p / "overlays")
    json_dir = ensure_dir(out_p / "json")

    if not in_p.exists():
        summary = {
            "status": "error",
            "error_type": "path_not_found",
            "message": f"Input path does not exist: {input_path}",
            "input_path": input_path,
            "results": [],
        }
        save_json(summary, out_p / "summary.json")
        raise FileNotFoundError(summary["message"])

    predictor = load_protocol_predictor(protocol_path)

    if in_p.is_file():
        files_to_process = [in_p]
    elif in_p.is_dir():
        files_to_process = sorted(p for p in in_p.rglob("*") if p.is_file())
    else:
        raise ValueError(f"Unsupported input path type: {input_path}")

    seen_stems: set[str] = set()
    file_statuses: list[dict[str, Any]] = []
    success_count = 0
    error_count = 0

    for fp in files_to_process:
        ext = fp.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTS:
            error_count += 1
            file_statuses.append(
                {
                    "file": to_rel_posix(fp),
                    "status": "error_unsupported_format",
                    "error": f"Unsupported file extension '{ext}'",
                    "json_output": "",
                    "overlay_output": "",
                    "detection_count": 0,
                }
            )
            continue

        try:
            payload, overlay_bgr = predict_single_image(
                predictor, fp, conf_override=conf_override
            )
            out_stem = _unique_output_stem(fp, seen_stems)
            json_out = json_dir / f"{out_stem}.json"
            overlay_out = overlays_dir / f"{out_stem}_overlay.png"
            save_json(payload, json_out)
            cv2.imwrite(str(overlay_out), overlay_bgr)

            success_count += 1
            file_statuses.append(
                {
                    "file": to_rel_posix(fp),
                    "status": "ok",
                    "error": "",
                    "json_output": to_rel_posix(json_out),
                    "overlay_output": to_rel_posix(overlay_out),
                    "detection_count": payload["detection_count"],
                }
            )
        except Exception as exc:
            error_count += 1
            file_statuses.append(
                {
                    "file": to_rel_posix(fp),
                    "status": "error_corrupt_or_unreadable",
                    "error": str(exc),
                    "json_output": "",
                    "overlay_output": "",
                    "detection_count": 0,
                }
            )

    status_csv = out_p / "file_statuses.csv"
    with status_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "status",
                "error",
                "json_output",
                "overlay_output",
                "detection_count",
            ],
        )
        writer.writeheader()
        writer.writerows(file_statuses)

    summary = {
        "status": "ok" if success_count > 0 else "error_all_failed",
        "protocol_path": protocol_path,
        "input_path": input_path,
        "output_dir": to_rel_posix(out_p),
        "total_files": len(files_to_process),
        "success_count": success_count,
        "error_count": error_count,
        "results": file_statuses,
    }
    save_json(summary, out_p / "summary.json")

    if in_p.is_file() and success_count == 0:
        raise RuntimeError(
            f"Failed to run inference on single file '{input_path}': {file_statuses[0]['error']}"
        )
    return summary
