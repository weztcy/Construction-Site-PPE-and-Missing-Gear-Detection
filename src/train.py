from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from src.config import ensure_dir, get_runtime_info, load_json, resolve_rel, save_json, sha256_file, to_rel_posix


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _create_smoke_dataset(
    prepared_dir: Path, smoke_dir: Path, max_train: int, max_val: int, class_names: list[str]
) -> Path:
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    for sp, limit in (("train", max_train), ("val", max_val)):
        (smoke_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (smoke_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
        imgs = sorted((prepared_dir / "images" / sp).iterdir())[:limit]
        for img_p in imgs:
            lbl_p = prepared_dir / "labels" / sp / f"{img_p.stem}.txt"
            shutil.copy2(img_p, smoke_dir / "images" / sp / img_p.name)
            if lbl_p.exists():
                shutil.copy2(lbl_p, smoke_dir / "labels" / sp / lbl_p.name)
            else:
                (smoke_dir / "labels" / sp / f"{img_p.stem}.txt").write_text("", encoding="utf-8")

    smoke_yaml = {
        "path": to_rel_posix(smoke_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(class_names)},
    }
    yaml_path = smoke_dir / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(smoke_yaml, f, sort_keys=False)
    return yaml_path


def _verify_smoke_reload_and_inference(
    best_ckpt: Path,
    sample_image: Path,
    imgsz: int,
    run_dir: Path,
    class_names: list[str],
    device: str,
) -> dict[str, Any]:
    """Reload checkpoint in a fresh Python process, inspect tensor shapes, and draw original-size overlay."""
    overlay_out = run_dir / "smoke_overlay.jpg"
    verify_script = f"""
import json, cv2, torch
from ultralytics import YOLO

model = YOLO({str(best_ckpt)!r})
im = cv2.imread({str(sample_image)!r})
orig_h, orig_w = im.shape[:2]
x = torch.zeros((1, 3, {imgsz}, {imgsz}), dtype=torch.float32)
with torch.no_grad():
    raw_out = model.model.to('cpu')(x)
raw_shape = list(raw_out[0].shape) if isinstance(raw_out, (tuple, list)) else list(raw_out.shape)

preds = model.predict(source={str(sample_image)!r}, imgsz={imgsz}, conf=0.05, device={device!r}, verbose=False)
res = preds[0]
boxes = res.boxes
xyxy = boxes.xyxy.cpu().numpy().tolist() if boxes is not None and len(boxes) else []
cls_ids = [int(c) for c in boxes.cls.cpu().numpy().tolist()] if boxes is not None and len(boxes) else []
confs = boxes.conf.cpu().numpy().tolist() if boxes is not None and len(boxes) else []

plotted = res.plot()
assert plotted.shape[0] == orig_h and plotted.shape[1] == orig_w, (plotted.shape, orig_h, orig_w)
cv2.imwrite({str(overlay_out)!r}, plotted)
print(json.dumps({{
    "orig_size": [orig_w, orig_h],
    "overlay_size": [int(plotted.shape[1]), int(plotted.shape[0])],
    "dummy_input_shape": list(x.shape),
    "raw_model_output_shape": raw_shape,
    "num_detections_conf005": len(xyxy),
    "detected_class_ids": sorted(set(cls_ids)),
    "valid_class_id_range": all(0 <= c < {len(class_names)} for c in cls_ids),
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", verify_script],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def run_train(
    cfg: dict[str, Any],
    experiment: str,
    run_id: str,
    smoke_test: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    from ultralytics import YOLO

    if experiment not in cfg["experiments"]:
        raise ValueError(f"Unknown experiment '{experiment}'. Available: {list(cfg['experiments'].keys())}")

    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    artifacts_dir = resolve_rel(cfg["project"]["artifacts_dir"])
    runs_dir = ensure_dir(artifacts_dir / "runs")
    run_dir = ensure_dir(runs_dir / run_id)
    prepared_dir = artifacts_dir / "data" / "prepared"
    splits_csv = artifacts_dir / "data" / "splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError("splits.csv not found. Run 'prepare' before 'train'.")

    splits_sha256 = sha256_file(splits_csv)
    exp_cfg = dict(cfg["experiments"][experiment])
    class_names = cfg["classes"]["names"]

    if smoke_test:
        sm_cfg = cfg["experiments"]["smoke_test"]
        data_yaml = _create_smoke_dataset(
            prepared_dir,
            run_dir / "smoke_data",
            int(sm_cfg["max_train_images"]),
            int(sm_cfg["max_val_images"]),
            class_names,
        )
        epochs = int(sm_cfg["epochs"])
        imgsz = int(sm_cfg.get("imgsz", exp_cfg["imgsz"]))
        batch = int(sm_cfg["batch"])
        workers = int(sm_cfg.get("workers", 0))
    else:
        data_yaml = prepared_dir / "data.yaml"
        epochs = int(exp_cfg["epochs"])
        imgsz = int(exp_cfg["imgsz"])
        batch = int(exp_cfg["batch"])
        workers = int(exp_cfg.get("workers", 0))

    device = "0" if torch.cuda.is_available() else "cpu"
    model_weights = exp_cfg["model"]

    if resume:
        last_pt = run_dir / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Cannot resume: {last_pt} does not exist.")
        model_weights = str(last_pt)

    effective_batch = batch
    oom_fallback_events: list[str] = []

    while True:
        try:
            model = YOLO(model_weights)
            train_kwargs: dict[str, Any] = {
                "data": to_rel_posix(data_yaml),
                "epochs": epochs,
                "imgsz": imgsz,
                "batch": effective_batch,
                "nbs": int(exp_cfg.get("nbs", 64)),
                "optimizer": exp_cfg.get("optimizer", "AdamW"),
                "lr0": float(exp_cfg.get("lr0", 0.001)),
                "lrf": float(exp_cfg.get("lrf", 0.01)),
                "weight_decay": float(exp_cfg.get("weight_decay", 0.0005)),
                "warmup_epochs": float(exp_cfg.get("warmup_epochs", 3.0)),
                "patience": int(exp_cfg.get("patience", 15)),
                "amp": bool(exp_cfg.get("amp", True)) if device != "cpu" else False,
                "device": device,
                "workers": workers,
                "seed": seed,
                "deterministic": bool(cfg["project"].get("deterministic", True)),
                "project": str(runs_dir.resolve()),
                "name": run_id,
                "exist_ok": True,
                "val": True,
                "save": True,
                "plots": False,
                "verbose": True,
                "mosaic": float(exp_cfg.get("mosaic", 1.0)),
                "mixup": float(exp_cfg.get("mixup", 0.0)),
                "hsv_h": float(exp_cfg.get("hsv_h", 0.015)),
                "hsv_s": float(exp_cfg.get("hsv_s", 0.7)),
                "hsv_v": float(exp_cfg.get("hsv_v", 0.4)),
                "fliplr": float(exp_cfg.get("fliplr", 0.5)),
                "flipud": float(exp_cfg.get("flipud", 0.0)),
                "scale": float(exp_cfg.get("scale", 0.5)),
                "translate": float(exp_cfg.get("translate", 0.1)),
                "close_mosaic": int(exp_cfg.get("close_mosaic", 10)),
            }
            if resume:
                train_kwargs["resume"] = True

            model.train(**train_kwargs)
            break
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "out of memory" in msg and device != "cpu":
                torch.cuda.empty_cache()
                if effective_batch > 2:
                    next_batch = max(2, effective_batch // 2)
                    oom_fallback_events.append(
                        f"CUDA OOM at batch={effective_batch}, imgsz={imgsz}; retrying with batch={next_batch}"
                    )
                    effective_batch = next_batch
                elif imgsz > 640:
                    next_imgsz = 800 if imgsz > 800 else 640
                    oom_fallback_events.append(
                        f"CUDA OOM at batch={effective_batch}, imgsz={imgsz}; reducing imgsz to {next_imgsz}"
                    )
                    imgsz = next_imgsz
                else:
                    raise
            else:
                raise

    results_csv = run_dir / "results.csv"
    epoch_rows: list[dict[str, str]] = []
    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                epoch_rows.append({k.strip(): v.strip() for k, v in row.items()})

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    ckpt_for_check = best_pt if best_pt.exists() else last_pt

    smoke_verification = None
    if smoke_test:
        val_imgs = sorted((run_dir / "smoke_data" / "images" / "val").iterdir())
        smoke_verification = _verify_smoke_reload_and_inference(
            ckpt_for_check, val_imgs[0], imgsz, run_dir, class_names, device
        )
        # Check finite loss values in results.csv
        losses_finite = True
        for row in epoch_rows:
            for k, v in row.items():
                if "loss" in k.lower():
                    try:
                        if not np.isfinite(float(v)):
                            losses_finite = False
                    except ValueError:
                        losses_finite = False
        smoke_verification["losses_finite"] = losses_finite
        smoke_verification["epochs_logged"] = len(epoch_rows)
        smoke_verification["best_checkpoint_exists"] = best_pt.exists()
        smoke_verification["last_checkpoint_exists"] = last_pt.exists()
        save_json(smoke_verification, run_dir / "smoke_verification.json")

    metadata = {
        "run_id": run_id,
        "experiment": experiment,
        "smoke_test": smoke_test,
        "seed": seed,
        "splits_csv_path": to_rel_posix(splits_csv),
        "splits_csv_sha256": splits_sha256,
        "model_architecture": exp_cfg["model"],
        "weights_source": exp_cfg.get("weights_source", exp_cfg["model"]),
        "imgsz_requested": int(exp_cfg["imgsz"]),
        "imgsz_actual": imgsz,
        "batch_requested": batch,
        "batch_actual": effective_batch,
        "nbs": int(exp_cfg.get("nbs", 64)),
        "epochs_configured": epochs,
        "epochs_completed": len(epoch_rows),
        "optimizer": exp_cfg.get("optimizer", "AdamW"),
        "lr0": float(exp_cfg.get("lr0", 0.001)),
        "lrf": float(exp_cfg.get("lrf", 0.01)),
        "device": device,
        "oom_fallback_events": oom_fallback_events,
        "runtime": get_runtime_info(),
        "best_checkpoint": to_rel_posix(best_pt) if best_pt.exists() else None,
        "best_checkpoint_sha256": sha256_file(best_pt) if best_pt.exists() else None,
        "last_checkpoint": to_rel_posix(last_pt) if last_pt.exists() else None,
        "last_checkpoint_sha256": sha256_file(last_pt) if last_pt.exists() else None,
        "results_csv": to_rel_posix(results_csv) if results_csv.exists() else None,
        "smoke_verification": smoke_verification,
    }
    save_json(metadata, run_dir / "run_metadata.json")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return metadata
