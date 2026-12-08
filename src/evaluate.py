from __future__ import annotations

import csv
import datetime as dt
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.config import ensure_dir, load_json, resolve_rel, save_json, sha256_file, to_rel_posix


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def load_split_ground_truth(
    splits_csv: Path, target_split: str, class_names: list[str]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with splits_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != target_split:
                continue
            w = int(row["width"])
            h = int(row["height"])
            lbl_p = resolve_rel(row["prepared_label_path"])
            gt_boxes: list[dict[str, Any]] = []
            if lbl_p.exists():
                for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    parts = ln.split()
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(v) for v in parts[1:])
                    x1 = (xc - bw / 2.0) * w
                    y1 = (yc - bh / 2.0) * h
                    x2 = (xc + bw / 2.0) * w
                    y2 = (yc + bh / 2.0) * h
                    gt_boxes.append(
                        {
                            "class_id": cid,
                            "class_name": class_names[cid],
                            "xyxy": [x1, y1, x2, y2],
                            "area_norm": bw * bh,
                        }
                    )
            records.append(
                {
                    "image_id": row["image_id"],
                    "sample_id": row["sample_id"],
                    "group_id": row["group_id"],
                    "image_path": row["prepared_image_path"],
                    "label_path": row["prepared_label_path"],
                    "width": w,
                    "height": h,
                    "orientation": row["orientation"],
                    "gt_boxes": gt_boxes,
                }
            )
    return records


def run_batch_inference(
    model: Any,
    gt_records: list[dict[str, Any]],
    imgsz: int,
    nms_iou: float,
    max_det: int,
    min_conf: float,
    device: str,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Run Ultralytics prediction per image on original images and record latency."""
    preds_by_id: dict[str, list[dict[str, Any]]] = {}
    # Warmup on first image
    if gt_records:
        first_img = str(resolve_rel(gt_records[0]["image_path"]))
        _ = model.predict(
            source=first_img,
            imgsz=imgsz,
            conf=min_conf,
            iou=nms_iou,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()

    total_time_s = 0.0
    for rec in gt_records:
        img_p = str(resolve_rel(rec["image_path"]))
        t0 = time.perf_counter()
        res_list = model.predict(
            source=img_p,
            imgsz=imgsz,
            conf=min_conf,
            iou=nms_iou,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time_s += time.perf_counter() - t0

        res = res_list[0]
        box_list: list[dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            conf_arr = res.boxes.conf.cpu().numpy()
            cls_arr = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cid in zip(xyxy_arr, conf_arr, cls_arr):
                box_list.append(
                    {
                        "class_id": int(cid),
                        "confidence": float(conf),
                        "xyxy": [float(v) for v in box.tolist()],
                    }
                )
        # Sort descending by confidence
        box_list.sort(key=lambda b: -b["confidence"])
        preds_by_id[rec["image_id"]] = box_list

    latency_ms = (total_time_s / max(1, len(gt_records))) * 1000.0
    return preds_by_id, latency_ms


def match_predictions_at_threshold(
    gt_records: list[dict[str, Any]],
    preds_by_id: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    conf_thresh: float,
    iou_thresh: float = 0.50,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Match class-by-class predictions >= conf_thresh against GT using greedy 1-to-1 IoU."""
    per_cls_counts: dict[str, dict[str, int]] = {
        c: {"gt_count": 0, "pred_count": 0, "tp": 0, "fp": 0, "fn": 0} for c in class_names
    }
    per_image_outcomes: list[dict[str, Any]] = []

    for rec in gt_records:
        img_id = rec["image_id"]
        gt_boxes = rec["gt_boxes"]
        preds = [
            p for p in preds_by_id.get(img_id, []) if p["confidence"] >= conf_thresh
        ]

        img_tp = 0
        img_fp = 0
        img_fn = 0
        missed_boxes = []
        fp_boxes = []

        for cid, cname in enumerate(class_names):
            gt_c = [g for g in gt_boxes if g["class_id"] == cid]
            pred_c = sorted(
                [p for p in preds if p["class_id"] == cid],
                key=lambda x: -x["confidence"],
            )
            per_cls_counts[cname]["gt_count"] += len(gt_c)
            per_cls_counts[cname]["pred_count"] += len(pred_c)

            if not gt_c and not pred_c:
                continue

            gt_arr = np.array([g["xyxy"] for g in gt_c], dtype=np.float64) if gt_c else np.zeros((0, 4))
            pred_arr = np.array([p["xyxy"] for p in pred_c], dtype=np.float64) if pred_c else np.zeros((0, 4))
            ious = compute_iou_matrix(pred_arr, gt_arr)

            matched_gt: set[int] = set()
            tp_c = 0
            fp_c = 0
            for pi, p in enumerate(pred_c):
                if len(gt_c) == 0:
                    fp_c += 1
                    fp_boxes.append({"class_name": cname, "confidence": p["confidence"], "xyxy": p["xyxy"], "reason": "no_gt_of_class"})
                    continue
                best_gi = int(np.argmax(ious[pi]))
                best_iou = float(ious[pi, best_gi])
                if best_iou >= iou_thresh and best_gi not in matched_gt:
                    matched_gt.add(best_gi)
                    tp_c += 1
                else:
                    fp_c += 1
                    fp_boxes.append(
                        {
                            "class_name": cname,
                            "confidence": p["confidence"],
                            "xyxy": p["xyxy"],
                            "best_same_class_iou": best_iou,
                            "reason": "duplicate_detection" if best_gi in matched_gt else "background_or_low_iou",
                        }
                    )

            fn_c = len(gt_c) - len(matched_gt)
            for gi, g in enumerate(gt_c):
                if gi not in matched_gt:
                    missed_boxes.append(
                        {
                            "class_name": cname,
                            "xyxy": g["xyxy"],
                            "area_norm": g["area_norm"],
                        }
                    )

            per_cls_counts[cname]["tp"] += tp_c
            per_cls_counts[cname]["fp"] += fp_c
            per_cls_counts[cname]["fn"] += fn_c
            img_tp += tp_c
            img_fp += fp_c
            img_fn += fn_c

        per_image_outcomes.append(
            {
                "image_id": img_id,
                "image_path": rec["image_path"],
                "width": rec["width"],
                "height": rec["height"],
                "gt_count": len(gt_boxes),
                "pred_count": len(preds),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "missed_boxes": missed_boxes,
                "fp_boxes": fp_boxes,
            }
        )

    metrics_by_class: dict[str, dict[str, Any]] = {}
    for cname, cnt in per_cls_counts.items():
        tp, fp, fn = cnt["tp"], cnt["fp"], cnt["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        if prec is not None and rec is not None and (prec + rec) > 0:
            f1 = 2.0 * prec * rec / (prec + rec)
        elif (tp + fp + fn) > 0 and cnt["gt_count"] > 0:
            f1 = 0.0
        else:
            f1 = None
        metrics_by_class[cname] = {
            **cnt,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    return metrics_by_class, per_image_outcomes


def analyze_pair_conflicts(
    gt_records: list[dict[str, Any]],
    preds_by_id: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    pairs: list[list[str]],
    conf_thresh: float,
    pair_iou_thresh: float,
    out_dir: Path,
) -> dict[str, Any]:
    """Identify overlapping PPE vs no_* predictions and inspect against GT."""
    conflict_rows: list[dict[str, Any]] = []
    pair_summary = Counter()

    name_to_id = {n: i for i, n in enumerate(class_names)}
    overlays_dir = ensure_dir(out_dir / "conflict_overlays")
    saved_overlays = 0

    for rec in gt_records:
        img_id = rec["image_id"]
        preds = [
            p for p in preds_by_id.get(img_id, []) if p["confidence"] >= conf_thresh
        ]
        gt_boxes = rec["gt_boxes"]

        img_conflicts = []
        for ppe_cls, no_cls in pairs:
            ppe_id = name_to_id[ppe_cls]
            no_id = name_to_id[no_cls]
            ppe_preds = [p for p in preds if p["class_id"] == ppe_id]
            no_preds = [p for p in preds if p["class_id"] == no_id]
            if not ppe_preds or not no_preds:
                continue
            arr_a = np.array([p["xyxy"] for p in ppe_preds], dtype=np.float64)
            arr_b = np.array([p["xyxy"] for p in no_preds], dtype=np.float64)
            ious = compute_iou_matrix(arr_a, arr_b)
            for i, pa in enumerate(ppe_preds):
                for j, pb in enumerate(no_preds):
                    iou_val = float(ious[i, j])
                    if iou_val >= pair_iou_thresh:
                        pair_label = f"{ppe_cls}/{no_cls}"
                        pair_summary[pair_label] += 1
                        # Check GT overlap for both boxes
                        gt_ppe = [g for g in gt_boxes if g["class_id"] == ppe_id]
                        gt_no = [g for g in gt_boxes if g["class_id"] == no_id]
                        iou_gt_ppe = (
                            float(
                                np.max(
                                    compute_iou_matrix(
                                        np.array([pa["xyxy"]]),
                                        np.array([g["xyxy"] for g in gt_ppe]),
                                    )
                                )
                            )
                            if gt_ppe
                            else 0.0
                        )
                        iou_gt_no = (
                            float(
                                np.max(
                                    compute_iou_matrix(
                                        np.array([pb["xyxy"]]),
                                        np.array([g["xyxy"] for g in gt_no]),
                                    )
                                )
                            )
                            if gt_no
                            else 0.0
                        )
                        row = {
                            "image_id": img_id,
                            "pair": pair_label,
                            "ppe_conf": round(pa["confidence"], 4),
                            "no_ppe_conf": round(pb["confidence"], 4),
                            "overlap_iou": round(iou_val, 4),
                            "max_gt_ppe_iou": round(iou_gt_ppe, 4),
                            "max_gt_no_ppe_iou": round(iou_gt_no, 4),
                            "ppe_xyxy": [round(v, 1) for v in pa["xyxy"]],
                            "no_ppe_xyxy": [round(v, 1) for v in pb["xyxy"]],
                        }
                        conflict_rows.append(row)
                        img_conflicts.append((ppe_cls, pa["xyxy"], pa["confidence"], no_cls, pb["xyxy"], pb["confidence"]))

        if img_conflicts and saved_overlays < 12:
            img = cv2.imread(str(resolve_rel(rec["image_path"])))
            for ppe_c, b1, c1, no_c, b2, c2 in img_conflicts:
                cv2.rectangle(img, (int(b1[0]), int(b1[1])), (int(b1[2]), int(b1[3])), (0, 220, 80), 2)
                cv2.putText(img, f"{ppe_c} {c1:.2f}", (int(b1[0]), max(15, int(b1[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 80), 2)
                cv2.rectangle(img, (int(b2[0]), int(b2[1])), (int(b2[2]), int(b2[3])), (0, 70, 255), 2)
                cv2.putText(img, f"{no_c} {c2:.2f}", (int(b2[0]), min(rec["height"] - 6, int(b2[3]) + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 70, 255), 2)
            cv2.imwrite(str(overlays_dir / f"{img_id}_conflict.jpg"), img)
            saved_overlays += 1

    csv_path = out_dir / "pair_conflicts.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "pair",
                "ppe_conf",
                "no_ppe_conf",
                "overlap_iou",
                "max_gt_ppe_iou",
                "max_gt_no_ppe_iou",
                "ppe_xyxy",
                "no_ppe_xyxy",
            ],
        )
        writer.writeheader()
        writer.writerows(conflict_rows)

    summary = {
        "total_pair_conflicts": len(conflict_rows),
        "conflicts_by_pair": {f"{a}/{b}": pair_summary[f"{a}/{b}"] for a, b in pairs},
        "pair_conflict_iou_threshold": pair_iou_thresh,
        "saved_conflict_overlays_count": saved_overlays,
    }
    save_json(summary, out_dir / "pair_conflicts_summary.json")
    return summary


def compute_slice_metrics(
    gt_records: list[dict[str, Any]],
    preds_by_id: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    small_ppe_classes: list[str],
    no_ppe_classes: list[str],
    ppe_classes: list[str],
    small_area_thresh: float,
    conf_thresh: float,
    iou_thresh: float,
) -> dict[str, Any]:
    """Compute recall/sample-size breakdown for small vs larger boxes and PPE groups."""
    small_gt_total = 0
    small_gt_matched = 0
    large_gt_total = 0
    large_gt_matched = 0

    for rec in gt_records:
        img_id = rec["image_id"]
        preds = [p for p in preds_by_id.get(img_id, []) if p["confidence"] >= conf_thresh]
        for cid, cname in enumerate(class_names):
            gt_c = [g for g in rec["gt_boxes"] if g["class_id"] == cid]
            pred_c = sorted([p for p in preds if p["class_id"] == cid], key=lambda x: -x["confidence"])
            if not gt_c:
                continue
            gt_arr = np.array([g["xyxy"] for g in gt_c], dtype=np.float64)
            pred_arr = np.array([p["xyxy"] for p in pred_c], dtype=np.float64) if pred_c else np.zeros((0, 4))
            ious = compute_iou_matrix(pred_arr, gt_arr)
            matched_gt: set[int] = set()
            for pi in range(len(pred_c)):
                gi = int(np.argmax(ious[pi]))
                if ious[pi, gi] >= iou_thresh and gi not in matched_gt:
                    matched_gt.add(gi)
            for gi, g in enumerate(gt_c):
                is_small = g["area_norm"] < small_area_thresh
                if is_small:
                    small_gt_total += 1
                    if gi in matched_gt:
                        small_gt_matched += 1
                else:
                    large_gt_total += 1
                    if gi in matched_gt:
                        large_gt_matched += 1

    return {
        "small_box_area_threshold": small_area_thresh,
        "small_boxes": {
            "gt_count": small_gt_total,
            "matched_tp": small_gt_matched,
            "recall": (small_gt_matched / small_gt_total) if small_gt_total > 0 else None,
        },
        "larger_boxes": {
            "gt_count": large_gt_total,
            "matched_tp": large_gt_matched,
            "recall": (large_gt_matched / large_gt_total) if large_gt_total > 0 else None,
        },
        "small_ppe_classes": small_ppe_classes,
        "ppe_classes": ppe_classes,
        "no_ppe_classes": no_ppe_classes,
    }


def evaluate_single_run(
    cfg: dict[str, Any],
    run_id: str,
    experiment: str,
    ckpt_path: Path,
    imgsz: int,
    phase: str,
    eval_split: str,
    fixed_conf_thresh: float | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO

    artifacts_dir = resolve_rel(cfg["project"]["artifacts_dir"])
    splits_csv = artifacts_dir / "data" / "splits.csv"
    data_yaml = artifacts_dir / "data" / "prepared" / "data.yaml"
    eval_cfg = cfg["evaluation"]
    class_names = cfg["classes"]["names"]
    no_ppe_classes = cfg["classes"]["no_ppe_classes"]
    ppe_classes = cfg["classes"]["ppe_classes"]
    small_ppe_classes = cfg["classes"]["small_ppe_classes"]
    pairs = cfg["classes"]["pairs"]

    nms_iou = float(eval_cfg["nms_iou"])
    max_det = int(eval_cfg["max_det"])
    op_iou = float(eval_cfg["operating_point_iou"])
    conf_candidates = [float(c) for c in eval_cfg["confidence_candidates"]]
    min_sweep_conf = min(conf_candidates) if fixed_conf_thresh is None else min(fixed_conf_thresh, 0.05)

    out_dir = ensure_dir(artifacts_dir / "evaluation" / phase / eval_split / experiment)
    device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(str(ckpt_path))
    ultralytics_split = "test" if eval_split == "holdout" else eval_split
    val_res = model.val(
        data=to_rel_posix(data_yaml),
        split=ultralytics_split,
        imgsz=imgsz,
        batch=8 if imgsz <= 640 else 4,
        workers=0,
        iou=nms_iou,
        max_det=max_det,
        conf=0.001,
        device=device,
        plots=False,
        verbose=False,
    )

    mAP50_95 = float(val_res.box.map)
    mAP50 = float(val_res.box.map50)
    ap_idx = list(getattr(val_res.box, "ap_class_index", []))
    ap50_arr = list(getattr(val_res.box, "ap50", []))
    ap_arr = list(getattr(val_res.box, "ap", []))
    ap_map = {
        int(cid): {"ap50": float(a50), "ap50_95": float(a)}
        for cid, a50, a in zip(ap_idx, ap50_arr, ap_arr)
    }

    gt_records = load_split_ground_truth(splits_csv, eval_split, class_names)
    preds_by_id, latency_ms = run_batch_inference(
        model, gt_records, imgsz, nms_iou, max_det, min_sweep_conf, device
    )

    # Threshold sweep on validation (or single operating point evaluation on holdout)
    sweep_rows: list[dict[str, Any]] = []
    if fixed_conf_thresh is None:
        best_score = (-1.0, -1.0, -1.0)
        selected_conf = conf_candidates[0]
        for cand_conf in conf_candidates:
            cls_m, _ = match_predictions_at_threshold(
                gt_records, preds_by_id, class_names, cand_conf, op_iou
            )
            no_ppe_with_gt = [
                c for c in no_ppe_classes if cls_m[c]["gt_count"] > 0
            ]
            macro_f1 = float(
                np.mean([cls_m[c]["f1"] or 0.0 for c in no_ppe_with_gt])
            ) if no_ppe_with_gt else 0.0
            macro_recall = float(
                np.mean([cls_m[c]["recall"] or 0.0 for c in no_ppe_with_gt])
            ) if no_ppe_with_gt else 0.0
            macro_prec = float(
                np.mean([cls_m[c]["precision"] or 0.0 for c in no_ppe_with_gt])
            ) if no_ppe_with_gt else 0.0

            row = {
                "conf_threshold": cand_conf,
                "no_ppe_macro_f1": round(macro_f1, 6),
                "no_ppe_macro_recall": round(macro_recall, 6),
                "no_ppe_macro_precision": round(macro_prec, 6),
            }
            for nc in no_ppe_classes:
                row[f"{nc}_precision"] = (
                    round(cls_m[nc]["precision"], 4) if cls_m[nc]["precision"] is not None else "N/A"
                )
                row[f"{nc}_recall"] = (
                    round(cls_m[nc]["recall"], 4) if cls_m[nc]["recall"] is not None else "N/A"
                )
                row[f"{nc}_f1"] = (
                    round(cls_m[nc]["f1"], 4) if cls_m[nc]["f1"] is not None else "N/A"
                )
            sweep_rows.append(row)

            # Tie-breaker: macro F1, then macro recall, then proximity to 0.25
            score = (round(macro_f1, 6), round(macro_recall, 6), -abs(cand_conf - 0.25))
            if score > best_score:
                best_score = score
                selected_conf = cand_conf

        sweep_csv = out_dir / "threshold_sweep.csv"
        with sweep_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sweep_rows)
    else:
        selected_conf = float(fixed_conf_thresh)

    op_cls_metrics, per_image_outcomes = match_predictions_at_threshold(
        gt_records, preds_by_id, class_names, selected_conf, op_iou
    )

    no_ppe_with_gt = [c for c in no_ppe_classes if op_cls_metrics[c]["gt_count"] > 0]
    no_ppe_macro_f1 = (
        float(np.mean([op_cls_metrics[c]["f1"] or 0.0 for c in no_ppe_with_gt]))
        if no_ppe_with_gt
        else None
    )
    no_ppe_macro_recall = (
        float(np.mean([op_cls_metrics[c]["recall"] or 0.0 for c in no_ppe_with_gt]))
        if no_ppe_with_gt
        else None
    )
    no_ppe_macro_precision = (
        float(np.mean([op_cls_metrics[c]["precision"] or 0.0 for c in no_ppe_with_gt]))
        if no_ppe_with_gt
        else None
    )

    # Save per-class metrics table
    per_class_rows: list[dict[str, Any]] = []
    for cid, cname in enumerate(class_names):
        grp = "ppe" if cname in ppe_classes else ("no_ppe" if cname in no_ppe_classes else "context")
        cm = op_cls_metrics[cname]
        ap_info = ap_map.get(cid)
        per_class_rows.append(
            {
                "class_id": cid,
                "class_name": cname,
                "group": grp,
                "gt_count": cm["gt_count"],
                "pred_count": cm["pred_count"],
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "ap50": round(ap_info["ap50"], 6) if (ap_info and cm["gt_count"] > 0) else "N/A",
                "ap50_95": round(ap_info["ap50_95"], 6) if (ap_info and cm["gt_count"] > 0) else "N/A",
                "precision_at_op": round(cm["precision"], 6) if cm["precision"] is not None else "N/A",
                "recall_at_op": round(cm["recall"], 6) if cm["recall"] is not None else "N/A",
                "f1_at_op": round(cm["f1"], 6) if cm["f1"] is not None else "N/A",
            }
        )

    per_class_csv = out_dir / "per_class_metrics.csv"
    with per_class_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)

    # Pair conflicts and slice metrics
    pair_conflict_summary = analyze_pair_conflicts(
        gt_records,
        preds_by_id,
        class_names,
        pairs,
        selected_conf,
        float(eval_cfg["pair_conflict_iou"]),
        out_dir,
    )
    slice_metrics = compute_slice_metrics(
        gt_records,
        preds_by_id,
        class_names,
        small_ppe_classes,
        no_ppe_classes,
        ppe_classes,
        float(cfg["audit"]["small_box_area_threshold"]),
        selected_conf,
        op_iou,
    )
    save_json(slice_metrics, out_dir / "slice_metrics.json")

    # Save qualitative error cases (best correct, worst missed no_*, worst FP)
    sorted_by_tp = sorted(per_image_outcomes, key=lambda x: (-x["tp"], x["fp"] + x["fn"]))
    sorted_by_fn = sorted(per_image_outcomes, key=lambda x: (-x["fn"], -x["gt_count"]))
    sorted_by_fp = sorted(per_image_outcomes, key=lambda x: (-x["fp"], x["tp"]))
    error_cases = {
        "top_correct": sorted_by_tp[:10],
        "top_missed_fn": sorted_by_fn[:10],
        "top_false_positive": sorted_by_fp[:10],
    }
    save_json(error_cases, out_dir / "error_cases.json")

    # Save predictions referencable by image_id
    predictions_export = {}
    for rec in gt_records:
        img_id = rec["image_id"]
        op_preds = [
            {
                "class_id": p["class_id"],
                "class_name": class_names[p["class_id"]],
                "confidence": round(p["confidence"], 6),
                "xyxy": [round(v, 2) for v in p["xyxy"]],
            }
            for p in preds_by_id.get(img_id, [])
            if p["confidence"] >= selected_conf
        ]
        predictions_export[img_id] = {
            "image_id": img_id,
            "image_path": rec["image_path"],
            "width": rec["width"],
            "height": rec["height"],
            "gt_count": len(rec["gt_boxes"]),
            "predictions": op_preds,
        }
    save_json(predictions_export, out_dir / "predictions.json")

    metrics_summary = {
        "phase": phase,
        "split": eval_split,
        "experiment": experiment,
        "run_id": run_id,
        "checkpoint_path": to_rel_posix(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "splits_csv_sha256": sha256_file(splits_csv),
        "imgsz": imgsz,
        "device": device,
        "num_images": len(gt_records),
        "total_gt_boxes": sum(len(r["gt_boxes"]) for r in gt_records),
        "operating_point_iou": op_iou,
        "nms_iou": nms_iou,
        "max_det": max_det,
        "conf_threshold": selected_conf,
        "mAP50_95": round(mAP50_95, 6),
        "mAP50": round(mAP50, 6),
        "no_ppe_macro_f1": round(no_ppe_macro_f1, 6) if no_ppe_macro_f1 is not None else None,
        "no_ppe_macro_recall": round(no_ppe_macro_recall, 6) if no_ppe_macro_recall is not None else None,
        "no_ppe_macro_precision": round(no_ppe_macro_precision, 6) if no_ppe_macro_precision is not None else None,
        "latency_ms_per_image": round(latency_ms, 3),
        "pair_conflicts": pair_conflict_summary,
        "slice_metrics": slice_metrics,
        "per_class_summary": {r["class_name"]: r for r in per_class_rows},
    }
    save_json(metrics_summary, out_dir / "metrics.json")
    return metrics_summary


def run_evaluate(
    cfg: dict[str, Any],
    phase: str,
    runs: list[str] | None = None,
    protocol_path: str | None = None,
) -> dict[str, Any]:
    artifacts_dir = resolve_rel(cfg["project"]["artifacts_dir"])
    splits_csv = artifacts_dir / "data" / "splits.csv"
    current_splits_sha = sha256_file(splits_csv)

    if phase == "validation":
        if not runs:
            raise ValueError("--runs is required for --phase validation")
        candidates: dict[str, Any] = {}
        comparison_table: list[dict[str, Any]] = []
        for run_id in runs:
            meta_path = artifacts_dir / "runs" / run_id / "run_metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"Run metadata not found: {meta_path}")
            meta = load_json(meta_path)
            if meta["splits_csv_sha256"] != current_splits_sha:
                raise ValueError(
                    f"Split hash mismatch for run {run_id}: {meta['splits_csv_sha256']} != {current_splits_sha}"
                )
            ckpt_rel = meta["best_checkpoint"] or meta["last_checkpoint"]
            ckpt_path = resolve_rel(ckpt_rel)
            exp_name = meta["experiment"]
            imgsz = int(meta["imgsz_actual"])

            summary = evaluate_single_run(
                cfg=cfg,
                run_id=run_id,
                experiment=exp_name,
                ckpt_path=ckpt_path,
                imgsz=imgsz,
                phase="validation",
                eval_split="val",
                fixed_conf_thresh=None,
            )
            candidates[exp_name] = {
                "experiment": exp_name,
                "run_id": run_id,
                "checkpoint_path": to_rel_posix(ckpt_path),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "imgsz": imgsz,
                "conf_threshold": summary["conf_threshold"],
                "nms_iou": summary["nms_iou"],
                "max_det": summary["max_det"],
                "val_mAP50_95": summary["mAP50_95"],
                "val_mAP50": summary["mAP50"],
                "val_no_ppe_macro_f1": summary["no_ppe_macro_f1"],
                "val_no_ppe_macro_recall": summary["no_ppe_macro_recall"],
                "val_latency_ms_per_image": summary["latency_ms_per_image"],
            }
            comparison_table.append(candidates[exp_name])

        # Select model by mAP50-95 descending, tie-break by latency ascending
        selected = max(
            comparison_table,
            key=lambda c: (round(c["val_mAP50_95"], 6), -c["val_latency_ms_per_image"]),
        )

        protocol = {
            "protocol_version": "1.0",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "config_path": "configs/project.yaml",
            "splits_csv_path": to_rel_posix(splits_csv),
            "splits_csv_sha256": current_splits_sha,
            "prepared_data_yaml_path": to_rel_posix(artifacts_dir / "data" / "prepared" / "data.yaml"),
            "classes": cfg["classes"]["names"],
            "evaluator": cfg["evaluation"],
            "preprocessing": cfg["preprocessing"],
            "selection_rule": "Primary: validation mAP50-95 (higher is better); tie-breaker: validation latency ms/image (lower is better). Threshold rule: validation no_* macro F1 (tie-breaker: macro recall).",
            "selected_experiment": selected["experiment"],
            "selected_run_id": selected["run_id"],
            "selected_model": selected,
            "candidates": candidates,
        }
        proto_out = ensure_dir(artifacts_dir / "evaluation") / "protocol.json"
        save_json(protocol, proto_out)
        return protocol

    elif phase == "holdout":
        proto_file = resolve_rel(protocol_path or "outputs/artifacts/evaluation/protocol.json")
        protocol = load_json(proto_file)
        if protocol["splits_csv_sha256"] != current_splits_sha:
            raise ValueError(
                f"splits.csv SHA-256 changed since protocol freeze: {protocol['splits_csv_sha256']} != {current_splits_sha}"
            )

        holdout_results: dict[str, Any] = {}
        for exp_name, cand in protocol["candidates"].items():
            ckpt_path = resolve_rel(cand["checkpoint_path"])
            actual_ckpt_sha = sha256_file(ckpt_path)
            if actual_ckpt_sha != cand["checkpoint_sha256"]:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch for {exp_name}: {actual_ckpt_sha} != {cand['checkpoint_sha256']}"
                )
            holdout_results[exp_name] = evaluate_single_run(
                cfg=cfg,
                run_id=cand["run_id"],
                experiment=exp_name,
                ckpt_path=ckpt_path,
                imgsz=int(cand["imgsz"]),
                phase="holdout",
                eval_split="holdout",
                fixed_conf_thresh=float(cand["conf_threshold"]),
            )

        summary_out = {
            "protocol_path": to_rel_posix(proto_file),
            "selected_experiment": protocol["selected_experiment"],
            "selected_run_id": protocol["selected_run_id"],
            "holdout_results": {
                exp: {
                    "run_id": res["run_id"],
                    "mAP50_95": res["mAP50_95"],
                    "mAP50": res["mAP50"],
                    "conf_threshold": res["conf_threshold"],
                    "no_ppe_macro_f1": res["no_ppe_macro_f1"],
                    "no_ppe_macro_recall": res["no_ppe_macro_recall"],
                    "no_ppe_macro_precision": res["no_ppe_macro_precision"],
                    "latency_ms_per_image": res["latency_ms_per_image"],
                    "pair_conflicts": res["pair_conflicts"]["total_pair_conflicts"],
                }
                for exp, res in holdout_results.items()
            },
        }
        save_json(summary_out, artifacts_dir / "evaluation" / "holdout_comparison.json")
        return summary_out

    else:
        raise ValueError(f"Unknown evaluation phase: {phase}")
