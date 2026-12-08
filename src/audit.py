from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps

from src.config import ensure_dir, load_json, resolve_rel, save_json, sha256_file, to_rel_posix


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def yolo_to_pixel_xyxy(
    xc: float, yc: float, w: float, h: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h
    return x1, y1, x2, y2


def clamp_yolo_box(
    xc: float, yc: float, w: float, h: float
) -> tuple[float, float, float, float]:
    x1 = max(0.0, min(1.0, xc - w / 2.0))
    y1 = max(0.0, min(1.0, yc - h / 2.0))
    x2 = max(0.0, min(1.0, xc + w / 2.0))
    y2 = max(0.0, min(1.0, yc + h / 2.0))
    nw = max(0.0, x2 - x1)
    nh = max(0.0, y2 - y1)
    nxc = x1 + nw / 2.0
    nyc = y1 + nh / 2.0
    return nxc, nyc, nw, nh


def validate_and_parse_label_file(
    label_path: Path,
    img_w: int,
    img_h: int,
    num_classes: int,
    clip_tolerance: float,
    min_box_area_norm: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse and validate a YOLO label file.

    Returns:
      valid_boxes: list of cleaned/validated box dicts
      issues: list of issue dicts found in this file
      repaired_cases: list of repaired box dicts (e.g., clamped near-boundary boxes)
    """
    valid_boxes: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    repaired_cases: list[dict[str, Any]] = []

    raw_text = label_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    if len(lines) == 0 or all(not ln.strip() for ln in lines):
        issues.append(
            {
                "issue_type": "empty_label_file",
                "decision": "keep_as_negative",
                "reason": "Label file has 0 boxes (valid negative image with no target objects).",
            }
        )
        return valid_boxes, issues, repaired_cases

    seen_rows: set[tuple[int, float, float, float, float]] = set()
    for line_idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            issues.append(
                {
                    "issue_type": "blank_line_in_label",
                    "decision": "repair_skip_blank",
                    "reason": f"Line {line_idx} is blank inside non-empty label file.",
                }
            )
            continue

        parts = stripped.split()
        if len(parts) != 5:
            issues.append(
                {
                    "issue_type": "ambiguous_row_columns",
                    "decision": "exclude_box",
                    "reason": f"Line {line_idx} has {len(parts)} tokens instead of 5: '{stripped[:80]}'.",
                }
            )
            continue

        try:
            cls_float = float(parts[0])
            cls_id = int(parts[0])
            if cls_float != cls_id:
                raise ValueError("Non-integer class ID")
            xc, yc, w, h = (float(x) for x in parts[1:])
        except ValueError as exc:
            issues.append(
                {
                    "issue_type": "unparseable_row",
                    "decision": "exclude_box",
                    "reason": f"Line {line_idx} parse error: {exc}",
                }
            )
            continue

        if not all(math.isfinite(v) for v in (xc, yc, w, h)):
            issues.append(
                {
                    "issue_type": "non_finite_coordinate",
                    "decision": "exclude_box",
                    "reason": f"Line {line_idx} contains NaN or Inf.",
                }
            )
            continue

        if cls_id < 0 or cls_id >= num_classes:
            issues.append(
                {
                    "issue_type": "invalid_class_id",
                    "decision": "exclude_box",
                    "reason": f"Line {line_idx} class_id={cls_id} outside [0, {num_classes - 1}].",
                }
            )
            continue

        if w <= 0.0 or h <= 0.0 or (w * h) < min_box_area_norm:
            issues.append(
                {
                    "issue_type": "non_positive_area",
                    "decision": "exclude_box",
                    "reason": f"Line {line_idx} has non-positive or tiny box w={w}, h={h}.",
                }
            )
            continue

        x1_n = xc - w / 2.0
        y1_n = yc - h / 2.0
        x2_n = xc + w / 2.0
        y2_n = yc + h / 2.0

        min_coord = min(x1_n, y1_n)
        max_coord = max(x2_n, y2_n)
        out_of_bounds = min_coord < 0.0 or max_coord > 1.0

        if out_of_bounds:
            max_violation = max(0.0 - min_coord, max_coord - 1.0)
            if max_violation <= clip_tolerance:
                nxc, nyc, nw, nh = clamp_yolo_box(xc, yc, w, h)
                repaired_cases.append(
                    {
                        "line": line_idx,
                        "class_id": cls_id,
                        "orig": [xc, yc, w, h],
                        "repaired": [nxc, nyc, nw, nh],
                        "max_violation": max_violation,
                    }
                )
                issues.append(
                    {
                        "issue_type": "boundary_overshoot_minor",
                        "decision": "repair_clamp",
                        "reason": f"Line {line_idx} out of [0,1] by {max_violation:.6f} <= {clip_tolerance}; clamped.",
                    }
                )
                xc, yc, w, h = nxc, nyc, nw, nh
            else:
                nxc, nyc, nw, nh = clamp_yolo_box(xc, yc, w, h)
                if nw <= 0.0 or nh <= 0.0 or (nw * nh) < min_box_area_norm:
                    issues.append(
                        {
                            "issue_type": "out_of_bounds_severe",
                            "decision": "exclude_box",
                            "reason": f"Line {line_idx} out of [0,1] by {max_violation:.6f} and invalid after clamp.",
                        }
                    )
                    continue
                repaired_cases.append(
                    {
                        "line": line_idx,
                        "class_id": cls_id,
                        "orig": [xc, yc, w, h],
                        "repaired": [nxc, nyc, nw, nh],
                        "max_violation": max_violation,
                    }
                )
                issues.append(
                    {
                        "issue_type": "boundary_overshoot_clamped",
                        "decision": "repair_clamp",
                        "reason": f"Line {line_idx} exceeded [0,1] by {max_violation:.6f}; clamped to image bounds.",
                    }
                )
                xc, yc, w, h = nxc, nyc, nw, nh

        px1, py1, px2, py2 = yolo_to_pixel_xyxy(xc, yc, w, h, img_w, img_h)
        if px2 <= px1 or py2 <= py1:
            issues.append(
                {
                    "issue_type": "zero_pixel_area",
                    "decision": "exclude_box",
                    "reason": f"Line {line_idx} has zero pixel area at {img_w}x{img_h}.",
                }
            )
            continue

        row_sig = (cls_id, round(xc, 6), round(yc, 6), round(w, 6), round(h, 6))
        if row_sig in seen_rows:
            issues.append(
                {
                    "issue_type": "duplicate_box_in_image",
                    "decision": "keep_flagged",
                    "reason": f"Line {line_idx} duplicates an identical box signature in the same image.",
                }
            )
        seen_rows.add(row_sig)

        valid_boxes.append(
            {
                "class_id": cls_id,
                "xc": xc,
                "yc": yc,
                "w": w,
                "h": h,
                "area_norm": w * h,
                "px_xyxy": [px1, py1, px2, py2],
            }
        )

    return valid_boxes, issues, repaired_cases


def run_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    raw_dir = resolve_rel(cfg["project"]["raw_dataset_dir"])
    manifest_path = resolve_rel(cfg["project"]["raw_manifest_path"])
    pkg_manifest_path = resolve_rel(cfg["project"]["raw_package_manifest_path"])
    data_yaml_path = resolve_rel(cfg["project"]["data_yaml_path"])
    artifacts_data_dir = ensure_dir(Path(cfg["project"]["artifacts_dir"]) / "data")

    with data_yaml_path.open("r", encoding="utf-8") as f:
        data_yaml = yaml.safe_load(f)

    class_names = cfg["classes"]["names"]
    yaml_names = [data_yaml["names"][i] for i in range(len(data_yaml["names"]))]
    if yaml_names != class_names:
        raise ValueError(f"data.yaml class names {yaml_names} != config {class_names}")

    # Load manifest.jsonl
    manifest_records: dict[tuple[str, str], dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            stem = Path(rec["file"]).stem
            manifest_records[(rec["split"], stem)] = rec

    pkg_manifest = load_json(pkg_manifest_path)

    clip_tol = float(cfg["audit"]["clip_tolerance"])
    min_area = float(cfg["audit"]["min_box_area_norm"])
    dhash_thresh = int(cfg["audit"]["near_duplicate_dhash_threshold"])
    small_area_thresh = float(cfg["audit"]["small_box_area_threshold"])

    issue_rows: list[dict[str, Any]] = []
    repaired_rows: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []
    unpaired_files: list[dict[str, Any]] = []

    split_image_counts = Counter()
    split_box_counts = Counter()
    class_counts_total = Counter()
    class_counts_by_split: dict[str, Counter] = defaultdict(Counter)
    class_areas: dict[str, list[float]] = defaultdict(list)
    aspect_counts = Counter()
    dhash_entries: list[dict[str, Any]] = []
    sha_to_samples: dict[str, list[str]] = defaultdict(list)

    for src_split in ("train", "val"):
        img_dir = raw_dir / "images" / src_split
        lbl_dir = raw_dir / "labels" / src_split

        img_map = {
            p.stem: p
            for p in sorted(img_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }
        lbl_map = {
            p.stem: p
            for p in sorted(lbl_dir.iterdir())
            if p.is_file() and p.suffix.lower() == ".txt"
        }

        all_stems = sorted(set(img_map.keys()) | set(lbl_map.keys()))
        for stem in all_stems:
            sample_id = f"{src_split}/{stem}"
            img_p = img_map.get(stem)
            lbl_p = lbl_map.get(stem)

            if img_p is None or lbl_p is None:
                unpaired_files.append(
                    {
                        "sample_id": sample_id,
                        "has_image": img_p is not None,
                        "has_label": lbl_p is not None,
                    }
                )
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(img_p or lbl_p),
                        "issue_type": "unpaired_image_or_label",
                        "decision": "exclude_sample",
                        "reason": f"has_image={img_p is not None}, has_label={lbl_p is not None}",
                    }
                )
                continue

            img_sha = sha256_file(img_p)
            sha_to_samples[img_sha].append(sample_id)

            manifest_rec = manifest_records.get((src_split, stem))
            if manifest_rec is None:
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(img_p),
                        "issue_type": "missing_manifest_entry",
                        "decision": "keep_flagged",
                        "reason": "Sample not found in manifest.jsonl",
                    }
                )
            elif manifest_rec["sha256"] != img_sha:
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(img_p),
                        "issue_type": "sha256_mismatch",
                        "decision": "keep_flagged",
                        "reason": f"manifest={manifest_rec['sha256']} actual={img_sha}",
                    }
                )

            pkg_key = f"construction-ppe/images/{src_split}/{img_p.name}"
            if pkg_manifest.get(pkg_key) != img_sha:
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(img_p),
                        "issue_type": "package_manifest_mismatch",
                        "decision": "keep_flagged",
                        "reason": f"Mismatch with {pkg_key} in construction-ppe.json",
                    }
                )

            try:
                with Image.open(img_p) as im:
                    im_t = ImageOps.exif_transpose(im)
                    img_w, img_h = im_t.size
                    img_mode = im_t.mode
                    dhash_val = compute_dhash(im_t)
            except Exception as exc:
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(img_p),
                        "issue_type": "corrupt_image",
                        "decision": "exclude_sample",
                        "reason": str(exc),
                    }
                )
                continue

            orientation = (
                "square" if img_w == img_h else ("landscape" if img_w > img_h else "portrait")
            )
            aspect_counts[orientation] += 1

            valid_boxes, file_issues, file_repairs = validate_and_parse_label_file(
                lbl_p, img_w, img_h, len(class_names), clip_tol, min_area
            )

            for iss in file_issues:
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(lbl_p),
                        "issue_type": iss["issue_type"],
                        "decision": iss["decision"],
                        "reason": iss["reason"],
                    }
                )

            for rep in file_repairs:
                repaired_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(lbl_p),
                        **rep,
                    }
                )

            if manifest_rec is not None and manifest_rec["annotations"] != len(valid_boxes):
                issue_rows.append(
                    {
                        "sample_id": sample_id,
                        "source": to_rel_posix(lbl_p),
                        "issue_type": "annotation_count_mismatch",
                        "decision": "keep_flagged",
                        "reason": f"manifest={manifest_rec['annotations']} parsed_valid={len(valid_boxes)}",
                    }
                )

            split_image_counts[src_split] += 1
            split_box_counts[src_split] += len(valid_boxes)
            cls_counter = Counter()
            for box in valid_boxes:
                cname = class_names[box["class_id"]]
                cls_counter[cname] += 1
                class_counts_total[cname] += 1
                class_counts_by_split[src_split][cname] += 1
                class_areas[cname].append(box["area_norm"])

            dhash_entries.append(
                {
                    "sample_id": sample_id,
                    "source_split": src_split,
                    "dhash": dhash_val,
                    "sha256": img_sha,
                }
            )

            sample_records.append(
                {
                    "sample_id": sample_id,
                    "stem": stem,
                    "source_split": src_split,
                    "image_path": to_rel_posix(img_p),
                    "label_path": to_rel_posix(lbl_p),
                    "sha256": img_sha,
                    "dhash": f"{dhash_val:016x}",
                    "width": img_w,
                    "height": img_h,
                    "mode": img_mode,
                    "orientation": orientation,
                    "valid_box_count": len(valid_boxes),
                    "repaired_box_count": len(file_repairs),
                    "class_counts": dict(cls_counter),
                }
            )

    # Check exact SHA-256 duplicates
    exact_duplicate_groups = [
        {"sha256": sha, "samples": samples}
        for sha, samples in sha_to_samples.items()
        if len(samples) > 1
    ]
    for grp in exact_duplicate_groups:
        splits_in_grp = {s.split("/")[0] for s in grp["samples"]}
        issue_rows.append(
            {
                "sample_id": ";".join(grp["samples"]),
                "source": "sha256_duplicate_check",
                "issue_type": "exact_duplicate_cross_split"
                if len(splits_in_grp) > 1
                else "exact_duplicate_within_split",
                "decision": "group_together",
                "reason": f"Identical SHA-256 {grp['sha256']} across {grp['samples']}",
            }
        )

    # Check near-duplicates via dHash Hamming distance
    candidate_pairs: list[dict[str, Any]] = []
    review_thresh = dhash_thresh + 4  # review up to Hamming 8, group at <= 4
    n_entries = len(dhash_entries)
    for i in range(n_entries):
        ei = dhash_entries[i]
        for j in range(i + 1, n_entries):
            ej = dhash_entries[j]
            dist = hamming_distance(ei["dhash"], ej["dhash"])
            if dist <= review_thresh:
                action = "group_near_duplicate" if dist <= dhash_thresh else "reviewed_keep_separate"
                candidate_pairs.append(
                    {
                        "sample_a": ei["sample_id"],
                        "sample_b": ej["sample_id"],
                        "split_a": ei["source_split"],
                        "split_b": ej["source_split"],
                        "hamming_distance": dist,
                        "same_sha256": ei["sha256"] == ej["sha256"],
                        "decision": action,
                    }
                )
                if dist <= dhash_thresh:
                    issue_rows.append(
                        {
                            "sample_id": f"{ei['sample_id']}|{ej['sample_id']}",
                            "source": "dhash_similarity_check",
                            "issue_type": "near_duplicate_candidate",
                            "decision": "group_together",
                            "reason": f"dHash Hamming distance={dist} <= {dhash_thresh}",
                        }
                    )

    # Compute box area summary per class
    box_area_stats: dict[str, Any] = {}
    all_areas: list[float] = []
    for cname in class_names:
        areas = sorted(class_areas.get(cname, []))
        all_areas.extend(areas)
        if areas:
            arr = np.asarray(areas, dtype=np.float64)
            box_area_stats[cname] = {
                "count": len(areas),
                "min": float(arr.min()),
                "p25": float(np.percentile(arr, 25)),
                "median": float(np.median(arr)),
                "mean": float(arr.mean()),
                "p75": float(np.percentile(arr, 75)),
                "max": float(arr.max()),
                "small_box_fraction": float(np.mean(arr < small_area_thresh)),
                "small_box_count": int(np.sum(arr < small_area_thresh)),
            }
        else:
            box_area_stats[cname] = {"count": 0}

    # Save CSVs
    issues_csv = artifacts_data_dir / "issues.csv"
    with issues_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "source", "issue_type", "decision", "reason"]
        )
        writer.writeheader()
        writer.writerows(issue_rows)

    cand_csv = artifacts_data_dir / "duplicate_candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_a",
                "sample_b",
                "split_a",
                "split_b",
                "hamming_distance",
                "same_sha256",
                "decision",
            ],
        )
        writer.writeheader()
        writer.writerows(candidate_pairs)

    repaired_json = artifacts_data_dir / "repaired_boxes.json"
    save_json(repaired_rows, repaired_json)

    samples_json = artifacts_data_dir / "audited_samples.json"
    save_json(sample_records, samples_json)

    audit_summary = {
        "dataset_name": "Ultralytics Construction-PPE",
        "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
        "source_composition": (
            "Combines human-collected and generated construction images with expert human "
            "annotation and AI auto-annotation reviewed/corrected by Ultralytics (Nov 2026). "
            "Local metadata includes split, SHA-256, annotation counts, and image dimensions; "
            "no site ID or camera ID metadata is provided locally."
        ),
        "manifest_record_count": len(manifest_records),
        "split_image_counts": dict(split_image_counts),
        "total_images_valid": sum(split_image_counts.values()),
        "split_box_counts": dict(split_box_counts),
        "total_boxes_valid": sum(split_box_counts.values()),
        "unpaired_files": unpaired_files,
        "issue_summary": dict(Counter(r["issue_type"] for r in issue_rows)),
        "repaired_box_count": len(repaired_rows),
        "exact_duplicate_groups": exact_duplicate_groups,
        "near_duplicate_grouped_pairs": sum(
            1 for c in candidate_pairs if c["decision"] == "group_near_duplicate"
        ),
        "near_duplicate_candidates_reviewed": len(candidate_pairs),
        "orientation_counts": dict(aspect_counts),
        "class_names": class_names,
        "class_counts_total": {k: class_counts_total[k] for k in class_names},
        "class_counts_by_split": {
            s: {k: class_counts_by_split[s][k] for k in class_names}
            for s in ("train", "val")
        },
        "small_box_area_threshold": small_area_thresh,
        "box_area_stats": box_area_stats,
        "overall_small_box_fraction": float(
            np.mean(np.asarray(all_areas) < small_area_thresh)
        )
        if all_areas
        else 0.0,
    }
    save_json(audit_summary, artifacts_data_dir / "audit.json")
    return audit_summary
