from __future__ import annotations

import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.audit import validate_and_parse_label_file
from src.config import ensure_dir, load_json, resolve_rel, save_json, sha256_file, to_rel_posix


def letterbox_image(
    img: np.ndarray,
    new_shape: int | tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while meeting stride-multiple / square constraints."""
    shape = img.shape[:2]  # (height, width)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return img, r, (dw, dh)


def boxes_orig_to_letterbox(
    boxes_xyxy: np.ndarray, ratio: float, pad: tuple[float, float]
) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.copy()
    out = boxes_xyxy.copy().astype(np.float64)
    out[:, [0, 2]] = out[:, [0, 2]] * ratio + pad[0]
    out[:, [1, 3]] = out[:, [1, 3]] * ratio + pad[1]
    return out


def boxes_letterbox_to_orig(
    boxes_xyxy: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.copy()
    out = boxes_xyxy.copy().astype(np.float64)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad[0]) / ratio, 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad[1]) / ratio, 0.0, float(orig_h))
    return out


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def iterative_group_multilabel_split(
    group_records: list[dict[str, Any]],
    class_names: list[str],
    val_fraction: float,
    seed: int,
) -> dict[str, str]:
    """Deterministically assign groups to 'train' or 'val' using iterative multilabel stratification."""
    rng = random.Random(seed)
    total_images = sum(len(g["samples"]) for g in group_records)
    target_imgs = {
        "val": total_images * val_fraction,
        "train": total_images * (1.0 - val_fraction),
    }

    total_class_counts = Counter()
    for g in group_records:
        total_class_counts.update(g["class_counts"])

    desired = {
        "val": {c: total_class_counts[c] * val_fraction for c in class_names},
        "train": {c: total_class_counts[c] * (1.0 - val_fraction) for c in class_names},
    }
    remaining_imgs = dict(target_imgs)

    # Deterministic seeded shuffle after sorting by group_id
    unassigned = sorted(group_records, key=lambda g: g["group_id"])
    rng.shuffle(unassigned)

    assignments: dict[str, str] = {}

    while unassigned:
        rem_cls = Counter()
        for g in unassigned:
            rem_cls.update(g["class_counts"])

        active_classes = [c for c in class_names if rem_cls[c] > 0]
        if active_classes:
            target_cls = min(active_classes, key=lambda c: (rem_cls[c], c))
            idx = next(i for i, g in enumerate(unassigned) if g["class_counts"].get(target_cls, 0) > 0)
            chosen = unassigned.pop(idx)
            # Assign to split with higher normalized remaining desire for target_cls (and image budget)
            val_ratio = desired["val"][target_cls] / max(1e-6, total_class_counts[target_cls] * val_fraction)
            train_ratio = desired["train"][target_cls] / max(1e-6, total_class_counts[target_cls] * (1.0 - val_fraction))
            val_img_ratio = remaining_imgs["val"] / max(1e-6, target_imgs["val"])
            train_img_ratio = remaining_imgs["train"] / max(1e-6, target_imgs["train"])

            val_score = 0.7 * val_ratio + 0.3 * val_img_ratio
            train_score = 0.7 * train_ratio + 0.3 * train_img_ratio
            split_choice = "val" if (val_score > train_score and remaining_imgs["val"] > 0) else "train"
        else:
            chosen = unassigned.pop(0)
            val_img_ratio = remaining_imgs["val"] / max(1e-6, target_imgs["val"])
            train_img_ratio = remaining_imgs["train"] / max(1e-6, target_imgs["train"])
            split_choice = "val" if val_img_ratio > train_img_ratio else "train"

        assignments[chosen["group_id"]] = split_choice
        remaining_imgs[split_choice] -= len(chosen["samples"])
        for c, cnt in chosen["class_counts"].items():
            desired[split_choice][c] -= cnt

    return assignments


def run_conversion_and_letterbox_checks(
    prepared_rows: list[dict[str, Any]],
    class_names: list[str],
    prepared_dir: Path,
    letterbox_color: tuple[int, int, int],
) -> dict[str, Any]:
    """Run Section 4 unit checks: center/edge YOLO box conversion & letterbox round-trip."""
    checks_dir = ensure_dir(prepared_dir / "checks")

    # 1. Synthetic center box and edge-touching box round-trip check
    test_cases = [
        {"name": "center_box", "box": [0.5, 0.5, 0.2, 0.3], "w": 800, "h": 600},
        {"name": "top_left_edge", "box": [0.05, 0.05, 0.1, 0.1], "w": 800, "h": 600},
        {"name": "bottom_right_edge", "box": [0.95, 0.95, 0.1, 0.1], "w": 640, "h": 960},
    ]
    synthetic_results = []
    for tc in test_cases:
        xc, yc, w, h = tc["box"]
        W, H = tc["w"], tc["h"]
        orig_xyxy = np.array(
            [[(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H]],
            dtype=np.float64,
        )
        dummy_img = np.zeros((H, W, 3), dtype=np.uint8)
        _, ratio, pad = letterbox_image(dummy_img, (640, 640), color=letterbox_color)
        lb_xyxy = boxes_orig_to_letterbox(orig_xyxy, ratio, pad)
        restored = boxes_letterbox_to_orig(lb_xyxy, ratio, pad, W, H)
        max_err = float(np.max(np.abs(orig_xyxy - restored)))
        assert max_err < 1e-6, f"Synthetic round-trip error too high: {max_err}"
        synthetic_results.append(
            {
                "name": tc["name"],
                "orig_xyxy": orig_xyxy[0].tolist(),
                "letterbox_640_xyxy": lb_xyxy[0].tolist(),
                "restored_xyxy": restored[0].tolist(),
                "max_abs_error_px": max_err,
            }
        )

    # 2. Real dataset image checks: pick images covering PPE, no_*, and context classes (Person/forklift)
    selected_samples: list[dict[str, Any]] = []
    for target_cls in ("forklift", "no_helmet", "helmet"):
        for r in prepared_rows:
            if r["split"] in ("train", "val") and target_cls in r["classes_present_list"]:
                if r["image_id"] not in {s["image_id"] for s in selected_samples}:
                    selected_samples.append(r)
                    break

    real_checks = []
    for row in selected_samples:
        img_p = resolve_rel(row["prepared_image_path"])
        lbl_p = resolve_rel(row["prepared_label_path"])
        img = cv2.imread(str(img_p))
        H, W = img.shape[:2]

        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        boxes = []
        cls_ids = []
        for ln in lines:
            parts = ln.split()
            cid = int(parts[0])
            xc, yc, bw, bh = (float(v) for v in parts[1:])
            cls_ids.append(cid)
            boxes.append([(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H])

        orig_arr = np.array(boxes, dtype=np.float64) if boxes else np.zeros((0, 4))
        lb_img, ratio, pad = letterbox_image(img, (640, 640), color=letterbox_color)
        lb_arr = boxes_orig_to_letterbox(orig_arr, ratio, pad)
        restored_arr = boxes_letterbox_to_orig(lb_arr, ratio, pad, W, H)
        max_err = float(np.max(np.abs(orig_arr - restored_arr))) if len(orig_arr) else 0.0
        assert len(lines) == row["valid_label_count"]
        assert max_err < 1e-4

        # Draw before & after letterbox overlays side-by-side for visual verification
        orig_vis = img.copy()
        lb_vis = lb_img.copy()
        for cid, (x1, y1, x2, y2), (lx1, ly1, lx2, ly2) in zip(cls_ids, orig_arr, lb_arr):
            cname = class_names[cid]
            col = (0, 80, 255) if cname.startswith("no_") else ((255, 180, 0) if cname in ("Person", "forklift") else (0, 200, 80))
            cv2.rectangle(orig_vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(orig_vis, cname, (int(x1), max(14, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            cv2.rectangle(lb_vis, (int(lx1), int(ly1)), (int(lx2), int(ly2)), col, 2)
            cv2.putText(lb_vis, cname, (int(lx1), max(14, int(ly1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

        cv2.imwrite(str(checks_dir / f"{row['image_id']}_orig_overlay.jpg"), orig_vis)
        cv2.imwrite(str(checks_dir / f"{row['image_id']}_letterbox640_overlay.jpg"), lb_vis)

        real_checks.append(
            {
                "image_id": row["image_id"],
                "split": row["split"],
                "orig_size": [W, H],
                "box_count": len(lines),
                "classes_present": sorted({class_names[c] for c in cls_ids}),
                "max_roundtrip_error_px": max_err,
            }
        )

    result = {
        "synthetic_checks": synthetic_results,
        "real_image_checks": real_checks,
        "status": "PASSED",
    }
    save_json(result, prepared_dir / "conversion_checks.json")
    return result


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    artifacts_data_dir = ensure_dir(Path(cfg["project"]["artifacts_dir"]) / "data")
    prepared_dir = ensure_dir(artifacts_data_dir / "prepared")

    audited_samples = load_json(artifacts_data_dir / "audited_samples.json")
    audit_summary = load_json(artifacts_data_dir / "audit.json")
    class_names = cfg["classes"]["names"]
    seed = int(cfg["project"]["seed"])
    val_fraction = float(cfg["split"]["val_fraction"])
    exclude_leaks = bool(cfg["split"]["exclude_holdout_group_leaks"])
    clip_tol = float(cfg["audit"]["clip_tolerance"])
    min_area = float(cfg["audit"]["min_box_area_norm"])

    # Read duplicate candidates
    cand_csv = artifacts_data_dir / "duplicate_candidates.csv"
    cand_rows = []
    if cand_csv.exists():
        with cand_csv.open("r", encoding="utf-8") as f:
            cand_rows = list(csv.DictReader(f))

    # Build deterministic Union-Find groups from exact SHA-256 and near-duplicate dHash pairs
    sample_ids = sorted(s["sample_id"] for s in audited_samples)
    uf = UnionFind(sample_ids)

    sha_groups: dict[str, list[str]] = defaultdict(list)
    for s in audited_samples:
        sha_groups[s["sha256"]].append(s["sample_id"])
    for ids in sha_groups.values():
        for other in ids[1:]:
            uf.union(ids[0], other)

    for crow in cand_rows:
        if crow["decision"] == "group_near_duplicate":
            uf.union(crow["sample_a"], crow["sample_b"])

    # Assign stable group_id based on sorted root
    root_to_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in audited_samples:
        root = uf.find(s["sample_id"])
        root_to_members[root].append(s)

    sorted_roots = sorted(root_to_members.keys())
    root_to_gid = {root: f"grp_{idx:04d}" for idx, root in enumerate(sorted_roots)}

    # Separate holdout-touching groups vs train-pool groups
    holdout_source_split = cfg["split"]["holdout_source_split"]
    train_source_split = cfg["split"]["train_source_split"]

    leak_exclusions: list[dict[str, Any]] = []
    train_pool_groups: list[dict[str, Any]] = []
    sample_split_map: dict[str, str] = {}
    sample_gid_map: dict[str, str] = {}

    for root in sorted_roots:
        gid = root_to_gid[root]
        members = sorted(root_to_members[root], key=lambda x: x["sample_id"])
        has_holdout = any(m["source_split"] == holdout_source_split for m in members)
        has_train = any(m["source_split"] == train_source_split for m in members)

        if has_holdout:
            for m in members:
                sample_gid_map[m["sample_id"]] = gid
                if m["source_split"] == holdout_source_split:
                    sample_split_map[m["sample_id"]] = "holdout"
                else:
                    if exclude_leaks:
                        sample_split_map[m["sample_id"]] = "excluded_leak"
                        leak_exclusions.append(
                            {
                                "sample_id": m["sample_id"],
                                "group_id": gid,
                                "reason": "Group overlaps locked holdout split; excluded from train/val.",
                            }
                        )
                    else:
                        sample_split_map[m["sample_id"]] = "train"
        elif has_train:
            agg_counts = Counter()
            for m in members:
                sample_gid_map[m["sample_id"]] = gid
                agg_counts.update(m["class_counts"])
            train_pool_groups.append(
                {"group_id": gid, "samples": members, "class_counts": dict(agg_counts)}
            )

    group_assignments = iterative_group_multilabel_split(
        train_pool_groups, class_names, val_fraction, seed
    )
    for g in train_pool_groups:
        sp = group_assignments[g["group_id"]]
        for m in g["samples"]:
            sample_split_map[m["sample_id"]] = sp

    # Materialize prepared dataset directory cleanly
    for sub in ("images", "labels"):
        target_sub = prepared_dir / sub
        if target_sub.exists():
            shutil.rmtree(target_sub)
        for sp in ("train", "val", "holdout"):
            (target_sub / sp).mkdir(parents=True, exist_ok=True)

    splits_rows: list[dict[str, Any]] = []
    split_image_counts = Counter()
    split_box_counts = Counter()
    split_negative_counts = Counter()
    split_class_counts: dict[str, Counter] = defaultdict(Counter)

    for s in sorted(audited_samples, key=lambda x: (sample_split_map[x["sample_id"]], x["stem"])):
        sid = s["sample_id"]
        sp = sample_split_map[sid]
        gid = sample_gid_map[sid]
        # Stable unique image_id across the entire dataset
        image_id = f"{s['source_split']}__{s['stem']}"

        src_img = resolve_rel(s["image_path"])
        src_lbl = resolve_rel(s["label_path"])

        valid_boxes, _, _ = validate_and_parse_label_file(
            src_lbl, s["width"], s["height"], len(class_names), clip_tol, min_area
        )

        if sp in ("train", "val", "holdout"):
            dst_img = prepared_dir / "images" / sp / f"{image_id}{src_img.suffix.lower()}"
            dst_lbl = prepared_dir / "labels" / sp / f"{image_id}.txt"
            shutil.copy2(src_img, dst_img)

            lbl_lines = [
                f"{b['class_id']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}"
                for b in valid_boxes
            ]
            dst_lbl.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

            prep_img_rel = to_rel_posix(dst_img)
            prep_lbl_rel = to_rel_posix(dst_lbl)
            split_image_counts[sp] += 1
            split_box_counts[sp] += len(valid_boxes)
            if len(valid_boxes) == 0:
                split_negative_counts[sp] += 1
            for b in valid_boxes:
                split_class_counts[sp][class_names[b["class_id"]]] += 1
        else:
            prep_img_rel = ""
            prep_lbl_rel = ""
            split_image_counts[sp] += 1

        classes_present_list = sorted(
            {class_names[b["class_id"]] for b in valid_boxes}
        )
        splits_rows.append(
            {
                "image_id": image_id,
                "sample_id": sid,
                "source_split": s["source_split"],
                "split": sp,
                "group_id": gid,
                "image_path": s["image_path"],
                "label_path": s["label_path"],
                "prepared_image_path": prep_img_rel,
                "prepared_label_path": prep_lbl_rel,
                "width": s["width"],
                "height": s["height"],
                "orientation": s["orientation"],
                "sha256": s["sha256"],
                "dhash": s["dhash"],
                "valid_label_count": len(valid_boxes),
                "repaired_box_count": s["repaired_box_count"],
                "classes_present": ";".join(classes_present_list),
                "classes_present_list": classes_present_list,
            }
        )

    # Write splits.csv
    splits_csv = artifacts_data_dir / "splits.csv"
    fieldnames = [
        "image_id",
        "sample_id",
        "source_split",
        "split",
        "group_id",
        "image_path",
        "label_path",
        "prepared_image_path",
        "prepared_label_path",
        "width",
        "height",
        "orientation",
        "sha256",
        "dhash",
        "valid_label_count",
        "repaired_box_count",
        "classes_present",
    ]
    with splits_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in splits_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    splits_sha256 = sha256_file(splits_csv)

    # Write prepared data.yaml for Ultralytics
    prepared_yaml = {
        "path": to_rel_posix(prepared_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/holdout",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    with (prepared_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(prepared_yaml, f, sort_keys=False)

    # Run conversion & letterbox checks
    lb_color = tuple(int(c) for c in cfg["preprocessing"]["letterbox_color"])
    conv_checks = run_conversion_and_letterbox_checks(
        splits_rows, class_names, prepared_dir, lb_color
    )

    # Verify cross-split leak check
    active_rows = [r for r in splits_rows if r["split"] in ("train", "val", "holdout")]
    grp_splits: dict[str, set[str]] = defaultdict(set)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    for r in active_rows:
        grp_splits[r["group_id"]].add(r["split"])
        sha_splits[r["sha256"]].add(r["split"])
    cross_split_groups = [g for g, sps in grp_splits.items() if len(sps) > 1]
    cross_split_shas = [sh for sh, sps in sha_splits.items() if len(sps) > 1]

    summary = {
        "seed": seed,
        "val_fraction": val_fraction,
        "grouping_criteria": (
            f"Exact SHA-256 identity OR dHash Hamming distance <= {cfg['audit']['near_duplicate_dhash_threshold']}"
        ),
        "splits_csv_path": to_rel_posix(splits_csv),
        "splits_csv_sha256": splits_sha256,
        "prepared_data_yaml_path": to_rel_posix(prepared_dir / "data.yaml"),
        "raw_total_images": audit_summary["total_images_valid"],
        "raw_total_boxes": audit_summary["total_boxes_valid"],
        "split_image_counts": dict(split_image_counts),
        "split_box_counts": dict(split_box_counts),
        "split_negative_counts": dict(split_negative_counts),
        "split_class_counts": {
            sp: {c: split_class_counts[sp][c] for c in class_names}
            for sp in ("train", "val", "holdout")
        },
        "leak_exclusions": leak_exclusions,
        "cross_split_group_leaks": cross_split_groups,
        "cross_split_sha256_leaks": cross_split_shas,
        "conversion_checks": conv_checks,
    }
    save_json(summary, artifacts_data_dir / "prepare_summary.json")
    return summary
