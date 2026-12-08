from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_json, sha256_file
from src.predict import CONTEXT_CLASSES, NO_PPE_CLASSES, PPE_CLASSES, predict_single_image


def resolve_artifact_path(rel_or_abs: str | Path) -> Path:
    """Resolve paths relative to PROJECT_ROOT, handling legacy 'outputs/' prefixes."""
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    rel = p.as_posix()
    candidates = [PROJECT_ROOT / rel]
    if rel.startswith("outputs/"):
        candidates.append(PROJECT_ROOT / rel[len("outputs/"):])
    if rel.startswith("outputs\\"):
        candidates.append(PROJECT_ROOT / rel[len("outputs\\"):])
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def resolve_dark_figure(filename: str) -> Path:
    """Return dark-theme figure from streamlit/figures_dark/, falling back to figures/."""
    dark_path = PROJECT_ROOT / "streamlit" / "figures_dark" / filename
    if dark_path.exists():
        return dark_path
    return resolve_artifact_path(f"figures/{filename}")


@st.cache_resource(show_spinner="Memuat model YOLO & protokol evaluasi...")
def get_predictor() -> dict[str, Any]:
    from ultralytics import YOLO

    proto_path = resolve_artifact_path("artifacts/evaluation/protocol.json")
    proto = load_json(proto_path)
    sel = proto["selected_model"]
    ckpt_path = resolve_artifact_path(sel["checkpoint_path"])
    if not ckpt_path.exists():
        fallback = PROJECT_ROOT / "artifacts" / "runs" / sel["run_id"] / "weights" / "best.pt"
        if fallback.exists():
            ckpt_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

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


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    protocol = load_json(resolve_artifact_path("artifacts/evaluation/protocol.json"))
    holdout_comp = load_json(resolve_artifact_path("artifacts/evaluation/holdout_comparison.json"))
    audit = load_json(resolve_artifact_path("artifacts/data/audit.json"))
    prepare_summary = load_json(resolve_artifact_path("artifacts/data/prepare_summary.json"))

    splits_path = resolve_artifact_path("artifacts/data/splits.csv")
    splits_df = pd.read_csv(splits_path)
    splits_sha256 = sha256_file(splits_path)

    issues_path = resolve_artifact_path("artifacts/data/issues.csv")
    issues_df = pd.read_csv(issues_path)

    per_class_path = resolve_artifact_path(
        "artifacts/evaluation/holdout/holdout/variant/per_class_metrics.csv"
    )
    per_class_df = pd.read_csv(per_class_path)

    return {
        "protocol": protocol,
        "holdout_comp": holdout_comp,
        "audit": audit,
        "prepare_summary": prepare_summary,
        "splits_df": splits_df,
        "splits_sha256": splits_sha256,
        "issues_df": issues_df,
        "per_class_df": per_class_df,
    }


def class_group_label(cname: str) -> str:
    if cname in PPE_CLASSES:
        return "APD"
    if cname in NO_PPE_CLASSES:
        return "Tanpa APD (no_*)"
    return "Konteks"


def render_page_inference(predictor: dict[str, Any], data: dict[str, Any]) -> None:
    proto = predictor["protocol"]
    sel = proto["selected_model"]
    all_classes: list[str] = list(proto["classes"])

    st.sidebar.markdown("---")
    st.sidebar.subheader("Kontrol Inspeksi")
    conf_val = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(sel["conf_threshold"]),
        step=0.05,
    )
    group_filter = st.sidebar.radio(
        "Filter Kelompok Kelas",
        [
            "Semua Kelas",
            "Hanya APD (PPE)",
            "Hanya Tanpa APD (no_*)",
            "Hanya Konteks",
        ],
        index=0,
    )

    if group_filter == "Hanya APD (PPE)":
        default_classes = [c for c in all_classes if c in PPE_CLASSES]
    elif group_filter == "Hanya Tanpa APD (no_*)":
        default_classes = [c for c in all_classes if c in NO_PPE_CLASSES]
    elif group_filter == "Hanya Konteks":
        default_classes = [c for c in all_classes if c in CONTEXT_CLASSES]
    else:
        default_classes = all_classes

    selected_classes = st.sidebar.multiselect(
        "Filter Kelas Spesifik",
        options=all_classes,
        default=default_classes,
    )
    allowed_set = set(selected_classes)

    st.title("Inspeksi Foto APD & Bagian Tubuh Tanpa APD")
    st.caption(
        f"Model aktif: `{sel['experiment']}` (`{sel['run_id']}`) | "
        f"Input: `{sel['imgsz']}x{sel['imgsz']}` | "
        f"NMS IoU: `{sel['nms_iou']}` | "
        f"Threshold protokol: `{sel['conf_threshold']}`"
    )

    splits_df: pd.DataFrame = data["splits_df"]
    holdout_df = (
        splits_df[splits_df["split"] == "holdout"]
        .sort_values(by=["valid_label_count", "image_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    sample_options = [
        f"{row['image_id']} ({int(row['valid_label_count'])} GT box)"
        for _, row in holdout_df.iterrows()
    ]
    option_to_row = {
        opt: row for opt, (_, row) in zip(sample_options, holdout_df.iterrows())
    }

    col_left, col_right = st.columns(2)
    with col_left:
        chosen_opt = st.selectbox(
            "Pilih Contoh Foto Holdout / Uji",
            options=sample_options,
            index=0,
        )
    with col_right:
        uploaded_file = st.file_uploader(
            "Atau Unggah Satu Foto Konstruksi (JPG, PNG, WEBP, BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )

    temp_path: Path | None = None
    try:
        if uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                temp_path = Path(tmp.name)
            image_path = temp_path
            display_name = uploaded_file.name
        else:
            row = option_to_row[chosen_opt]
            prep_p = resolve_artifact_path(str(row["prepared_image_path"]))
            raw_p = resolve_artifact_path(str(row["image_path"]))
            image_path = prep_p if prep_p.exists() else raw_p
            display_name = image_path.name

        if not image_path.exists():
            st.error(f"Berkas gambar tidak ditemukan: {image_path}")
            return

        payload, overlay_bgr = predict_single_image(
            predictor=predictor,
            image_path=image_path,
            conf_override=conf_val,
            allowed_classes=allowed_set,
        )
        if uploaded_file is not None:
            payload["image_name"] = display_name

        detections = payload["detections"]
        total_det = len(detections)
        apd_cnt = sum(1 for d in detections if d["class_name"] in PPE_CLASSES)
        no_apd_cnt = sum(1 for d in detections if d["class_name"] in NO_PPE_CLASSES)
        ctx_cnt = sum(1 for d in detections if d["class_name"] in CONTEXT_CLASSES)
        dims = payload["original_dimensions"]
        dim_str = f"{dims['width']}x{dims['height']}"

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Deteksi", total_det, border=True)
        m2.metric("APD Terpasang", apd_cnt, border=True)
        m3.metric("Tanpa APD (no_*)", no_apd_cnt, border=True)
        m4.metric("Konteks (Person/Forklift)", ctx_cnt, border=True)
        m5.metric("Dimensi Asli", dim_str, border=True)

        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        ratio = payload["preprocessing"]["letterbox_ratio"]
        st.image(
            overlay_rgb,
            caption=f"Overlay Deteksi pada Resolusi Asli ({display_name}) | Letterbox ratio={ratio}",
            use_container_width=True,
        )

        st.subheader("Tabel Kotak Deteksi")
        if detections:
            rows = [
                {
                    "Kelas": d["class_name"],
                    "Kelompok": class_group_label(d["class_name"]),
                    "Confidence": round(float(d["confidence"]), 4),
                    "xmin": d["bbox_xyxy"][0],
                    "ymin": d["bbox_xyxy"][1],
                    "xmax": d["bbox_xyxy"][2],
                    "ymax": d["bbox_xyxy"][3],
                }
                for d in detections
            ]
            det_df = pd.DataFrame(rows)
            table_height = max(140, 40 + 35 * len(det_df) + 15)
            st.dataframe(
                det_df,
                hide_index=True,
                use_container_width=True,
                height=table_height,
            )
        else:
            st.info("Tidak ada deteksi yang memenuhi filter dan ambang confidence saat ini.")

        json_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        st.download_button(
            label="Unduh Hasil Inferensi (JSON)",
            data=json_bytes,
            file_name=f"{Path(display_name).stem}_detections.json",
            mime="application/json",
        )
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def render_page_evaluation(data: dict[str, Any]) -> None:
    proto = data["protocol"]
    holdout_comp = data["holdout_comp"]
    sel = proto["selected_model"]
    candidates = proto["candidates"]
    hold_res = holdout_comp["holdout_results"]

    st.title("Evaluasi Validation, Protokol, dan Holdout")
    st.success(
        f"Model Terpilih dari Validation: **{sel['experiment']}** (`{sel['run_id']}`) | "
        f"Kriteria: {proto['selection_rule']}"
    )

    st.subheader("Ringkasan Baseline vs Variant")
    summary_rows = []
    for key in ["baseline", "variant"]:
        cand = candidates[key]
        hres = hold_res[key]
        label = f"{key} *" if key == proto["selected_experiment"] else key
        summary_rows.append(
            {
                "Model": label,
                "Px": int(cand["imgsz"]),
                "Conf": float(cand["conf_threshold"]),
                "Val mAP50-95": round(float(cand["val_mAP50_95"]), 4),
                "Val mAP50": round(float(cand["val_mAP50"]), 4),
                "Val no_* F1": round(float(cand["val_no_ppe_macro_f1"]), 4),
                "Hold mAP50-95": round(float(hres["mAP50_95"]), 4),
                "Hold mAP50": round(float(hres["mAP50"]), 4),
                "Hold no_* F1": round(float(hres["no_ppe_macro_f1"]), 4),
                "Hold Rec": round(float(hres["no_ppe_macro_recall"]), 4),
                "ms": round(float(hres["latency_ms_per_image"]), 1),
                "Konflik": int(hres["pair_conflicts"]),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

    sel_hold = hold_res[proto["selected_experiment"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdout mAP50-95", f"{sel_hold['mAP50_95']:.4f}", border=True)
    c2.metric("Holdout mAP50", f"{sel_hold['mAP50']:.4f}", border=True)
    c3.metric("no_* Macro F1", f"{sel_hold['no_ppe_macro_f1']:.4f}", border=True)
    c4.metric("no_* Macro Recall", f"{sel_hold['no_ppe_macro_recall']:.4f}", border=True)

    st.subheader(
        f"Metrik Per Kelas Holdout ({sel['experiment']}, IoU={proto['evaluator']['operating_point_iou']:.2f}, conf={sel['conf_threshold']:.2f})"
    )
    per_class_df = data["per_class_df"].copy()
    for col in ["ap50", "ap50_95", "precision_at_op", "recall_at_op", "f1_at_op"]:
        if col in per_class_df.columns:
            per_class_df[col] = per_class_df[col].round(4)
    st.dataframe(
        per_class_df,
        hide_index=True,
        use_container_width=True,
        height=460,
    )

    col_fig1, col_fig2 = st.columns(2)
    with col_fig1:
        fig3 = resolve_dark_figure("03_training_curves.png")
        if fig3.exists():
            st.image(str(fig3), caption="Kurva Pelatihan & Validasi", use_container_width=True)
    with col_fig2:
        fig4 = resolve_dark_figure("04_holdout_metrics.png")
        if fig4.exists():
            st.image(str(fig4), caption="Metrik Holdout per Kelas", use_container_width=True)


def render_page_audit(data: dict[str, Any]) -> None:
    audit = data["audit"]
    prep = data["prepare_summary"]
    issues_df: pd.DataFrame = data["issues_df"]

    st.title("Audit Data, Kebersihan Split, dan Visualisasi")

    leak_count = len(prep.get("cross_split_group_leaks", [])) + len(
        prep.get("cross_split_sha256_leaks", [])
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Gambar Valid", int(audit["total_images_valid"]), border=True)
    m2.metric("Total Box Valid", int(audit["total_boxes_valid"]), border=True)
    m3.metric("Box Diperbaiki (Clamp)", int(audit["repaired_box_count"]), border=True)
    m4.metric("Kebocoran Lintas Split", int(leak_count), border=True)

    st.caption(
        f"SHA-256 `splits.csv` : `{data['splits_sha256']}` | "
        f"Seed: `{prep['seed']}` | "
        f"Kriteria Kelompok: {prep['grouping_criteria']}"
    )

    st.subheader("Jumlah Gambar dan Box per Split")
    split_order = ["train", "val", "holdout", "excluded_leak"]
    img_counts = prep.get("split_image_counts", {})
    box_counts = prep.get("split_box_counts", {})
    neg_counts = prep.get("split_negative_counts", {})
    split_rows = []
    for sp in split_order:
        if sp in img_counts:
            split_rows.append(
                {
                    "Split": sp,
                    "Jumlah Gambar": int(img_counts.get(sp, 0)),
                    "Jumlah Box": int(box_counts.get(sp, 0)),
                    "Gambar Negatif (0 box)": int(neg_counts.get(sp, 0)),
                }
            )
    st.dataframe(pd.DataFrame(split_rows), hide_index=True, use_container_width=True)

    col_fig1, col_fig2 = st.columns(2)
    with col_fig1:
        fig1 = resolve_dark_figure("01_class_distribution.png")
        if fig1.exists():
            st.image(str(fig1), caption="Distribusi Kelas per Split", use_container_width=True)
    with col_fig2:
        fig2 = resolve_dark_figure("02_box_size_distribution.png")
        if fig2.exists():
            st.image(str(fig2), caption="Distribusi Luas Relatif Box", use_container_width=True)

    fig5 = resolve_dark_figure("05_prediction_examples.png")
    if fig5.exists():
        _, mid_col, _ = st.columns([1, 3, 1])
        with mid_col:
            st.image(
                str(fig5),
                caption="Contoh Prediksi Benar vs Kegagalan Holdout",
                use_container_width=True,
            )

    st.subheader("Log Temuan Audit (20 Baris Pertama dari issues.csv)")
    display_cols = [c for c in ["sample_id", "issue_type", "decision", "reason"] if c in issues_df.columns]
    if not display_cols:
        display_cols = list(issues_df.columns)
    st.dataframe(
        issues_df[display_cols].head(20),
        hide_index=True,
        use_container_width=True,
        height=740,
    )


def main() -> None:
    st.set_page_config(
        page_title="PPE Inspector",
        page_icon="🦺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            font-size: clamp(1.35rem, 1.9vw, 2.05rem);
        }
        code {
            color: #4ade80 !important;
            background-color: transparent !important;
            padding: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.title("🦺 PPE Inspector")
    page = st.sidebar.radio(
        "Navigasi Halaman",
        [
            "1. Inspeksi Foto (Inferensi)",
            "2. Evaluasi & Perbandingan Model",
            "3. Audit Data & Visualisasi",
        ],
        index=0,
    )

    data = load_dashboard_data()
    if page == "1. Inspeksi Foto (Inferensi)":
        predictor = get_predictor()
        render_page_inference(predictor, data)
    elif page == "2. Evaluasi & Perbandingan Model":
        render_page_evaluation(data)
    else:
        render_page_audit(data)


if __name__ == "__main__":
    main()
