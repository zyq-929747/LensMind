"""LensMind 最终 Streamlit 策展页面。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from lensmind.clip_service import ModelUnavailableError, load_clip_classifier
from lensmind.config import AppConfig, ensure_runtime_directories, load_config
from lensmind.curation import (
    export_csv_bytes,
    format_top3,
    pca_projection_frame,
    records_to_frame,
    style_distribution_frame,
    traditional_scatter_frame,
)
from lensmind.health import collect_health
from lensmind.models import ImageRecord
from lensmind.pipeline import process_clip_directory, process_image_directory
from lensmind.repository import initialize_database, list_image_records
from lensmind.styles import STYLE_PROMPTS


def _render_health(config: AppConfig) -> None:
    """渲染解释器、SQLite 与运行目录健康状态。"""

    health_items = collect_health(config)
    with st.expander("系统健康检查", expanded=False):
        health_frame = pd.DataFrame(
            [
                {"检查项": item.item, "状态": item.status, "详细信息": item.detail}
                for item in health_items
            ]
        )
        st.dataframe(health_frame, hide_index=True, width="stretch")
        if any(item.status != "正常" for item in health_items):
            st.warning("检测到非正常项目，请根据详细信息检查运行环境。")


def _render_summary(records: list[ImageRecord]) -> None:
    """展示持久化图片、错误和 CLIP 识别数量。"""

    success_records = [record for record in records if record.status == "success"]
    failed_records = [record for record in records if record.status == "error"]
    clip_records = [record for record in success_records if record.top1_label]
    columns = st.columns(5)
    columns[0].metric("数据库图片", len(records))
    columns[1].metric("分析成功", len(success_records))
    columns[2].metric("分析失败", len(failed_records))
    average_brightness = (
        sum(record.brightness or 0.0 for record in success_records) / len(success_records)
        if success_records
        else 0.0
    )
    columns[3].metric("平均亮度", f"{average_brightness:.1f}")
    columns[4].metric("CLIP 已识别", len(clip_records))


def _render_charts(records: list[ImageRecord]) -> None:
    """展示风格分布、传统特征关系和 CLIP PCA 投影。"""

    clip_records = [record for record in records if record.top1_label]
    if clip_records:
        style_frame = style_distribution_frame(records)
        style_figure = px.bar(
            style_frame,
            x="摄影风格",
            y="图片数量",
            color="摄影风格",
            title="八类摄影风格分布",
            text_auto=True,
        )
        style_figure.update_layout(showlegend=False)
        st.plotly_chart(style_figure, width="stretch")
    else:
        st.info("完成 CLIP 风格识别后，这里会显示八类摄影风格分布。")

    traditional_frame = traditional_scatter_frame(records)
    if not traditional_frame.empty:
        traditional_figure = px.scatter(
            traditional_frame,
            x="亮度",
            y="饱和度",
            color="摄影风格",
            hover_name="文件",
            hover_data=["对比度"],
            title="亮度与饱和度关系",
        )
        st.plotly_chart(traditional_figure, width="stretch")

    pca_frame = pca_projection_frame(records)
    if not pca_frame.empty:
        pca_figure = px.scatter(
            pca_frame,
            x="PCA 1",
            y="PCA 2",
            color="摄影风格",
            hover_name="文件",
            hover_data=["CLIP 分数"],
            title="CLIP 视觉相似性二维投影",
        )
        st.plotly_chart(pca_figure, width="stretch")
        st.caption("图中距离较近表示 CLIP 视觉特征较相似；二维 PCA 仅用于探索，不代表真实类别边界。")
    elif clip_records:
        st.info("至少需要两张具有有效 embedding 的图片才能生成 PCA 相似度图。")


def _render_gallery(config: AppConfig, records: list[ImageRecord]) -> None:
    """按 Top-1 风格筛选并展示图片缩略画廊。"""

    success_records = [record for record in records if record.status == "success"]
    available_styles = [
        label for label in STYLE_PROMPTS if any(record.top1_label == label for record in success_records)
    ]
    selected_style = st.selectbox("按 CLIP Top-1 风格筛选", ["全部", *available_styles])
    filtered_records = [
        record
        for record in success_records
        if selected_style == "全部" or record.top1_label == selected_style
    ]
    st.caption(f"当前显示 {len(filtered_records)} 张图片。")

    if not filtered_records:
        st.info("当前筛选条件下没有可展示图片。")
        return

    columns = st.columns(4)
    for index, record in enumerate(filtered_records):
        image_path = config.image_dir / Path(record.relative_path)
        with columns[index % len(columns)]:
            if not image_path.is_file():
                st.warning(f"文件已不存在：{record.relative_path}")
                continue
            try:
                caption = record.file_name
                if record.top1_label and record.top1_score is not None:
                    caption += f"\n{record.top1_label} · {record.top1_score:.2f}%"
                st.image(str(image_path), caption=caption, width="stretch")
                st.caption(
                    f"亮度 {record.brightness or 0.0:.1f} · "
                    f"饱和度 {record.saturation or 0.0:.1f} · "
                    f"{record.color_tendency or '未知色调'}"
                )
                top3_text = format_top3(record.top3_json)
                if top3_text:
                    st.caption(f"Top-3：{top3_text}")
            except Exception as exc:
                st.error(f"展示图片 {record.relative_path} 失败：{exc}")


def _render_processing_controls(config: AppConfig) -> None:
    """提供传统特征扫描和 CLIP 风格识别两个可恢复操作。"""

    st.subheader("图片目录分析")
    st.write(f"请将照片放入：`{config.image_dir}`")
    traditional_column, clip_column = st.columns(2)

    if traditional_column.button("扫描并分析图片", type="primary", width="stretch"):
        try:
            with st.spinner("正在扫描图片并计算传统视觉特征……"):
                summary = process_image_directory(config)
            if summary.discovered == 0:
                st.warning("图片目录中没有找到 JPEG、PNG 或 WebP 文件。")
            else:
                st.success(
                    "扫描完成："
                    f"共发现 {summary.discovered} 张，新分析 {summary.analyzed} 张，"
                    f"读取缓存 {summary.cached} 张，失败 {summary.failed} 张。"
                )
        except Exception as exc:
            st.error(f"批量分析无法继续：{exc}")

    if clip_column.button("运行 CLIP 风格识别", width="stretch"):
        try:
            traditional_summary = process_image_directory(config)
            current_records = list_image_records(config.database_path)
            if not any(record.status == "success" for record in current_records):
                st.warning("没有可供 CLIP 识别的有效图片，请先放入并扫描照片。")
            else:
                with st.spinner("正在加载 CLIP 并识别摄影风格……"):
                    classifier = load_clip_classifier()
                    clip_summary = process_clip_directory(config, classifier)
                st.success(
                    "CLIP 识别完成："
                    f"设备 {clip_summary.device.upper()}，可识别 {clip_summary.discovered} 张，"
                    f"新识别 {clip_summary.analyzed} 张，读取缓存 {clip_summary.cached} 张，"
                    f"失败 {clip_summary.failed} 张。"
                )
                if traditional_summary.failed:
                    st.warning(
                        f"另有 {traditional_summary.failed} 张图片在传统特征阶段失败，未进入 CLIP。"
                    )
        except ModelUnavailableError as exc:
            st.error(f"CLIP 模型不可用：{exc}")
            st.info("传统图像特征功能仍可继续使用，应用不会因此崩溃。")
        except Exception as exc:
            st.error(f"CLIP 批量识别无法继续：{exc}")


def run_app() -> None:
    """渲染 LensMind 完整图片分析与辅助策展页面。"""

    st.set_page_config(page_title="LensMind", page_icon="📷", layout="wide")
    st.title("📷 LensMind")
    st.caption("摄影作品智能分类与辅助策展系统")

    try:
        config = load_config()
        ensure_runtime_directories(config)
        initialize_database(config.database_path)
    except Exception as exc:
        st.error(f"LensMind 初始化失败：{exc}")
        st.info("请确认项目目录具有写权限，并使用 lensmind Conda 环境重新启动。")
        return

    _render_health(config)
    _render_processing_controls(config)

    try:
        records = list_image_records(config.database_path)
    except Exception as exc:
        st.error(f"读取已保存结果失败：{exc}")
        return

    _render_summary(records)
    if not records:
        st.info("当前没有分析结果。放入照片后点击“扫描并分析图片”。")
        return

    st.caption(
        "CLIP 分数是八类固定标签间的相对匹配度，不是经过人工标注验证的准确率。"
    )
    overview_tab, gallery_tab, data_tab = st.tabs(["策展概览", "图片画廊", "数据与导出"])
    with overview_tab:
        _render_charts(records)
    with gallery_tab:
        _render_gallery(config, records)
    with data_tab:
        result_frame = records_to_frame(records)
        st.dataframe(result_frame, hide_index=True, width="stretch")
        st.download_button(
            "导出分析结果 CSV",
            data=export_csv_bytes(records),
            file_name="lensmind_analysis.csv",
            mime="text/csv",
            width="content",
        )
