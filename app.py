\
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.metrics import dataframe_stats, frame_detection_series
from src.pipeline import run_pipeline
from src.utils import safe_stem
from src.visualize import draw_detections


st.set_page_config(page_title="Lenta Shelf Control", page_icon="🛒", layout="wide")

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
}
.hero {
    border: 1px solid rgba(95, 180, 255, 0.22);
    background: radial-gradient(circle at top left, rgba(34, 167, 240, 0.22), transparent 35%),
                linear-gradient(135deg, rgba(13,27,46,0.98), rgba(7,17,31,0.98));
    padding: 1.4rem 1.6rem;
    border-radius: 24px;
    margin-bottom: 1.0rem;
}
.hero h1 {
    margin: 0;
    font-size: 2.2rem;
    letter-spacing: -0.03em;
}
.hero p {
    margin: 0.35rem 0 0 0;
    color: rgba(234, 244, 255, 0.76);
    font-size: 1.02rem;
}
.metric-card {
    border: 1px solid rgba(95, 180, 255, 0.18);
    background: rgba(13, 27, 46, 0.72);
    border-radius: 18px;
    padding: 1.0rem 1.1rem;
}
.metric-card .label {
    color: rgba(234, 244, 255, 0.62);
    font-size: 0.82rem;
    margin-bottom: 0.25rem;
}
.metric-card .value {
    color: #EAF4FF;
    font-size: 1.65rem;
    font-weight: 700;
}
.small-muted {
    color: rgba(234, 244, 255, 0.62);
    font-size: 0.88rem;
}
.stButton > button {
    border-radius: 14px;
    min-height: 3rem;
    font-weight: 700;
}
[data-testid="stSidebar"] {
    background: #081525;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
      <h1>Lenta Shelf Control</h1>
      <p>Локальное CV-решение: видео с робота → ценники → OCR/QR → структурированный CSV.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Параметры пайплайна")

    preset = st.selectbox(
        "Пресет",
        ["balanced", "fast", "quality", "debug"],
        index=0,
        help="Fast — быстрее, Quality — больше кадров и кандидатов, Debug — удобно для подбора параметров.",
    )

    if preset == "fast":
        default_fps, default_frames, default_area, default_candidates, default_sens = 0.6, 150, 1800, 35, 0.8
    elif preset == "quality":
        default_fps, default_frames, default_area, default_candidates, default_sens = 2.0, 600, 900, 100, 1.4
    elif preset == "debug":
        default_fps, default_frames, default_area, default_candidates, default_sens = 1.0, 120, 700, 120, 1.6
    else:
        default_fps, default_frames, default_area, default_candidates, default_sens = 1.0, 250, 1200, 70, 1.0

    sample_fps = st.slider("FPS обработки", 0.2, 5.0, float(default_fps), 0.2)
    max_frames = st.number_input("Максимум кадров", min_value=10, max_value=3000, value=int(default_frames), step=10)
    min_area = st.number_input("Минимальная площадь bbox", min_value=100, max_value=50000, value=int(default_area), step=100)
    max_candidates = st.slider("Кандидатов на кадр", 10, 200, int(default_candidates), 5)
    sensitivity = st.slider("Чувствительность детекции", 0.4, 2.0, float(default_sens), 0.1)
    preprocess_mode = st.selectbox("Предобработка", ["balanced", "strong", "none"], index=0)
    use_frame_ocr = st.checkbox("OCR всего кадра + группировка", value=True)
    strict_export = st.checkbox("Строгий CSV: убрать слабый мусор", value=True)
    allow_weak_product_rows = st.checkbox("Разрешить строки только с названием товара", value=False)
    debug_limit = st.slider("Debug-кадров", 0, 50, 10)

tab_upload, tab_about = st.tabs(["Распознавание", "О решении"])

with tab_about:
    st.markdown(
        """
        **Архитектура MVP**

        1. Видео с робота сэмплируется с заданным FPS.
        2. Кадры проходят CLAHE, denoise и sharpening.
        3. Основной путь v4: PaddleOCR запускается на всём кадре, найденные текстовые блоки группируются вокруг цен/SKU в кандидаты ценников.
        4. Fallback-путь: CV-детектор ищет кандидаты по трем сигналам — плотные текстовые зоны, светлые прямоугольники и насыщенные промо-ценники.
        5. Регулярки извлекают цены, артикулы, штрихкоды, даты и признаки акции.
        6. Повторные находки одного ценника объединяются.
        7. Итог выгружается в CSV в формате задания.

        В проекте нет облачных API. Это важно для локального контура и воспроизводимости.
        """
    )

with tab_upload:
    uploaded = st.file_uploader("Загрузите видео", type=["mp4", "mov", "avi", "mkv", "webm"])

    if uploaded is None:
        st.info("Загрузите видео, затем нажмите «Распознать».")
        st.stop()

    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded.getbuffer())
        video_path = Path(f.name)

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.video(str(video_path))

    with right:
        st.markdown("#### Файл")
        st.write(f"**{uploaded.name}**")
        st.write(f"{uploaded.size / (1024 * 1024):.2f} MB")
        st.markdown(
            '<p class="small-muted">Для первого прогона используйте balanced/fast. Для финального CSV — quality.</p>',
            unsafe_allow_html=True,
        )

    run = st.button("Распознать", type="primary", use_container_width=True)

    if run:
        progress = st.progress(0)
        status = st.empty()

        def on_progress(done: int, total: int, message: str) -> None:
            if total > 0:
                progress.progress(min(done / total, 1.0))
            status.write(message)

        with st.spinner("Идёт обработка. Первый запуск PaddleOCR может занять больше времени из-за инициализации модели."):
            result = run_pipeline(
                video_path=video_path,
                original_filename=uploaded.name,
                sample_fps=sample_fps,
                max_frames=int(max_frames),
                min_area=int(min_area),
                max_candidates_per_frame=int(max_candidates),
                sensitivity=float(sensitivity),
                preprocess_mode=preprocess_mode,
                use_frame_ocr=use_frame_ocr,
                strict_export=strict_export,
                allow_weak_product_rows=allow_weak_product_rows,
                on_progress=on_progress,
            )

        df = result.dataframe
        stats = dataframe_stats(df)

        st.markdown("### Итог")

        m1, m2, m3, m4, m5 = st.columns(5)
        metric_data = [
            ("Уникальных ценников", stats["unique_tags"]),
            ("Кандидатов bbox", result.raw_candidates_count),
            ("С ценой", stats["with_price"]),
            ("С QR", stats["with_qr"]),
            ("Заполненность", f'{stats["avg_fill_rate"]}%'),
        ]
        for col, (label, value) in zip([m1, m2, m3, m4, m5], metric_data):
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="label">{label}</div><div class="value">{value}</div></div>',
                    unsafe_allow_html=True,
                )

        if df.empty and result.raw_candidates_count > 0:
            st.warning("Bbox-кандидаты найдены, но OCR/QR ничего не распознал. Проверь установку PaddleOCR/setuptools или увеличь качество обработки.")
        elif df.empty:
            st.warning("Кандидаты ценников не найдены. Попробуй preset debug, снизь минимальную площадь bbox и подними чувствительность.")

        st.markdown("### CSV")
        st.dataframe(df, use_container_width=True, height=360)

        csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="Скачать CSV",
            data=csv_bytes,
            file_name=f"{safe_stem(uploaded.name)}_recognized.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.markdown("### Диагностика по кадрам")
        series = frame_detection_series(result.frame_results)
        if not series.empty:
            fig = px.line(series, x="timestamp_ms", y=["candidates", "recognized"], markers=True)
            fig.update_layout(
                margin=dict(l=10, r=10, t=30, b=10),
                height=260,
                xaxis_title="timestamp, ms",
                yaxis_title="count",
                template="plotly_dark",
            )
            st.plotly_chart(fig, use_container_width=True)

        if debug_limit > 0:
            st.markdown("### Debug-превью")
            shown = 0
            for frame_result in result.frame_results:
                if shown >= debug_limit:
                    break
                if not frame_result.detections:
                    continue
                image = draw_detections(frame_result.frame_bgr, frame_result.detections)
                st.image(image, caption=f"{frame_result.timestamp_ms} ms, найдено: {len(frame_result.detections)}", channels="BGR")
                shown += 1

        if result.errors:
            with st.expander("Предупреждения"):
                for err in result.errors:
                    st.write(f"- {err}")

        st.success("Обработка завершена.")
