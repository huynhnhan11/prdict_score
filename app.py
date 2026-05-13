from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.computational_graph import linear_regression_graphviz, mermaid_graph
from src.config import DATA_PATH, DEFAULT_EPOCHS, FEATURE_COLUMN, LEARNING_RATE, SCORE_MAX, SCORE_MIN, TARGET_COLUMN
from src.data_loader import load_score_data
from src.train import train_model

st.set_page_config(
    page_title="Dự đoán điểm cuối kỳ",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
        .hero {
            padding: 1.4rem 1.6rem;
            border-radius: 22px;
            background: linear-gradient(135deg, #eff6ff 0%, #ffffff 52%, #f8fafc 100%);
            border: 1px solid #e2e8f0;
            box-shadow: 0 12px 35px rgba(15, 23, 42, 0.06);
        }
        .hero h1 {margin: 0; font-size: 2.2rem; letter-spacing: -0.04em; color: #0f172a;}
        .hero p {margin: .45rem 0 0 0; color: #475569; font-size: 1rem;}
        .formula-card {
            padding: 1rem 1.2rem;
            border-radius: 18px;
            background: #0f172a;
            color: #f8fafc;
            border: 1px solid rgba(255,255,255,.08);
            font-size: 1.06rem;
            line-height: 1.65;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            padding: .85rem 1rem;
            border-radius: 16px;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.05);
        }
        .small-note {font-size: .88rem; color: #64748b;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_load_default_data(path: str) -> pd.DataFrame:
    return load_score_data(Path(path))


@st.cache_data(show_spinner=False)
def cached_train(df: pd.DataFrame, epochs: int, learning_rate: float):
    return train_model(df, epochs=epochs, learning_rate=learning_rate)


def build_regression_figure(result_df: pd.DataFrame, model) -> go.Figure:
    fig = px.scatter(
        result_df,
        x=FEATURE_COLUMN,
        y=TARGET_COLUMN,
        hover_data={"predicted_final": ":.4f", "error": ":.4f"},
        labels={FEATURE_COLUMN: "Điểm giữa kỳ", TARGET_COLUMN: "Điểm cuối kỳ thực tế"},
        title="Quan hệ giữa điểm giữa kỳ và điểm cuối kỳ",
    )

    x_line = np.linspace(result_df[FEATURE_COLUMN].min(), result_df[FEATURE_COLUMN].max(), 200)
    y_line = model.predict(x_line)
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name="Đường dự báo",
            line=dict(width=3),
        )
    )
    fig.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_loss_figure(history_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        history_df,
        x="epoch",
        y="loss",
        labels={"epoch": "Epoch", "loss": "Loss = 1/(2N)Σ(ŷ-y)²"},
        title="Quá trình tối ưu hàm mất mát",
    )
    fig.update_traces(line=dict(width=3))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=60, b=10))
    return fig


def download_predictions_button(result_df: pd.DataFrame) -> None:
    csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Tải bảng dự đoán CSV",
        data=csv_bytes,
        file_name="final_score_predictions.csv",
        mime="text/csv",
    )


st.markdown(
    """
    <div class="hero">
        <h1>Dự đoán điểm cuối kỳ từ điểm giữa kỳ</h1>
        <p>Mô hình hồi quy tuyến tính một biến, huấn luyện bằng Gradient Descent theo Computational Graph. Learning rate cố định: <b>0,01</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Cấu hình demo")
    uploaded_file = st.file_uploader("Tải dataset Excel khác nếu cần", type=["xlsx", "xls"])
    epochs = st.slider("Số epoch", min_value=100, max_value=20000, value=DEFAULT_EPOCHS, step=100)
    st.caption(f"Learning rate α = {LEARNING_RATE:.2f} theo yêu cầu đề bài.")
    st.divider()
    st.markdown("**Cột dữ liệu cần có**")
    st.markdown("- `midterm`: điểm giữa kỳ\n- `final`: điểm cuối kỳ")
    st.markdown('<p class="small-note">File TRAIN2.xlsx mặc định đã được đặt trong thư mục data/.</p>', unsafe_allow_html=True)

try:
    if uploaded_file is not None:
        data = load_score_data(uploaded_file)
    else:
        data = cached_load_default_data(str(DATA_PATH))

    model, history_df, metrics, result_df = cached_train(data, epochs, LEARNING_RATE)

except Exception as exc:
    st.error(f"Không thể chạy demo: {exc}")
    st.stop()

st.write("")
metric_cols = st.columns(5)
metric_cols[0].metric("Số mẫu", f"{len(data):,}".replace(",", "."))
metric_cols[1].metric("MSE", f"{metrics['MSE']:.6f}")
metric_cols[2].metric("RMSE", f"{metrics['RMSE']:.6f}")
metric_cols[3].metric("MAE", f"{metrics['MAE']:.6f}")
metric_cols[4].metric("R²", f"{metrics['R2']:.6f}")

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Mô hình dự báo")
    st.markdown(
        f"""
        <div class="formula-card">
        Công thức sau huấn luyện:<br>
        <b>{model.formula}</b><br>
        Trong đó: <b>midterm</b> là điểm giữa kỳ, <b>ŷ</b> là điểm cuối kỳ dự đoán.
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    st.subheader("Dự đoán nhanh")
    midterm_input = st.number_input(
        "Nhập điểm giữa kỳ",
        min_value=float(SCORE_MIN),
        max_value=float(SCORE_MAX),
        value=7.0,
        step=0.1,
    )
    raw_prediction = float(model.predict([midterm_input])[0])
    clipped_prediction = float(np.clip(raw_prediction, SCORE_MIN, SCORE_MAX))
    st.metric("Điểm cuối kỳ dự đoán", f"{clipped_prediction:.2f}")
    st.caption(f"Giá trị tuyến tính gốc: {raw_prediction:.4f}. Giao diện giới hạn điểm hiển thị trong khoảng 0–10.")

st.write("")
tab_data, tab_loss, tab_graph, tab_formula = st.tabs(
    ["Dữ liệu & đường hồi quy", "Loss qua epoch", "Computational Graph", "Công thức báo cáo"]
)

with tab_data:
    st.plotly_chart(build_regression_figure(result_df, model), use_container_width=True)
    with st.expander("Xem dữ liệu và sai số dự đoán"):
        st.dataframe(result_df, use_container_width=True, hide_index=True)
        download_predictions_button(result_df)

with tab_loss:
    st.plotly_chart(build_loss_figure(history_df), use_container_width=True)
    st.dataframe(history_df.tail(12), use_container_width=True, hide_index=True)

with tab_graph:
    st.graphviz_chart(linear_regression_graphviz(), use_container_width=True)
    with st.expander("Mermaid graph để chèn vào báo cáo/slide"):
        st.code(mermaid_graph(), language="mermaid")

with tab_formula:
    st.markdown(
        r"""
        ### 1. Forward pass

        Với mỗi mẫu dữ liệu thứ $i$:

        $$
        z_i = w x_i
        $$

        $$
        \hat{y}_i = z_i + b = w x_i + b
        $$

        $$
        e_i = \hat{y}_i - y_i
        $$

        $$
        L = \frac{1}{2N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
        $$

        ### 2. Backward pass

        $$
        \frac{\partial L}{\partial w}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)x_i
        $$

        $$
        \frac{\partial L}{\partial b}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)
        $$

        ### 3. Cập nhật tham số

        $$
        w := w - \alpha \frac{\partial L}{\partial w}
        $$

        $$
        b := b - \alpha \frac{\partial L}{\partial b}
        $$

        Với $\alpha = 0{,}01$.
        """
    )
