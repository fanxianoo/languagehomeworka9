from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


MODEL_NAME_DEFAULT = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"


def _inject_global_style() -> None:
    st.markdown(
        """
        <style>
          .app-hero {
            padding: 18px 18px 12px 18px;
            border-radius: 16px;
            background: radial-gradient(1200px 300px at 10% 10%, rgba(76, 201, 240, 0.22), rgba(0,0,0,0)),
                        radial-gradient(900px 260px at 90% 0%, rgba(72, 149, 239, 0.20), rgba(0,0,0,0)),
                        linear-gradient(135deg, rgba(11,22,58,0.75), rgba(5,11,30,0.85));
            border: 1px solid rgba(231, 240, 255, 0.08);
          }
          .app-hero h1 {
            margin: 0;
            font-size: 28px;
            letter-spacing: 0.5px;
          }
          .app-hero p {
            margin: 6px 0 0 0;
            color: rgba(231, 240, 255, 0.72);
          }
          .kpi-card {
            padding: 14px 14px 10px 14px;
            border-radius: 14px;
            background: rgba(11, 22, 58, 0.55);
            border: 1px solid rgba(231, 240, 255, 0.08);
            box-shadow: 0 10px 25px rgba(0,0,0,0.35);
          }
          .kpi-title {
            font-size: 12px;
            color: rgba(231, 240, 255, 0.65);
            letter-spacing: 0.8px;
            text-transform: uppercase;
          }
          .kpi-value {
            font-size: 26px;
            font-weight: 700;
            margin-top: 4px;
          }
          .subtle {
            color: rgba(231, 240, 255, 0.72);
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _load_pipeline(model_name: str):
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=model_name,
        truncation=True,
    )


def _normalize_label(label: str) -> str:
    l = (label or "").strip().lower()
    if "pos" in l:
        return "Positive"
    if "neg" in l:
        return "Negative"
    if "neu" in l:
        return "Neutral"
    return label.strip() if label else "Unknown"


def _sentiment_color(label: str) -> str:
    if label == "Positive":
        return "#4ADE80"
    if label == "Negative":
        return "#F87171"
    if label == "Neutral":
        return "#FBBF24"
    return "#A78BFA"


def _make_gauge(confidence: float, label: str) -> go.Figure:
    confidence = float(max(0.0, min(1.0, confidence)))
    color = _sentiment_color(label)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={"valueformat": ".0%", "font": {"size": 34}},
            gauge={
                "shape": "angular",
                "axis": {"range": [0, 1], "tickwidth": 1, "tickcolor": "rgba(231,240,255,0.45)"},
                "bar": {"color": color, "thickness": 0.35},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 0.5], "color": "rgba(231,240,255,0.08)"},
                    {"range": [0.5, 0.75], "color": "rgba(231,240,255,0.12)"},
                    {"range": [0.75, 1.0], "color": "rgba(231,240,255,0.16)"},
                ],
                "threshold": {"line": {"color": "rgba(231,240,255,0.35)", "width": 2}, "value": confidence},
            },
            title={"text": f"{label} Confidence", "font": {"size": 14, "color": "rgba(231,240,255,0.70)"}},
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgba(231,240,255,0.92)"),
    )
    return fig


@dataclass(frozen=True)
class SentimentResult:
    label: str
    score: float


def analyze_text(pipe, text: str) -> SentimentResult:
    text = (text or "").strip()
    if not text:
        return SentimentResult(label="Unknown", score=0.0)

    out = pipe(text)
    if isinstance(out, list) and out:
        item = out[0]
        label = _normalize_label(str(item.get("label", "")))
        score = float(item.get("score", 0.0))
        return SentimentResult(label=label, score=score)
    return SentimentResult(label="Unknown", score=0.0)


def analyze_batch(pipe, texts: list[str]) -> list[SentimentResult]:
    cleaned = [(t or "").strip() for t in texts]
    outputs = pipe(cleaned)
    results: list[SentimentResult] = []
    for item in outputs:
        label = _normalize_label(str(item.get("label", "")))
        score = float(item.get("score", 0.0))
        results.append(SentimentResult(label=label, score=score))
    return results


def _render_hero() -> None:
    st.markdown(
        """
        <div class="app-hero">
          <h1>细粒度情感分析与舆情监测 Web 平台</h1>
          <p>基于 Streamlit + Hugging Face Pipeline + Plotly，可用于课程作业演示与快速实验。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tab_single_text(pipe) -> None:
    st.subheader("单文本情感极性分析")
    st.caption("输入一段中文商品评论，模型将输出 Positive / Negative / Neutral 与置信度。")

    default_text = "外观很漂亮，系统也很流畅，就是电池感觉一般。"
    text = st.text_area("中文商品评论", value=default_text, height=140, placeholder="例如：这手机太棒了，屏幕很清晰……")

    col_a, col_b = st.columns([1, 1], vertical_alignment="top")
    with col_a:
        do = st.button("开始分析", type="primary")
        st.markdown(
            "<div class='subtle'>建议：一句或几句即可，过长文本会自动截断后再推理。</div>",
            unsafe_allow_html=True,
        )

    if do:
        with st.spinner("模型推理中..."):
            r = analyze_text(pipe, text)
        with col_a:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">Sentiment Polarity</div>
                  <div class="kpi-value" style="color:{_sentiment_color(r.label)}">{r.label}</div>
                  <div class="subtle">Confidence: {r.score:.2%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_b:
            st.plotly_chart(_make_gauge(r.score, r.label), use_container_width=True)


def tab_explicit_implicit(pipe) -> None:
    st.subheader("显式情感 vs 隐式情感：表达方式对比测试")

    st.markdown(
        """
        **显式情感（Explicit Sentiment）**：句子中通常出现明显的褒贬词或情绪词，例如“太棒了”“很差”“非常喜欢”。  
        **隐式情感（Implicit Sentiment）**：句子里不一定出现情绪词，但通过客观事实与结果传达态度，例如“手机玩游戏半小时就没电了”（暗含负面体验）。
        """
    )

    c1, c2 = st.columns(2, vertical_alignment="top")
    with c1:
        explicit_text = st.text_area(
            "显式情感评价",
            value="这款耳机音质太棒了，降噪效果也非常好！",
            height=130,
        )
    with c2:
        implicit_text = st.text_area(
            "隐式客观描述",
            value="耳机戴十分钟耳朵就开始疼，地铁里几乎听不清人声。",
            height=130,
        )

    do = st.button("对比分析两种表达", type="primary")
    if do:
        with st.spinner("模型推理中..."):
            r1 = analyze_text(pipe, explicit_text)
            r2 = analyze_text(pipe, implicit_text)

        rcol1, rcol2 = st.columns(2, vertical_alignment="top")
        with rcol1:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">显式情感结果</div>
                  <div class="kpi-value" style="color:{_sentiment_color(r1.label)}">{r1.label}</div>
                  <div class="subtle">Confidence: {r1.score:.2%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(_make_gauge(r1.score, r1.label), use_container_width=True)

        with rcol2:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">隐式情感结果</div>
                  <div class="kpi-value" style="color:{_sentiment_color(r2.label)}">{r2.label}</div>
                  <div class="subtle">Confidence: {r2.score:.2%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(_make_gauge(r2.score, r2.label), use_container_width=True)

        st.info(
            "课堂提示：隐式情感往往更难识别，尤其需要结合上下文/对比预期（例如续航、发热、售后响应等），这也是细粒度情感分析的重要动机。"
        )


def _generate_mock_reviews(n: int) -> list[str]:
    positives = [
        "物流很快，包装完整，整体体验很满意。",
        "做工精致，质感很好，性价比超高。",
        "屏幕显示细腻，拍照效果很惊喜。",
        "客服回复及时，问题解决得很到位。",
        "音质清晰，低音很稳，听歌很享受。",
    ]
    neutrals = [
        "外观中规中矩，功能都能用，没有特别惊艳。",
        "价格一般，体验也还可以，算是符合预期。",
        "安装不难，说明书写得比较清楚。",
        "用了一周，目前没发现明显问题。",
    ]
    negatives = [
        "刚用两天就开始卡顿，体验很差。",
        "续航太拉了，玩游戏半小时就没电了。",
        "做工粗糙，按键松动，还有异响。",
        "发热严重，稍微用久一点就烫手。",
        "售后响应慢，沟通很费劲。",
    ]

    pool = (
        random.choices(positives, k=max(3, n // 3))
        + random.choices(neutrals, k=max(3, n // 4))
        + random.choices(negatives, k=max(3, n // 3))
    )
    random.shuffle(pool)
    return pool[:n]


def tab_batch_dashboard(pipe) -> None:
    st.subheader("批量情感分析：舆情监测仪表盘")
    st.caption("生成一批模拟商品评价，对其进行批量情感分析与口碑占比统计。")

    top = st.columns([1, 1, 1, 1], vertical_alignment="center")
    with top[0]:
        n = st.slider("生成数量", min_value=10, max_value=15, value=12, step=1)
    with top[1]:
        gen = st.button("生成测试舆情数据", type="primary")
    with top[2]:
        run = st.button("运行批量情感分析")
    with top[3]:
        st.markdown(
            "<div class='subtle'>建议：先生成数据，再运行分析。</div>",
            unsafe_allow_html=True,
        )

    if "mock_reviews" not in st.session_state:
        st.session_state.mock_reviews = _generate_mock_reviews(12)

    if gen:
        st.session_state.mock_reviews = _generate_mock_reviews(int(n))

    reviews: list[str] = st.session_state.mock_reviews

    df = pd.DataFrame({"text": reviews})
    st.dataframe(df, use_container_width=True, hide_index=True)

    if run:
        with st.spinner("批量推理中..."):
            results = analyze_batch(pipe, reviews)

        labels = [r.label for r in results]
        scores = [r.score for r in results]
        out_df = pd.DataFrame(
            {
                "text": reviews,
                "sentiment": labels,
                "confidence": [round(s, 4) for s in scores],
            }
        )

        counts = out_df["sentiment"].value_counts().to_dict()
        pos = int(counts.get("Positive", 0))
        neg = int(counts.get("Negative", 0))
        neu = int(counts.get("Neutral", 0))
        total = int(len(out_df))

        k1, k2, k3, k4 = st.columns(4, vertical_alignment="top")
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">Total</div>
                  <div class="kpi-value">{total}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">Positive</div>
                  <div class="kpi-value" style="color:{_sentiment_color("Positive")}">{pos}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">Neutral</div>
                  <div class="kpi-value" style="color:{_sentiment_color("Neutral")}">{neu}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-title">Negative</div>
                  <div class="kpi-value" style="color:{_sentiment_color("Negative")}">{neg}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        pie_df = pd.DataFrame(
            {
                "sentiment": ["Positive", "Neutral", "Negative"],
                "count": [pos, neu, neg],
            }
        )
        pie_df = pie_df[pie_df["count"] > 0]
        color_map = {
            "Positive": _sentiment_color("Positive"),
            "Neutral": _sentiment_color("Neutral"),
            "Negative": _sentiment_color("Negative"),
        }
        fig = px.pie(
            pie_df,
            values="count",
            names="sentiment",
            hole=0.55,
            color="sentiment",
            color_discrete_map=color_map,
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            marker=dict(line=dict(color="rgba(231,240,255,0.12)", width=2)),
        )
        fig.update_layout(
            height=420,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="rgba(231,240,255,0.92)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        c_left, c_right = st.columns([1, 1], vertical_alignment="top")
        with c_left:
            st.plotly_chart(fig, use_container_width=True)
        with c_right:
            out_df_sorted = out_df.sort_values(["sentiment", "confidence"], ascending=[True, False])
            st.dataframe(out_df_sorted, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="细粒度情感分析与舆情监测", layout="wide")
    _inject_global_style()
    _render_hero()

    with st.sidebar:
        st.subheader("模型设置")
        model_name = st.text_input("Hugging Face 模型名", value=MODEL_NAME_DEFAULT)
        st.caption("第一次运行会自动下载模型；如网络受限，可提前配置镜像或离线缓存。")

    try:
        pipe = _load_pipeline(model_name)
    except Exception as e:
        st.error("模型加载失败：请检查网络、依赖安装与模型名是否正确。")
        st.exception(e)
        return

    tab1, tab2, tab3 = st.tabs(["单文本分析", "显式 vs 隐式", "批量仪表盘"])
    with tab1:
        tab_single_text(pipe)
    with tab2:
        tab_explicit_implicit(pipe)
    with tab3:
        tab_batch_dashboard(pipe)


if __name__ == "__main__":
    main()
