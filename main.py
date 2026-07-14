import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────────────────────
# 기본 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="인구구조 쌍둥이 지역 찾기",
    page_icon="👥",
    layout="wide",
)

CSV_FILE = "202606_202606_연령별인구현황_월간.csv"


# ─────────────────────────────────────────────
# 데이터 로드 & 전처리
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_FILE, encoding="cp949", low_memory=False)

    # 컬럼 자동 탐지 (예: 2026년06월_계_0세 ...)
    total_cols = [c for c in df.columns if re.match(r".+_계_\d+세", c) or c.endswith("_계_100세 이상")]
    male_cols = [c for c in df.columns if re.match(r".+_남_\d+세", c) or c.endswith("_남_100세 이상")]
    female_cols = [c for c in df.columns if re.match(r".+_여_\d+세", c) or c.endswith("_여_100세 이상")]
    pop_col = [c for c in df.columns if c.endswith("_계_총인구수")][0]

    # 숫자 변환 (쉼표 제거) — 한 번에 처리해 성능 확보
    num_cols = total_cols + male_cols + female_cols + [pop_col]
    converted = df[num_cols].apply(
        lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
    ).fillna(0)
    df = pd.concat([df.drop(columns=num_cols), converted], axis=1)

    # 지역명 / 행정코드 분리
    df["지역명"] = df["행정구역"].str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
    df["행정코드"] = df["행정구역"].str.extract(r"\((\d+)\)")

    # 행정 단위 구분: 코드 뒤 8자리가 0 → 시도, 뒤 5자리가 0 → 시군구, 그 외 읍면동
    def level(code):
        if pd.isna(code):
            return "기타"
        if code[2:] == "0" * 8:
            return "시도"
        if code[5:] == "0" * 5:
            return "시군구"
        return "읍면동"

    df["단위"] = df["행정코드"].apply(level)

    # 연령 레이블 (0세 ~ 100세 이상)
    ages = [f"{i}세" for i in range(100)] + ["100세 이상"]

    return df, total_cols, male_cols, female_cols, pop_col, ages


df, TOTAL_COLS, MALE_COLS, FEMALE_COLS, POP_COL, AGES = load_data()


def age_profile(row, cols):
    """연령별 인구 비율(합=1)로 정규화한 벡터"""
    v = row[cols].to_numpy(dtype=float)
    s = v.sum()
    return v / s if s > 0 else v


# ─────────────────────────────────────────────
# 사이드바 – 지역 선택 & 옵션
# ─────────────────────────────────────────────
st.sidebar.title("🔍 검색 설정")

level_choice = st.sidebar.radio(
    "행정 단위",
    ["전체", "시도", "시군구", "읍면동"],
    index=2,
    help="같은 행정 단위끼리 비교하면 결과가 더 자연스럽습니다.",
)

pool = df if level_choice == "전체" else df[df["단위"] == level_choice]
pool = pool[pool[POP_COL] > 0].reset_index(drop=True)

region = st.sidebar.selectbox(
    "기준 지역 선택",
    pool["지역명"].tolist(),
    help="인구구조가 궁금한 지역을 고르세요.",
)

metric = st.sidebar.selectbox(
    "유사도 계산 방식",
    ["코사인 유사도", "유클리드 거리", "상관계수"],
)

top_n = st.sidebar.slider("쌍둥이 지역 수", 1, 20, 5)

min_pop = st.sidebar.number_input(
    "최소 인구수 필터", min_value=0, value=0, step=1000,
    help="너무 작은 지역을 제외하고 싶을 때 사용하세요.",
)

st.sidebar.markdown("---")
st.sidebar.caption("데이터: 행정안전부 주민등록 인구통계 (2026년 6월)")

# ─────────────────────────────────────────────
# 유사도 계산
# ─────────────────────────────────────────────
target_row = pool[pool["지역명"] == region].iloc[0]
target_vec = age_profile(target_row, TOTAL_COLS)

cand = pool[(pool["지역명"] != region) & (pool[POP_COL] >= min_pop)].copy()
mat = cand[TOTAL_COLS].to_numpy(dtype=float)
sums = mat.sum(axis=1, keepdims=True)
sums[sums == 0] = 1
mat = mat / sums  # 각 행을 비율로 정규화

if metric == "코사인 유사도":
    denom = np.linalg.norm(mat, axis=1) * np.linalg.norm(target_vec)
    denom[denom == 0] = 1
    score = mat @ target_vec / denom
    cand["유사도"] = score
    cand = cand.sort_values("유사도", ascending=False)
    score_fmt = lambda s: f"{s:.4f}"
elif metric == "유클리드 거리":
    dist = np.linalg.norm(mat - target_vec, axis=1)
    cand["유사도"] = dist
    cand = cand.sort_values("유사도", ascending=True)
    score_fmt = lambda s: f"{s:.4f} (작을수록 유사)"
else:  # 상관계수
    tv = target_vec - target_vec.mean()
    mv = mat - mat.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(mv, axis=1) * np.linalg.norm(tv)
    denom[denom == 0] = 1
    score = mv @ tv / denom
    cand["유사도"] = score
    cand = cand.sort_values("유사도", ascending=False)
    score_fmt = lambda s: f"{s:.4f}"

twins = cand.head(top_n)

# ─────────────────────────────────────────────
# 헤더 & 요약 지표
# ─────────────────────────────────────────────
st.title("👥 인구구조 쌍둥이 지역 찾기")
st.markdown(f"**{region}** 과(와) 연령별 인구 구조가 가장 비슷한 지역을 찾았습니다.")

ages_num = np.arange(101)  # 100세 이상은 100으로 근사
t_total = target_row[TOTAL_COLS].to_numpy(dtype=float)
mean_age = (ages_num * t_total).sum() / t_total.sum()
youth = t_total[:15].sum() / t_total.sum() * 100      # 0~14세
elderly = t_total[65:].sum() / t_total.sum() * 100    # 65세 이상

c1, c2, c3, c4 = st.columns(4)
c1.metric("총인구", f"{int(target_row[POP_COL]):,}명")
c2.metric("평균 연령(근사)", f"{mean_age:.1f}세")
c3.metric("유소년 비율 (0–14세)", f"{youth:.1f}%")
c4.metric("고령 비율 (65세+)", f"{elderly:.1f}%")

# ─────────────────────────────────────────────
# 탭 구성
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🏆 쌍둥이 지역", "🔺 인구 피라미드", "📊 연령 분포 비교"])

# ── 탭1: 쌍둥이 지역 순위 ──
with tab1:
    st.subheader(f"{region}의 쌍둥이 지역 TOP {top_n}")

    show = twins[["지역명", POP_COL, "유사도"]].rename(columns={POP_COL: "총인구수"})
    show.insert(0, "순위", range(1, len(show) + 1))
    show["총인구수"] = show["총인구수"].map(lambda x: f"{int(x):,}")
    show["유사도"] = show["유사도"].map(score_fmt)
    st.dataframe(show, use_container_width=True, hide_index=True)

    # 유사도 막대 그래프
    bar = go.Figure(
        go.Bar(
            x=twins["유사도"],
            y=twins["지역명"],
            orientation="h",
            marker=dict(
                color=twins["유사도"],
                colorscale="Teal" if metric != "유클리드 거리" else "Teal_r",
            ),
            hovertemplate="<b>%{y}</b><br>점수: %{x:.4f}<extra></extra>",
        )
    )
    bar.update_layout(
        title=f"유사도 점수 ({metric})",
        yaxis=dict(autorange="reversed"),
        height=max(300, 40 * len(twins) + 120),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(bar, use_container_width=True)

# ── 탭2: 인구 피라미드 ──
with tab2:
    st.subheader("인구 피라미드 비교")

    compare_with = st.selectbox(
        "비교할 쌍둥이 지역",
        ["(기준 지역만 보기)"] + twins["지역명"].tolist(),
    )

    def pyramid_traces(row, name, opacity=1.0, male_color="#3b82f6", female_color="#ef4444"):
        male = -row[MALE_COLS].to_numpy(dtype=float)
        female = row[FEMALE_COLS].to_numpy(dtype=float)
        return [
            go.Bar(
                y=AGES, x=male, name=f"{name} · 남", orientation="h",
                marker_color=male_color, opacity=opacity,
                customdata=-male,
                hovertemplate=f"<b>{name}</b> 남 %{{y}}: %{{customdata:,.0f}}명<extra></extra>",
            ),
            go.Bar(
                y=AGES, x=female, name=f"{name} · 여", orientation="h",
                marker_color=female_color, opacity=opacity,
                hovertemplate=f"<b>{name}</b> 여 %{{y}}: %{{x:,.0f}}명<extra></extra>",
            ),
        ]

    fig = go.Figure()
    for tr in pyramid_traces(target_row, region):
        fig.add_trace(tr)

    if compare_with != "(기준 지역만 보기)":
        cmp_row = twins[twins["지역명"] == compare_with].iloc[0]
        # 비교 지역은 비율 기준으로 스케일을 맞춰 겹쳐 그림
        scale = target_row[POP_COL] / cmp_row[POP_COL] if cmp_row[POP_COL] > 0 else 1
        cmp_scaled = cmp_row.copy()
        for c in MALE_COLS + FEMALE_COLS:
            cmp_scaled[c] = cmp_row[c] * scale
        for tr in pyramid_traces(cmp_scaled, f"{compare_with}(스케일 조정)", opacity=0.45,
                                 male_color="#14b8a6", female_color="#f59e0b"):
            fig.add_trace(tr)
        st.caption("⚖️ 비교 지역 인구는 기준 지역 총인구에 맞춰 스케일을 조정해 구조를 겹쳐 보여줍니다.")

    max_val = max(target_row[MALE_COLS].max(), target_row[FEMALE_COLS].max()) * 1.1
    fig.update_layout(
        barmode="overlay",
        bargap=0.05,
        height=800,
        xaxis=dict(
            title="인구수",
            range=[-max_val, max_val],
            tickvals=[-max_val * 0.8, -max_val * 0.4, 0, max_val * 0.4, max_val * 0.8],
            ticktext=[f"{max_val*0.8:,.0f}", f"{max_val*0.4:,.0f}", "0",
                      f"{max_val*0.4:,.0f}", f"{max_val*0.8:,.0f}"],
        ),
        yaxis=dict(title="연령", dtick=5),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="y unified",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

# ── 탭3: 연령 분포 곡선 비교 ──
with tab3:
    st.subheader("연령별 인구 비율 곡선")

    selected = st.multiselect(
        "겹쳐 볼 지역 선택",
        twins["지역명"].tolist(),
        default=twins["지역명"].tolist()[: min(3, len(twins))],
    )

    line_fig = go.Figure()
    line_fig.add_trace(
        go.Scatter(
            x=AGES, y=target_vec * 100, name=f"⭐ {region}",
            mode="lines", line=dict(width=4, color="#111827"),
            hovertemplate="%{x}: %{y:.2f}%<extra>" + region + "</extra>",
        )
    )
    palette = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6",
               "#ec4899", "#14b8a6", "#f97316", "#6366f1", "#84cc16"]
    for i, name in enumerate(selected):
        row = twins[twins["지역명"] == name].iloc[0]
        vec = age_profile(row, TOTAL_COLS) * 100
        line_fig.add_trace(
            go.Scatter(
                x=AGES, y=vec, name=name, mode="lines",
                line=dict(width=2, dash="dot", color=palette[i % len(palette)]),
                hovertemplate="%{x}: %{y:.2f}%<extra>" + name + "</extra>",
            )
        )
    line_fig.update_layout(
        height=550,
        xaxis=dict(title="연령", dtick=10),
        yaxis=dict(title="인구 비율 (%)"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(line_fig, use_container_width=True)

    st.info(
        "곡선이 겹칠수록 인구 구조가 비슷한 지역입니다. "
        "범례를 클릭하면 특정 지역을 켜고 끌 수 있어요."
    )
