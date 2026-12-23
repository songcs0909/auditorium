import math
import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="공연장 간섭 시뮬레이터", layout="wide")
st.title("뮤지컬 공연장 보강간섭·상쇄간섭 시뮬레이터")
st.caption("벽면 형상과 후방 스피커에 따른 파동의 위상 합성 및 간섭 분포 분석")

SPEED = 343.0
WIDTH = 20.0
DEPTH = 25.0
EPS = 1e-12


def wall_points(offsets, side):
    pts = []
    for i in range(6):
        if i == 0:
            off = offsets[0]
        elif i == 5:
            off = offsets[4]
        else:
            off = (offsets[i - 1] + offsets[i]) / 2.0
        x = off if side == "L" else WIDTH - off
        pts.append((x, i * 5.0))
    return np.asarray(pts, dtype=float)


def wall_offset(offsets, y):
    k = min(4, max(0, int(y // 5)))
    t = (y - 5 * k) / 5.0
    a = offsets[0] if k == 0 else (offsets[k - 1] + offsets[k]) / 2.0
    b = offsets[4] if k == 4 else (offsets[k] + offsets[k + 1]) / 2.0
    return a * (1 - t) + b * t


def mirror_source(source, a, b):
    s = np.asarray(source[:2], dtype=float)
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    den = float(np.dot(d, d)) or 1.0
    t = float(np.dot(s - a, d) / den)
    q = a + t * d
    return 2 * q - s


def calculate(left, right, rear_on, frequency, grid_step, threshold):
    left, right = tuple(left), tuple(right)
    L = wall_points(left, "L")
    R = wall_points(right, "R")

    sources = [(2.0, 2.0, 1.0), (18.0, 2.0, 1.0)]
    if rear_on:
        sources.append((10.0, 24.0, 0.8))

    images = []
    for sx, sy, amp in sources:
        for k in range(5):
            images.append((mirror_source((sx, sy), L[k], L[k + 1]), amp * 0.45))
            images.append((mirror_source((sx, sy), R[k], R[k + 1]), amp * 0.45))

    records = []
    for y in np.arange(0.5, DEPTH, grid_step):
        lx = wall_offset(left, y)
        rx = WIDTH - wall_offset(right, y)
        xs = np.arange(lx + 0.25, rx - 0.1, grid_step)
        for x in xs:
            arrivals = []
            # 직접음
            for sx, sy, amp in sources:
                distance = max(0.25, math.hypot(x - sx, y - sy))
                arrivals.append((distance / SPEED, amp / (distance + 1.0), "direct"))
            # 좌우 벽면 1차 반사음
            for image, amp in images:
                distance = max(0.25, math.hypot(x - image[0], y - image[1]))
                arrivals.append((distance / SPEED, amp / (distance + 1.0), "reflection"))

            # 각 도달 성분의 위상자를 복소수로 합성
            phasors = []
            for arrival_time, amp, _kind in arrivals:
                phase = 2.0 * math.pi * frequency * arrival_time
                phasors.append(amp * complex(math.cos(phase), -math.sin(phase)))

            resultant = sum(phasors, 0j)
            incoherent_energy = sum(abs(p) ** 2 for p in phasors)
            coherent_energy = abs(resultant) ** 2

            # 간섭지수: 1보다 크면 비간섭 에너지 합보다 합성 결과가 큼(보강 우세),
            # 1보다 작으면 위상 상쇄로 합성 결과가 작음(상쇄 우세).
            interference_index = coherent_energy / max(incoherent_energy, EPS)
            # 위상 합성의 크기만으로 분류하며, 임계값 주변은 중립으로 둔다.
            if interference_index > 1.0 + threshold:
                classification = 1  # 보강 우세
            elif interference_index < 1.0 - threshold:
                classification = -1  # 상쇄 우세
            else:
                classification = 0  # 중립/경계

            # 도달 성분 간 위상차의 분포를 보조적으로 저장
            phases = np.angle(np.asarray(phasors, dtype=complex))
            if len(phases) >= 2:
                pair_phase_diffs = np.angle(np.exp(1j * (phases[:, None] - phases[None, :])))
                upper = pair_phase_diffs[np.triu_indices(len(phases), 1)]
                mean_abs_phase_diff = float(np.mean(np.abs(upper)))
            else:
                mean_abs_phase_diff = 0.0

            records.append((x, y, interference_index, classification, mean_abs_phase_diff))

    return np.asarray(records, dtype=float), L, R


def zone_masks(data):
    x, y = data[:, 0], data[:, 1]
    return {
        "A": (x < 5.0) & (y >= 15.0),
        "B": (x >= 5.0) & (x < 15.0) & (y >= 15.0),
        "C": (x >= 15.0) & (y >= 15.0),
        "D": (x < 5.0) & (y < 15.0),
        "E": (x >= 5.0) & (x < 15.0) & (y < 15.0),
        "F": (x >= 15.0) & (y < 15.0),
    }


def summarize(data):
    result = {}
    masks = zone_masks(data)
    for name, mask in masks.items():
        d = data[mask]
        if len(d) == 0:
            result[name] = None
            continue
        cls = d[:, 3]
        result[name] = {
            "points": len(d),
            "constructive_pct": float(np.mean(cls == 1) * 100),
            "destructive_pct": float(np.mean(cls == -1) * 100),
            "neutral_pct": float(np.mean(cls == 0) * 100),
            "mean_index": float(np.mean(d[:, 2])),
            "median_index": float(np.median(d[:, 2])),
        }
    return result


st.sidebar.header("공연장 및 음원 조건")
frequency = st.sidebar.slider("주파수 (Hz)", 125, 2000, 500, 25)
rear_on = st.sidebar.checkbox("후방 스피커 사용", value=True, key="rear_speaker_enabled")
grid_step = st.sidebar.select_slider("분포도 격자 간격 (m)", options=[1.0, 0.5, 0.25], value=0.5)
threshold = st.sidebar.slider(
    "보강·상쇄 판정 민감도",
    min_value=0.0, max_value=0.5, value=0.05, step=0.01,
    help="간섭지수가 1에서 이 비율 이상 벗어날 때 보강 우세 또는 상쇄 우세로 분류합니다."
)

st.sidebar.header("왼쪽 벽면 · 5개 구간")
left = [
    st.sidebar.slider(f"왼쪽 {i+1}구간 (m)", -1.5, 1.5, 0.0, 0.1, key=f"left_{i}")
    for i in range(5)
]
st.sidebar.header("오른쪽 벽면 · 5개 구간")
right = [
    st.sidebar.slider(f"오른쪽 {i+1}구간 (m)", -1.5, 1.5, 0.0, 0.1, key=f"right_{i}")
    for i in range(5)
]

data, L, R = calculate(left, right, rear_on, frequency, grid_step, threshold)
summary = summarize(data)

st.subheader("간섭 분포")
metric = st.radio(
    "표시 지표",
    ["보강·상쇄간섭 분류", "간섭지수", "평균 절대 위상차"],
    horizontal=True
)
fig = go.Figure()
if metric == "보강·상쇄간섭 분류":
    values = data[:, 3]
    colorscale = [
        [0.0, "#2864b4"], [0.333, "#2864b4"],
        [0.334, "#b8b8b8"], [0.666, "#b8b8b8"],
        [0.667, "#d94841"], [1.0, "#d94841"]
    ]
    fig.add_trace(go.Scatter(
        x=data[:, 0], y=data[:, 1], mode="markers",
        marker=dict(size=max(3, 8 * grid_step), color=values,
                    cmin=-1, cmax=1, colorscale=colorscale,
                    colorbar=dict(
                        title="간섭 분류",
                        tickvals=[-1, 0, 1],
                        ticktext=["상쇄 우세", "중립", "보강 우세"]
                    ), opacity=0.9),
        customdata=np.column_stack([data[:, 2], data[:, 4]]),
        hovertemplate="x=%{x:.2f}m<br>y=%{y:.2f}m<br>간섭지수=%{customdata[0]:.3f}<br>평균 절대 위상차=%{customdata[1]:.3f}rad<extra></extra>"
    ))
elif metric == "간섭지수":
    fig.add_trace(go.Scatter(
        x=data[:, 0], y=data[:, 1], mode="markers",
        marker=dict(size=max(3, 8 * grid_step), color=data[:, 2],
                    colorscale="RdBu", reversescale=True,
                    colorbar=dict(title="간섭지수"), opacity=0.9),
        customdata=data[:, 3:5],
        hovertemplate="x=%{x:.2f}m<br>y=%{y:.2f}m<br>간섭지수=%{marker.color:.3f}<br>분류=%{customdata[0]:.0f}<extra></extra>"
    ))
else:
    fig.add_trace(go.Scatter(
        x=data[:, 0], y=data[:, 1], mode="markers",
        marker=dict(size=max(3, 8 * grid_step), color=data[:, 4],
                    colorscale="Viridis", colorbar=dict(title="rad"), opacity=0.9),
        hovertemplate="x=%{x:.2f}m<br>y=%{y:.2f}m<br>평균 절대 위상차=%{marker.color:.3f}rad<extra></extra>"
    ))

fig.add_trace(go.Scatter(x=L[:, 0], y=L[:, 1], mode="lines+markers",
                         line=dict(color="#087dbb", width=5), name="왼쪽 벽"))
fig.add_trace(go.Scatter(x=R[:, 0], y=R[:, 1], mode="lines+markers",
                         line=dict(color="#087dbb", width=5), name="오른쪽 벽"))
fig.add_trace(go.Scatter(x=[2, 18], y=[2, 2], mode="markers+text",
                         marker=dict(size=13, color="#2563eb"),
                         text=["전방 L", "전방 R"], textposition="top center",
                         name="전방 스피커"))
if rear_on:
    fig.add_trace(go.Scatter(x=[10], y=[24], mode="markers+text",
                             marker=dict(size=13, color="#16a34a"),
                             text=["후방"], textposition="bottom center",
                             name="후방 스피커"))
fig.add_shape(type="rect", x0=0, x1=20, y0=0, y1=25,
              line=dict(color="#64748b", width=1, dash="dot"))
fig.add_shape(type="rect", x0=0, x1=20, y0=-2, y1=0,
              fillcolor="#999999", opacity=0.3, line_width=0)
fig.add_annotation(x=10, y=-1, text="무대", showarrow=False)
fig.update_layout(
    height=720, xaxis_title="폭 방향 (m)", yaxis_title="깊이 방향 (m)",
    yaxis=dict(scaleanchor="x", scaleratio=1, range=[-2, 26]),
    xaxis=dict(range=[-1, 21]), margin=dict(l=20, r=20, t=25, b=35),
    legend=dict(orientation="h")
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("전체 간섭 통계")
all_cls = data[:, 3]
c1, c2, c3, c4 = st.columns(4)
c1.metric("계산 지점", f"{len(data):,}")
c2.metric("보강 우세 지점", f"{np.mean(all_cls == 1) * 100:.1f}%")
c3.metric("상쇄 우세 지점", f"{np.mean(all_cls == -1) * 100:.1f}%")
c4.metric("중립 지점", f"{np.mean(all_cls == 0) * 100:.1f}%")

st.subheader("구역별 간섭 비교")
rows = []
for zone, item in summary.items():
    if item is not None:
        rows.append({
            "구역": f"{zone} 구역",
            "계산 지점": item["points"],
            "보강 우세 (%)": round(item["constructive_pct"], 2),
            "상쇄 우세 (%)": round(item["destructive_pct"], 2),
            "중립 (%)": round(item["neutral_pct"], 2),
            "평균 간섭지수": round(item["mean_index"], 4),
            "중앙값 간섭지수": round(item["median_index"], 4),
        })
st.dataframe(rows, use_container_width=True, hide_index=True)

st.info(
    "간섭지수는 각 도달 성분의 위상자를 합성한 에너지와 각 성분의 에너지를 따로 더한 값의 비율입니다. "
    "1보다 크면 비간섭 에너지 합보다 합성 결과가 큰 보강 우세, 1보다 작으면 상쇄 우세로 분류합니다. "
    "판정 민감도 설정에 따라 1 주변은 중립으로 표시합니다."
)

with st.expander("계산 방법 및 탐구의 제한점"):
    st.markdown(r"""
**1. 위상 계산**

각 직접음 및 측벽 1차 반사음의 도달 시간 \(t_i\)로 위상을 계산합니다.

\[
\phi_i=2\pi f t_i
\]

**2. 위상자 합성**

\[
P=\sum_i a_i e^{-j\phi_i}
\]

여기서 \(a_i\)는 거리 감쇠를 적용한 각 도달 성분의 진폭 계수입니다.

**3. 간섭지수**

\[
I=\frac{\left|\sum_i a_i e^{-j\phi_i}\right|^2}
{\sum_i a_i^2}
\]

- \(I>1\): 비간섭 에너지 합보다 합성 결과가 큰 보강 우세
- \(I<1\): 위상 상쇄로 합성 결과가 작은 상쇄 우세
- \(I\approx1\): 중립 또는 경계 영역

이 지수는 여러 음원이 동시에 도달하는 상황을 하나의 값으로 요약하기 위한 모델 지표입니다. 교과서의 두 파동 간섭 조건을 그대로 각 지점에 적용한 단순 이진 판정과는 다릅니다.

**4. 제한점**

2차원 교육용 근사 모델이며 직접음과 좌우 벽면 1차 반사음만 고려합니다. 천장·바닥 반사, 흡음률, RT60, 다중 반사, 스피커 지향성 및 실제 스피커 주파수 응답은 제외합니다. 따라서 실제 공연장의 음향 측정값을 대체하지 않습니다.
""")
