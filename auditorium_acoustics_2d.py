"""
뮤지컬 공연장 2차원 음향 시뮬레이터
실행 방법:
    pip install streamlit numpy plotly
    streamlit run auditorium_acoustics_2d.py

모델 범위:
- 공연장 20m x 25m, 2차원 평면
- 전방 스피커: (2, 2), (18, 2), 간격 16m
- 후방 스피커: (10, 24), ON/OFF
- 좌우 벽면 각각 5개 구간, 구간별 위치 조절
- 직접음 + 좌우 벽면의 1차 반사음
- 상대 음압, 간이 C50, 간이 C80
- 천장/바닥, 흡음률, RT60, 다중 반사 및 지향성 제외
"""

import math
import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="2차원 공연장 음향 시뮬레이터", layout="wide")
st.title("뮤지컬 공연장 2차원 음향 시뮬레이터")
st.caption("벽면 형상 · 스피커 배치 · 파동 중첩 · 좌석별 C50/C80 비교")

SPEED = 343.0
WIDTH = 20.0
DEPTH = 25.0


def wall_points(offsets, side):
    """5개 구간의 조절값으로 6개 경계점을 생성한다."""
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
    a = offsets[0] if k == 0 else (offsets[k - 1] + offsets[k]) / 2
    b = offsets[4] if k == 4 else (offsets[k] + offsets[k + 1]) / 2
    return a * (1 - t) + b * t


def mirror_source(source, a, b):
    """직선 벽 구간에 대한 가상 음원 좌표."""
    s = np.asarray(source[:2], dtype=float)
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    den = float(np.dot(d, d)) or 1.0
    t = float(np.dot(s - a, d) / den)
    q = a + t * d
    return 2 * q - s


def color_scale(metric, value):
    if metric == "상대 음압":
        lo, hi = -30.0, 0.0
    elif metric == "C50":
        lo, hi = -20.0, 20.0
    else:
        lo, hi = -20.0, 25.0
    t = np.clip((value - lo) / (hi - lo), 0, 1)
    colors = ["#193c9c", "#287bc0", "#32b9b1", "#8bcf65",
              "#f3d34a", "#ed873c", "#d52b2b"]
    idx = min(5, int(t * 6))
    frac = t * 6 - idx
    import matplotlib.colors as mcolors
    c1 = np.array(mcolors.to_rgb(colors[idx]))
    c2 = np.array(mcolors.to_rgb(colors[idx + 1]))
    c = c1 * (1 - frac) + c2 * frac
    return mcolors.to_hex(c)


@st.cache_data(show_spinner=False)
def calculate(left, right, rear_on, frequency, grid_step):
    left = tuple(left)
    right = tuple(right)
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

    wavelength = SPEED / frequency
    records = []
    ys = np.arange(0.5, DEPTH, grid_step)
    for y in ys:
        lx = wall_offset(left, y)
        rx = WIDTH - wall_offset(right, y)
        xs = np.arange(lx + 0.25, rx - 0.1, grid_step)
        for x in xs:
            arrivals = []
            for sx, sy, amp in sources:
                distance = max(0.25, math.hypot(x - sx, y - sy))
                arrivals.append((distance / SPEED, amp / (distance + 1.0)))

            for image, amp in images:
                distance = max(0.25, math.hypot(x - image[0], y - image[1]))
                arrivals.append((distance / SPEED, amp / (distance + 1.0)))

            direct_time = min(a[0] for a in arrivals)
            energy = sum(a * a for _, a in arrivals)
            e50 = sum(a * a for t, a in arrivals if t - direct_time <= 0.050)
            e80 = sum(a * a for t, a in arrivals if t - direct_time <= 0.080)
            c50 = 10 * math.log10(max(e50, 1e-12) / max(energy - e50, 1e-12))
            c80 = 10 * math.log10(max(e80, 1e-12) / max(energy - e80, 1e-12))

            real = 0.0
            imag = 0.0
            for t, amp in arrivals:
                phase = 2 * math.pi * frequency * t
                real += amp * math.cos(phase)
                imag -= amp * math.sin(phase)
            pressure = math.hypot(real, imag)
            records.append((x, y, pressure, c50, c80))

    arr = np.asarray(records, dtype=float)
    max_pressure = max(float(arr[:, 2].max()), 1e-12)
    spl = 20 * np.log10(np.maximum(arr[:, 2] / max_pressure, 1e-12))
    arr = np.column_stack([arr, spl])
    return arr, L, R, wavelength


# Sidebar controls
st.sidebar.header("공연장 및 음원 조건")
frequency = st.sidebar.slider("주파수 (Hz)", 125, 2000, 500, 25)
rear_on = st.sidebar.checkbox(
    "후방 스피커 사용",
    value=True,
    key="rear_speaker_enabled",
    help="체크하면 후방 중앙 스피커가 음향 계산과 평면도에 포함됩니다."
)
st.sidebar.caption("현재 상태: " + ("ON" if rear_on else "OFF"))
grid_step = st.sidebar.select_slider("분포도 격자 간격", options=[1.0, 0.5, 0.25], value=0.5)

st.sidebar.header("왼쪽 벽면 · 5개 구간")
left = []
for i in range(5):
    left.append(st.sidebar.slider(f"왼쪽 {i+1}구간 (m)", -1.5, 1.5, 0.0, 0.1, key=f"left_{i}"))

st.sidebar.header("오른쪽 벽면 · 5개 구간")
right = []
for i in range(5):
    right.append(st.sidebar.slider(f"오른쪽 {i+1}구간 (m)", -1.5, 1.5, 0.0, 0.1, key=f"right_{i}"))

metric = st.selectbox("표시 지표", ["상대 음압", "C50", "C80"])
zone = st.selectbox(
    "분석 구역",
    ["전체", "A 구역", "B 구역", "C 구역", "D 구역", "E 구역", "F 구역"]
)

data, L, R, wavelength = calculate(tuple(left), tuple(right), rear_on, frequency, grid_step)

# 구역 필터: 그림 기준 상단(후방) 10m, 하단(전방) 15m
# 폭 방향은 왼쪽 5m / 중앙 10m / 오른쪽 5m로 구분
if zone != "전체":
    x = data[:, 0]
    y = data[:, 1]
    if zone == "A 구역":
        mask = (x < 5.0) & (y >= 15.0)
    elif zone == "B 구역":
        mask = (x >= 5.0) & (x < 15.0) & (y >= 15.0)
    elif zone == "C 구역":
        mask = (x >= 15.0) & (y >= 15.0)
    elif zone == "D 구역":
        mask = (x < 5.0) & (y < 15.0)
    elif zone == "E 구역":
        mask = (x >= 5.0) & (x < 15.0) & (y < 15.0)
    else:  # F 구역
        mask = (x >= 15.0) & (y < 15.0)
    data = data[mask]

if len(data) == 0:
    st.warning("선택한 구역에 계산 지점이 없습니다. 벽면 위치나 격자 간격을 조정해 주세요.")
    st.stop()

col_plot, col_info = st.columns([1.5, 1])
with col_plot:
    st.subheader("공연장 평면도 및 음향 분포")
    z_index = {"상대 음압": 5, "C50": 3, "C80": 4}[metric]
    z = data[:, z_index]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data[:, 0], y=data[:, 1], mode="markers",
        marker=dict(
            size=max(3, 8 * grid_step),
            color=z, colorscale="Jet", cmin=-30 if metric == "상대 음압" else None,
            cmax=0 if metric == "상대 음압" else None,
            colorbar=dict(title=metric + (" (dB)" if metric != "RT60" else "")),
            opacity=0.9
        ),
        customdata=np.column_stack([data[:, 5], data[:, 3], data[:, 4]]),
        hovertemplate="x=%{x:.2f}m<br>y=%{y:.2f}m<br>표시값=%{marker.color:.2f}<br>상대음압=%{customdata[0]:.2f}dB<br>C50=%{customdata[1]:.2f}dB<br>C80=%{customdata[2]:.2f}dB<extra></extra>"
    ))
    fig.add_trace(go.Scatter(x=L[:, 0], y=L[:, 1], mode="lines+markers",
                             line=dict(color="#087dbb", width=5), name="왼쪽 벽"))
    fig.add_trace(go.Scatter(x=R[:, 0], y=R[:, 1], mode="lines+markers",
                             line=dict(color="#087dbb", width=5), name="오른쪽 벽"))
    fig.add_trace(go.Scatter(x=[2, 18], y=[2, 2], mode="markers+text",
                             marker=dict(size=13, color="#2563eb"),
                             text=["전방 L", "전방 R"], textposition="top center", name="전방 스피커"))
    if rear_on:
        fig.add_trace(go.Scatter(x=[10], y=[24], mode="markers+text",
                                 marker=dict(size=13, color="#16a34a"),
                                 text=["후방"], textposition="bottom center", name="후방 스피커"))
    fig.add_shape(type="rect", x0=0, x1=20, y0=0, y1=25,
                  line=dict(color="#64748b", width=1, dash="dot"))
    fig.add_shape(type="rect", x0=0, x1=20, y0=-2.0, y1=0,
                  fillcolor="#999999", opacity=0.3, line_width=0)
    fig.add_annotation(x=10, y=-1, text="무대", showarrow=False)
    fig.update_layout(height=760, xaxis_title="폭 방향 (m)", yaxis_title="깊이 방향 (m)",
                      yaxis=dict(scaleanchor="x", scaleratio=1, range=[-2, 26]),
                      xaxis=dict(range=[-1, 21]), margin=dict(l=20, r=20, t=25, b=35),
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

with col_info:
    st.subheader("계산 결과")
    st.metric("파장", f"{wavelength:.3f} m")
    st.metric("좌석 계산 지점", f"{len(data):,}")
    st.metric("평균 C50", f"{np.mean(data[:,3]):.2f} dB")
    st.metric("평균 C80", f"{np.mean(data[:,4]):.2f} dB")
    st.metric("최대 상대 음압", f"{np.max(data[:,5]):.2f} dB")
    st.metric("최소 상대 음압", f"{np.min(data[:,5]):.2f} dB")
    st.info(
        "전방 스피커는 (2, 2), (18, 2)에 배치되어 있으며 두 스피커 간격은 16m입니다. "
        "구역 구분은 폭 5m·10m·5m, 깊이 10m(후방)·15m(전방)를 기준으로 합니다."
    )

st.subheader("선택 지점별 결과")
st.caption("아래 표에서 좌석 격자별 계산 결과를 확인할 수 있습니다.")
table = data[:, [0, 1, 5, 3, 4]]
st.dataframe(
    {"x (m)": table[:,0], "y (m)": table[:,1], "상대 음압 (dB)": table[:,2],
     "C50 (dB)": table[:,3], "C80 (dB)": table[:,4]},
    use_container_width=True, hide_index=True
)

with st.expander("이론적 배경 및 모델의 한계"):
    st.markdown(r"""
**1. 파동의 중첩**

각 음원에서 도달하는 음압을 위상까지 고려해 합산합니다.

\[
p(t)=\sum_i A_i\cos(2\pi f t-2\pi f t_i)
\]

경로별 도달 시간 차이가 위상 차이를 만들며, 그 결과 보강·상쇄 간섭이 나타납니다.

**2. 벽면 반사: 가상 음원법**

각 벽 구간을 직선 반사면으로 근사하고 음원을 벽 반대편에 대칭 이동해 반사 경로를 계산합니다. 이 모델은 각 구간에 대한 1차 반사만 포함합니다.

**3. 명료도 지표**

\[
C_{50}=10\log_{10}\frac{E_{0-50ms}}{E_{50ms-\infty}},
\qquad
C_{80}=10\log_{10}\frac{E_{0-80ms}}{E_{80ms-\infty}}
\]

직접음 도달 시점을 기준으로 50ms 및 80ms 이내의 에너지와 이후 에너지 비율을 계산합니다.

**4. 제한 사항**

2차원 교육용 근사 모델입니다. 천장·바닥, 흡음률, RT60, 다중 반사, 스피커 지향성, 실제 스피커 주파수 응답은 제외합니다. C50/C80은 직접음과 측벽 1차 반사음만을 이용한 근사치이며 전문 음향 시뮬레이션이나 실측값을 대체하지 않습니다. 상대 음압은 계산 격자 내 최대 진폭을 0dB로 정규화한 값이며 dB SPL이 아닙니다.
""")
