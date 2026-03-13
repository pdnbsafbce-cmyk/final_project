from __future__ import annotations

from pathlib import Path
import math
import re
import warnings

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="교산 스마트 교통안전 시설 최적 입지 대시보드",
    layout="wide",
)

try:
    import pydeck as pdk
except Exception:
    pdk = None


# ------------------------------------------------------------
# 경로 / 기본 설정
# ------------------------------------------------------------
FACILITY_COST = {
    "스마트 횡단보도": 120,
    "AI CCTV": 80,
    "우회전 경고 전광판": 50,
    "스마트 스쿨존 단속": 200,
    "보행자 감지 신호기": 150,
    "가드펜스": 40,
    "고원식 횡단보도": 180,
}

FACILITY_EFFECT = {
    "스마트 횡단보도": 0.28,
    "AI CCTV": 0.18,
    "우회전 경고 전광판": 0.20,
    "스마트 스쿨존 단속": 0.42,
    "보행자 감지 신호기": 0.32,
    "가드펜스": 0.22,
    "고원식 횡단보도": 0.40,
}


def find_project_root(start: Path) -> Path:
    start = start.resolve()
    for base in [start] + list(start.parents):
        if (base / "data").exists() or (base / "01_preprocessing").exists():
            return base
    return start


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent)
DATA_CSV = PROJECT_ROOT / "data" / "csv"
GEN_DIR = PROJECT_ROOT / "07_dashboard" / "generated_outputs"
GEN_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 유틸
# ------------------------------------------------------------
def detect_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_point_text(text: str):
    if pd.isna(text):
        return None, None
    s = str(text)

    # POINT / POINT Z
    m = re.search(r"POINT(?:\s+Z)?\s*\(\s*([0-9eE\.\-]+)\s+([0-9eE\.\-]+)", s)
    if m:
        return float(m.group(1)), float(m.group(2))

    # POLYGON 계열 WKT는 centroid 근사치 계산
    nums = re.findall(r"([0-9eE\.\-]+)\s+([0-9eE\.\-]+)(?:\s+[0-9eE\.\-]+)?", s)
    if nums:
        xs = [float(x) for x, _ in nums[:1000]]
        ys = [float(y) for _, y in nums[:1000]]
        if xs and ys:
            return sum(xs) / len(xs), sum(ys) / len(ys)

    return None, None


def attach_latlon(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    lat_col = detect_col(out, ["lat", "latitude", "y", "위도"])
    lon_col = detect_col(out, ["lon", "lng", "longitude", "x", "경도"])
    if lat_col and lon_col:
        out["_lat"] = coerce_numeric(out[lat_col])
        out["_lon"] = coerce_numeric(out[lon_col])
        return out

    geom_col = detect_col(out, ["geometry", "wkt", "geom"])
    if geom_col:
        parsed = out[geom_col].apply(parse_point_text)
        out["_lon"] = parsed.apply(lambda x: x[0])
        out["_lat"] = parsed.apply(lambda x: x[1])
        return out

    return out


def safe_mean(df: pd.DataFrame, col: str | None) -> float:
    if col is None or col not in df.columns or df.empty:
        return 0.0
    ser = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(ser.mean()) if len(ser) else 0.0


def safe_sum(df: pd.DataFrame, col: str | None) -> float:
    if col is None or col not in df.columns or df.empty:
        return 0.0
    ser = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return float(ser.sum()) if len(ser) else 0.0


def score_nearby_count(df: pd.DataFrame, lon: float, lat: float, deg: float = 0.0015) -> int:
    if df.empty or math.isnan(lon) or math.isnan(lat):
        return 0
    return int(((df["lon"].sub(lon).abs() <= deg) & (df["lat"].sub(lat).abs() <= deg)).sum())


def read_csv_safe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")

# ------------------------------------------------------------
# 교산 영역 필터
# ------------------------------------------------------------
GYOSAN_MIN_LON = 127.1832255675
GYOSAN_MAX_LON = 127.2260973301
GYOSAN_MIN_LAT = 37.4912438457
GYOSAN_MAX_LAT = 37.5390944432

def filter_to_gyosan(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    out = df.copy()

    lat_col = detect_col(out, ["_lat", "lat", "latitude", "y", "위도"])
    lon_col = detect_col(out, ["_lon", "lon", "lng", "longitude", "x", "경도"])

    if not lat_col or not lon_col:
        return out

    out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")
    out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")

    out = out[
        (out[lon_col] >= GYOSAN_MIN_LON) &
        (out[lon_col] <= GYOSAN_MAX_LON) &
        (out[lat_col] >= GYOSAN_MIN_LAT) &
        (out[lat_col] <= GYOSAN_MAX_LAT)
    ].copy()

    return out

# ------------------------------------------------------------
# 결과 데이터 자동 생성
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_dashboard_outputs() -> dict[str, Path]:
    risk_path = DATA_CSV / "100m격자_사고타겟(건수_위험점수_교통약자)f.csv"
    if not risk_path.exists():
        raise FileNotFoundError(f"필수 파일을 찾지 못했습니다: {risk_path}")

    risk = read_csv_safe(risk_path)
    for c in ["lon", "lat", "risk_score", "acc_count"]:
        if c in risk.columns:
            risk[c] = pd.to_numeric(risk[c], errors="coerce")

    risk = risk.dropna(subset=["lon", "lat", "risk_score"]).copy()
    risk = filter_to_gyosan(risk)

    if risk.empty:
        raise ValueError("교산 영역으로 필터링한 위험도 데이터가 비어 있습니다.")

    q85 = float(risk["risk_score"].quantile(0.85))
    q95 = float(risk["risk_score"].quantile(0.95))
    hotspot = risk[risk["risk_score"] >= q85].copy().sort_values("risk_score", ascending=False).reset_index(drop=True)
    hotspot["grid_id"] = range(1, len(hotspot) + 1)

    # 보조 데이터
    def optional_csv(name: str) -> pd.DataFrame:
        path = DATA_CSV / name
        if not path.exists():
            return pd.DataFrame(columns=["lon", "lat"])
        df = read_csv_safe(path)
        for c in ["lon", "lat"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "lon" not in df.columns or "lat" not in df.columns:
            return pd.DataFrame(columns=["lon", "lat"])
        df = df.dropna(subset=["lon", "lat"]).copy()
        df = filter_to_gyosan(df)
        return df

    school_zone = optional_csv("14._어린이보호구역.csv")
    school = optional_csv("15._학교현황.csv")
    kinder = optional_csv("16._유치원현황.csv")
    childcare = optional_csv("17._어린이집현황.csv")
    crosswalk = optional_csv("18._횡단보도_위치정보.csv")
    busstop = optional_csv("19._버스정류장_위치정보.csv")
    cctv = optional_csv("20._CCTV_현황.csv")
    hump = optional_csv("21._과속방지턱_현황.csv")

    recs = []
    for _, row in hotspot.iterrows():
        lon = float(row["lon"])
        lat = float(row["lat"])
        school_related = (
            score_nearby_count(school_zone, lon, lat, 0.0018)
            + score_nearby_count(school, lon, lat, 0.0018)
            + score_nearby_count(kinder, lon, lat, 0.0018)
            + score_nearby_count(childcare, lon, lat, 0.0018)
        )
        cross_cnt = score_nearby_count(crosswalk, lon, lat, 0.0012)
        bus_cnt = score_nearby_count(busstop, lon, lat, 0.0012)
        cctv_cnt = score_nearby_count(cctv, lon, lat, 0.0012)
        hump_cnt = score_nearby_count(hump, lon, lat, 0.0012)

        if school_related >= 1:
            facility = "스마트 스쿨존 단속"
        elif cross_cnt >= 2 and cctv_cnt == 0:
            facility = "AI CCTV"
        elif bus_cnt >= 2 or cross_cnt >= 1:
            facility = "스마트 횡단보도"
        elif float(row["risk_score"]) >= q95 and hump_cnt == 0:
            facility = "고원식 횡단보도"
        elif cctv_cnt >= 1:
            facility = "우회전 경고 전광판"
        else:
            facility = "가드펜스"

        rate = FACILITY_EFFECT[facility]
        cost = FACILITY_COST[facility]
        risk_before = float(row["risk_score"])
        risk_after = risk_before * (1 - rate)
        recs.append(
            {
                "grid_id": int(row["grid_id"]),
                "grid_x": row.get("grid_x"),
                "grid_y": row.get("grid_y"),
                "lon": lon,
                "lat": lat,
                "risk_before": risk_before,
                "recommended_facility": facility,
                "facility_cost": cost,
                "reduction_rate": rate,
                "risk_after": risk_after,
                "mean_reduction_pct": rate * 100,
                "expected_benefit": risk_before - risk_after,
                "school_related": school_related,
                "cross_cnt": cross_cnt,
                "bus_cnt": bus_cnt,
                "cctv_cnt": cctv_cnt,
                "speed_cnt": hump_cnt,
                "priority_score": (risk_before - risk_after) / cost,
                "geometry": f"POINT ({lon} {lat})",
            }
        )

    hotspot_rec = pd.DataFrame(recs).sort_values(["priority_score", "risk_before"], ascending=False).reset_index(drop=True)

    facility_summary = hotspot_rec.groupby("recommended_facility", as_index=False).agg(
        hotspot_count=("grid_id", "count"),
        mean_risk_before=("risk_before", "mean"),
        mean_risk_after=("risk_after", "mean"),
        mean_reduction_pct=("mean_reduction_pct", "mean"),
        total_cost=("facility_cost", "sum"),
    )

    budgets = [200, 300, 400, 500, 700, 1000, 1500, 2000]
    budget_rows = []
    plan_rows = []
    ranked = hotspot_rec.sort_values(["priority_score", "risk_before"], ascending=False).reset_index(drop=True)

    for budget in budgets:
        temp = ranked.copy()
        temp["cum_cost"] = temp["facility_cost"].cumsum()
        selected = temp[temp["cum_cost"] <= budget].copy()

        budget_rows.append(
            {
                "budget": budget,
                "selected_count": len(selected),
                "total_cost": float(selected["facility_cost"].sum()) if len(selected) else 0,
                "avg_risk_before": float(selected["risk_before"].mean()) if len(selected) else 0,
                "avg_risk_after": float(selected["risk_after"].mean()) if len(selected) else 0,
                "avg_reduction_pct": float(selected["mean_reduction_pct"].mean()) if len(selected) else 0,
                "total_expected_benefit": float(selected["expected_benefit"].sum()) if len(selected) else 0,
            }
        )

        if len(selected):
            selected = selected.copy()
            selected["selected_budget"] = budget
            selected["opt_facility"] = selected["recommended_facility"]
            selected["risk_after_budget"] = selected["risk_after"]
            selected["risk_reduction_pct_budget"] = selected["mean_reduction_pct"]
            selected["cost"] = selected["facility_cost"]
            plan_rows.append(
                selected[
                    [
                        "selected_budget",
                        "grid_id",
                        "grid_x",
                        "grid_y",
                        "lon",
                        "lat",
                        "opt_facility",
                        "risk_before",
                        "risk_after_budget",
                        "risk_reduction_pct_budget",
                        "facility_cost",
                        "cost",
                        "expected_benefit",
                        "geometry",
                    ]
                ]
            )

    budget_summary = pd.DataFrame(budget_rows)
    budget_plan = pd.concat(plan_rows, ignore_index=True) if plan_rows else pd.DataFrame()
    risk_map = risk[[c for c in ["grid_x", "grid_y", "acc_count", "risk_score", "lon", "lat"] if c in risk.columns]].copy()

    paths = {
        "budget_plan": GEN_DIR / "gyosan_budget_optimized_facility_plan.csv",
        "budget_summary": GEN_DIR / "gyosan_budget_scenarios_summary.csv",
        "hotspot": GEN_DIR / "gyosan_hotspot_facility_recommendation.csv",
        "facility_summary": GEN_DIR / "gyosan_facility_summary.csv",
        "risk_map": GEN_DIR / "gyosan_risk_score_grid.csv",
    }

    budget_plan.to_csv(paths["budget_plan"], index=False, encoding="utf-8-sig")
    budget_summary.to_csv(paths["budget_summary"], index=False, encoding="utf-8-sig")
    hotspot_rec.to_csv(paths["hotspot"], index=False, encoding="utf-8-sig")
    facility_summary.to_csv(paths["facility_summary"], index=False, encoding="utf-8-sig")
    risk_map.to_csv(paths["risk_map"], index=False, encoding="utf-8-sig")
    return paths


# ------------------------------------------------------------
# 데이터 로드
# ------------------------------------------------------------
paths = build_dashboard_outputs()

budget_plan = attach_latlon(read_csv_safe(paths["budget_plan"]))
budget_plan = filter_to_gyosan(budget_plan)

budget_summary = read_csv_safe(paths["budget_summary"])

hotspot_df = attach_latlon(read_csv_safe(paths["hotspot"]))
hotspot_df = filter_to_gyosan(hotspot_df)

facility_summary = read_csv_safe(paths["facility_summary"])

risk_df = attach_latlon(read_csv_safe(paths["risk_map"]))
risk_df = filter_to_gyosan(risk_df)

# 컬럼 자동 인식
budget_col = detect_col(budget_summary, ["budget", "budget_million_krw", "scenario_budget"])
selected_budget_col = detect_col(budget_plan, ["selected_budget", "budget", "budget_million_krw"])
facility_col = detect_col(budget_plan, ["opt_facility", "primary_facility", "recommended_facilities", "facility"])
risk_before_col = detect_col(budget_plan, ["risk_before", "mean_risk_before"])
risk_after_col = detect_col(budget_plan, ["risk_after_budget", "risk_after", "mean_risk_after"])
reduction_pct_col = detect_col(budget_plan, ["risk_reduction_pct_budget", "mean_reduction_pct"])
cost_col = detect_col(budget_plan, ["facility_cost", "cost"])
hotspot_facility_col = detect_col(hotspot_df, ["recommended_facility", "primary_facility", "recommended_facilities", "facility"])
risk_score_col = detect_col(risk_df, ["risk_score", "RiskScore_A", "RiskScore_A_norm", "risk"])

st.title("🚦 교산 스마트 교통안전 시설 최적 입지 대시보드")
st.caption("100m 격자 위험도 · hotspot · 시설 추천 · 사고 감소 시뮬레이션 · 예산 최적화 결과를 통합한 발표 시연용 대시보드")

# ------------------------------------------------------------
# 사이드바
# ------------------------------------------------------------
st.sidebar.header("⚙️ 대시보드 설정")
available_budgets = []
if budget_col:
    temp = pd.to_numeric(budget_summary[budget_col], errors="coerce").dropna()
    if len(temp):
        available_budgets = sorted(temp.astype(int).unique().tolist())

selected_budget = None
filtered_plan = budget_plan.copy()
if selected_budget_col and available_budgets:
    default_budget = 1000 if 1000 in available_budgets else available_budgets[min(len(available_budgets) - 1, 3)]
    selected_budget = st.sidebar.select_slider("예산 시나리오 (백만원)", options=available_budgets, value=default_budget)
    filtered_plan = budget_plan[pd.to_numeric(budget_plan[selected_budget_col], errors="coerce") == selected_budget].copy()

available_facilities = sorted(filtered_plan[facility_col].dropna().astype(str).unique().tolist()) if facility_col else []
selected_facilities = st.sidebar.multiselect("시설 유형 선택", available_facilities, default=available_facilities)
if facility_col and selected_facilities:
    filtered_plan = filtered_plan[filtered_plan[facility_col].astype(str).isin(selected_facilities)].copy()

st.sidebar.markdown("### 시설 단가(백만원)")
st.sidebar.dataframe(pd.DataFrame({"시설": list(FACILITY_COST.keys()), "단가": list(FACILITY_COST.values())}), hide_index=True, use_container_width=True)

# ------------------------------------------------------------
# KPI
# ------------------------------------------------------------
before_mean = safe_mean(filtered_plan, risk_before_col)
after_mean = safe_mean(filtered_plan, risk_after_col)
reduction_mean = safe_mean(filtered_plan, reduction_pct_col)
total_cost = safe_sum(filtered_plan, cost_col)

k1, k2, k3, k4 = st.columns(4)
k1.metric("선정 hotspot 수", f"{len(filtered_plan):,}")
k2.metric("평균 위험도(설치 전)", f"{before_mean:.3f}")
k3.metric("평균 위험도(설치 후)", f"{after_mean:.3f}", delta=f"-{max(before_mean-after_mean, 0):.3f}")
k4.metric("평균 위험 감소율", f"{reduction_mean:.1f}%")

k5, k6 = st.columns(2)
k5.metric("총 설치 비용", f"{total_cost:,.0f} 백만원")
k6.metric("적용 예산", f"{selected_budget:,.0f} 백만원" if selected_budget is not None else "전체 결과")

# ------------------------------------------------------------
# 지도
# ------------------------------------------------------------
st.subheader("🗺️ 공간 결과 시각화")
map_tabs = st.tabs(["최적화 시설 위치", "hotspot 추천 위치", "100m 격자 위험도"])


def draw_map(df: pd.DataFrame, label_col: str | None, title: str, color=(0, 128, 255), radius=60):
    if pdk is None:
        st.info("지도 표시를 위해 `pydeck` 설치가 필요합니다. `pip install pydeck` 후 다시 실행해 주세요.")
        return

    if "_lat" not in df.columns or "_lon" not in df.columns:
        st.info(f"{title} 지도에 사용할 좌표 컬럼을 찾지 못했습니다.")
        return

    map_df = df.dropna(subset=["_lat", "_lon"]).copy()
    if map_df.empty:
        st.info(f"{title} 지도에 표시할 좌표 데이터가 없습니다.")
        return

    if label_col and label_col in map_df.columns:
        tooltip_html = f"<b>{label_col}</b>: {{{label_col}}}<br/><b>위도</b>: {{_lat}}<br/><b>경도</b>: {{_lon}}"
    else:
        tooltip_html = "<b>위치</b>"

    layer = pdk.Layer(
        "ScatterplotLayer",
        map_df,
        get_position='[_lon, _lat]',
        get_radius=radius,
        get_fill_color=list(color) + [170],
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=float(map_df["_lat"].mean()),
        longitude=float(map_df["_lon"].mean()),
        zoom=12.2,
    )

    st.pydeck_chart(
        pdk.Deck(
            map_style="mapbox://styles/mapbox/light-v9",
            initial_view_state=view_state,
            layers=[layer],
            tooltip={"html": tooltip_html},
        ),
        use_container_width=True,
    )


with map_tabs[0]:
    draw_map(filtered_plan, facility_col, "최적화 시설 위치", color=(0, 140, 255), radius=95)

with map_tabs[1]:
    hotspot_filtered = hotspot_df.copy()
    if hotspot_facility_col and selected_facilities:
        hotspot_filtered = hotspot_filtered[hotspot_filtered[hotspot_facility_col].astype(str).isin(selected_facilities)].copy()
    draw_map(hotspot_filtered, hotspot_facility_col, "hotspot 추천 위치", color=(255, 120, 0), radius=80)

with map_tabs[2]:
    if not risk_df.empty and risk_score_col:
        show_risk = risk_df.copy()
        show_risk["_risk"] = pd.to_numeric(show_risk[risk_score_col], errors="coerce").fillna(0)
        show_risk = show_risk.sort_values("_risk", ascending=False).head(800)
        draw_map(show_risk, risk_score_col, "100m 격자 위험도", color=(220, 60, 60), radius=55)
    else:
        st.info("위험도 지도를 표시할 입력 데이터가 없습니다.")

# ------------------------------------------------------------
# 차트 및 표
# ------------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("📊 시설별 설치 현황")
    if facility_col and not filtered_plan.empty:
        install_count = filtered_plan[facility_col].astype(str).value_counts().rename_axis("시설").reset_index(name="건수")
        st.bar_chart(install_count.set_index("시설")["건수"])
        st.dataframe(install_count, use_container_width=True, hide_index=True)
    else:
        st.info("표시할 시설 데이터가 없습니다.")

with right:
    st.subheader("📈 예산 시나리오별 효과 비교")
    effect_col = detect_col(budget_summary, ["total_expected_benefit", "avg_reduction_pct", "mean_reduction_pct", "expected_reduction"])
    show_cols = [c for c in [budget_col, effect_col] if c]
    if len(show_cols) >= 2:
        chart_df = budget_summary[show_cols].copy()
        chart_df.columns = ["예산", "효과"]
        chart_df["예산"] = pd.to_numeric(chart_df["예산"], errors="coerce")
        chart_df["효과"] = pd.to_numeric(chart_df["효과"], errors="coerce")
        chart_df = chart_df.dropna().sort_values("예산")
        st.line_chart(chart_df.set_index("예산")["효과"])
        st.dataframe(chart_df, use_container_width=True, hide_index=True)
    else:
        st.info("예산 효과 비교 데이터를 생성하지 못했습니다.")

st.subheader("🧪 사고 감소 시뮬레이션 요약")
st.dataframe(facility_summary, use_container_width=True, hide_index=True)

st.subheader("🗂️ 최적화 결과 상세")
st.dataframe(filtered_plan, use_container_width=True, hide_index=True)

csv_bytes = filtered_plan.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
st.download_button(
    "최적화 결과 CSV 다운로드",
    data=csv_bytes,
    file_name="gyosan_dashboard_filtered_result.csv",
    mime="text/csv",
)

with st.expander("생성된 대시보드용 파일 경로 보기"):
    st.write({k: str(v) for k, v in paths.items()})
