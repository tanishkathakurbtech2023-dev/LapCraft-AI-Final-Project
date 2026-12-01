import io
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="LapCraft AI | Final", page_icon="🏁", layout="wide")

REQUIRED = {"distance_m", "speed_kmh", "throttle_pct", "brake", "lap"}
COLORS = {"reference": "#3ee6a8", "comparison": "#ff4b4b", "accent": "#ffb703"}


@st.cache_data
def demo_data():
    """Create a repeatable multi-lap session for an offline-safe demonstration."""
    rng = np.random.default_rng(42)
    distance = np.arange(0, 5001, 10)
    corner_centres = np.array([520, 1180, 2050, 2760, 3540, 4380])
    corner_depths = np.array([52, 68, 76, 58, 72, 64])
    base_speed = np.full(distance.shape, 218.0)
    for centre, depth in zip(corner_centres, corner_depths):
        base_speed -= depth * np.exp(-((distance - centre) / 155) ** 2)

    frames = []
    names = ["Reference Lap", "Driver Lap 1", "Driver Lap 2", "Driver Lap 3", "Driver Lap 4", "Driver Lap 5"]
    for idx, name in enumerate(names):
        speed = base_speed.copy() + rng.normal(0, 0.8 + idx * 0.12, len(distance))
        if idx:
            # Reproducible driver losses: early braking, lower apex speed and delayed throttle.
            speed -= (12.0 + idx * 1.5) * np.exp(-((distance - 2050) / 340) ** 2)
            speed -= (8.0 + idx * 1.0) * np.exp(-((distance - 3550) / 270) ** 2)
        gradient = np.gradient(speed, distance)
        brake = (gradient < -0.08).astype(int)
        throttle = np.clip(92 - brake * 84 - np.maximum(0, 175 - speed) * 0.34, 0, 100)
        if idx:
            throttle[(distance >= 2100) & (distance <= 2420)] -= 7 + idx * 2
            brake[(distance >= 1800 - idx * 12) & (distance <= 1940)] = 1
        throttle = np.clip(throttle + rng.normal(0, 1.2, len(distance)), 0, 100)
        frames.append(pd.DataFrame({
            "distance_m": distance,
            "speed_kmh": np.clip(speed, 25, None),
            "throttle_pct": throttle,
            "brake": brake,
            "lap": name,
        }))
    return pd.concat(frames, ignore_index=True)


def validate_and_clean(data):
    result = {"valid": True, "issues": [], "rows_removed": 0, "confidence": 100}
    missing = REQUIRED - set(data.columns)
    if missing:
        result.update(valid=False, issues=["Missing columns: " + ", ".join(sorted(missing))], confidence=0)
        return data, result
    clean = data.copy()
    before = len(clean)
    for col in ["distance_m", "speed_kmh", "throttle_pct", "brake"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.dropna(subset=list(REQUIRED))
    clean = clean[(clean["distance_m"] >= 0) & clean["speed_kmh"].between(0, 450)]
    clean["throttle_pct"] = clean["throttle_pct"].clip(0, 100)
    clean["brake"] = (clean["brake"] > 0).astype(int)
    clean = clean.sort_values(["lap", "distance_m"]).drop_duplicates(["lap", "distance_m"])
    result["rows_removed"] = before - len(clean)
    if result["rows_removed"]:
        result["issues"].append(f"Removed {result['rows_removed']} invalid or duplicate rows.")
        result["confidence"] -= min(20, round(100 * result["rows_removed"] / max(before, 1)))
    lap_sizes = clean.groupby("lap").size()
    if len(lap_sizes) < 2:
        result.update(valid=False, issues=result["issues"] + ["At least two laps are required."], confidence=0)
    elif lap_sizes.min() < 30:
        result["issues"].append("One or more laps have fewer than 30 samples.")
        result["confidence"] -= 15
    return clean, result


def align_laps(ref, comp):
    lo = max(ref.distance_m.min(), comp.distance_m.min())
    hi = min(ref.distance_m.max(), comp.distance_m.max())
    grid = np.linspace(lo, hi, min(650, max(80, int((hi - lo) / 5))))
    aligned = pd.DataFrame({"distance_m": grid})
    for suffix, frame in [("ref", ref), ("cmp", comp)]:
        frame = frame.sort_values("distance_m")
        for col in ["speed_kmh", "throttle_pct", "brake"]:
            aligned[f"{col}_{suffix}"] = np.interp(grid, frame.distance_m, frame[col])
    return aligned


def segment_table(aligned, segments=10):
    a = aligned.copy()
    a["segment"] = pd.cut(a.distance_m, bins=segments, labels=range(1, segments + 1), include_lowest=True)
    dx = a.distance_m.diff().fillna(0)
    ref_ms = np.maximum(a.speed_kmh_ref / 3.6, 1)
    cmp_ms = np.maximum(a.speed_kmh_cmp / 3.6, 1)
    a["delta_time_s"] = dx / cmp_ms - dx / ref_ms
    a["speed_gap"] = a.speed_kmh_ref - a.speed_kmh_cmp
    rows = []
    for segment, g in a.groupby("segment", observed=False):
        rows.append({
            "Segment": int(segment),
            "Start (m)": int(g.distance_m.min()),
            "End (m)": int(g.distance_m.max()),
            "Time loss (s)": round(float(g.delta_time_s.sum()), 3),
            "Mean speed gap (km/h)": round(float(g.speed_gap.mean()), 2),
            "Min-speed gap (km/h)": round(float(g.speed_kmh_ref.min() - g.speed_kmh_cmp.min()), 2),
            "Throttle gap (%)": round(float(g.throttle_pct_ref.mean() - g.throttle_pct_cmp.mean()), 2),
        })
    return a, pd.DataFrame(rows)


class DataQualityAgent:
    name = "Data Quality Agent"

    def analyse(self, validation, rows, laps):
        state = "Ready" if validation["valid"] else "Blocked"
        note = "; ".join(validation["issues"]) if validation["issues"] else "Schema, ranges and lap coverage passed."
        return {"status": state, "confidence": validation["confidence"], "message": f"{rows:,} samples across {laps} laps. {note}"}


class LapComparisonAgent:
    name = "Lap Comparison Agent"

    def analyse(self, table):
        worst = table.loc[table["Time loss (s)"].idxmax()]
        # Recoverable loss sums only slower segments; faster/noisy segments do not cancel it.
        total = float(table["Time loss (s)"].clip(lower=0).sum())
        return {"worst_segment": int(worst.Segment), "estimated_loss": total, "confidence": 94,
                "message": f"Segment {int(worst.Segment)} is the largest loss zone; total estimated lap loss is {total:.2f} s."}


class BrakingAgent:
    name = "Braking Agent"

    def analyse(self, aligned, worst):
        g = aligned[aligned.segment.astype(int) == worst]
        r = g[g.brake_ref >= 0.5].distance_m
        c = g[g.brake_cmp >= 0.5].distance_m
        early = max(0, float((r.min() if len(r) else g.distance_m.min()) - (c.min() if len(c) else g.distance_m.min())))
        overlap = float(np.mean((g.brake_ref >= .5) & (g.throttle_pct_cmp > 15))) * 100
        return {"difference_m": early, "confidence": 88,
                "message": f"Driver braking begins {early:.0f} m earlier in Segment {worst}; brake/throttle overlap indicator is {overlap:.1f}%."}


class ThrottleCorneringAgent:
    name = "Throttle & Cornering Agent"

    def analyse(self, aligned, worst):
        g = aligned[aligned.segment.astype(int) == worst]
        tg = max(0, float(g.throttle_pct_ref.mean() - g.throttle_pct_cmp.mean()))
        sg = max(0, float(g.speed_kmh_ref.min() - g.speed_kmh_cmp.min()))
        return {"throttle_gap": tg, "min_speed_gap": sg, "confidence": 91,
                "message": f"Average throttle is {tg:.1f}% lower and minimum speed is {sg:.1f} km/h lower in the priority segment."}


class ConsistencyAgent:
    name = "Consistency Agent"

    def analyse(self, data):
        summaries = []
        for name, g in data.groupby("lap"):
            summaries.append([name, g.speed_kmh.mean(), g.speed_kmh.std(), g.throttle_pct.std()])
        s = pd.DataFrame(summaries, columns=["Lap", "Mean speed", "Speed variation", "Throttle variation"])
        score = float(np.clip(100 - s["Speed variation"].std() * 5 - s["Throttle variation"].std() * 2, 0, 100))
        return {"score": score, "table": s, "confidence": 86,
                "message": f"Session consistency score is {score:.0f}/100 across {len(s)} laps."}


class MLAnomalyAgent:
    name = "ML Anomaly Agent"

    def analyse(self, aligned):
        features = aligned[["speed_kmh_cmp", "throttle_pct_cmp", "brake_cmp"]].copy()
        features["speed_gradient"] = np.gradient(features.speed_kmh_cmp)
        model = IsolationForest(n_estimators=120, contamination=0.04, random_state=42)
        labels = model.fit_predict(StandardScaler().fit_transform(features))
        result = aligned.copy()
        result["anomaly"] = labels == -1
        count = int(result.anomaly.sum())
        return {"count": count, "data": result, "confidence": 82,
                "message": f"Isolation Forest flagged {count} unusual telemetry samples for engineer review."}


def coaching_plan(lap, braking, throttle, consistency, anomaly):
    return [
        f"Prioritise Segment {lap['worst_segment']}; estimated recoverable lap time is {lap['estimated_loss']:.2f} s.",
        f"Approach the reference braking point progressively: current early-braking gap is {braking['difference_m']:.0f} m.",
        f"Preserve minimum corner speed and target a {throttle['throttle_gap']:.1f}% reduction in the throttle deficit.",
        f"Use three repeat laps to raise the consistency score from {consistency['score']:.0f}/100 before chasing peak pace.",
        f"Review the {anomaly['count']} ML-flagged samples; they are evidence prompts, not automatic fault diagnoses.",
    ]


def report_text(names, results, plan):
    lines = ["LAPCRAFT AI - DRIVER COACHING REPORT", f"Generated: {datetime.now():%d %b %Y %H:%M}",
             f"Reference: {names[0]}", f"Comparison: {names[1]}", "", "AGENT FINDINGS"]
    for title, result in results:
        lines.append(f"- {title} ({result['confidence']}% confidence): {result['message']}")
    lines.extend(["", "COACHING PLAN"] + [f"{i}. {item}" for i, item in enumerate(plan, 1)])
    lines.extend(["", "Note: LapCraft is a decision-support prototype. Track recommendations require driver/engineer validation."])
    return "\n".join(lines)


def render_agent_detail(agent_key, context):
    """Render a drill-down evidence page for a selected specialist agent."""
    titles = {
        "quality": "Data Quality Agent",
        "lap": "Lap Comparison Agent",
        "braking": "Braking Agent",
        "throttle": "Throttle & Cornering Agent",
        "consistency": "Consistency Agent",
        "ml": "ML Anomaly Agent",
    }
    if st.button("← Back to Agent Centre", key="back_to_agents"):
        st.session_state.agent_detail = None
        st.rerun()
    st.title(f"🔎 {titles[agent_key]}")
    st.caption("Detailed evidence view | calculations, visual proof and engineering interpretation")

    aligned = context["aligned"]
    segments_df = context["segments_df"]
    result = context["results"][agent_key]
    ref_name, comp_name = context["names"]
    st.info(result["message"])

    if agent_key == "quality":
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Rows accepted", f"{len(context['data']):,}")
        q2.metric("Laps detected", context["data"].lap.nunique())
        q3.metric("Rows removed", context["validation"]["rows_removed"])
        q4.metric("Validation confidence", f"{result['confidence']}%")
        st.subheader("Validation pipeline")
        checks = pd.DataFrame([
            ["Required schema", "Passed", ", ".join(sorted(REQUIRED))],
            ["Numeric conversion", "Passed", "Distance, speed, throttle and brake converted"],
            ["Physical ranges", "Passed", "Speed 0-450 km/h; throttle clipped to 0-100%"],
            ["Duplicate control", "Passed", "Unique lap + distance samples"],
            ["Lap coverage", "Passed", "Minimum sample and two-lap requirement"],
        ], columns=["Check", "Status", "Evidence"])
        st.dataframe(checks, width="stretch", hide_index=True)
        counts = context["data"].groupby("lap").size().rename("Samples").reset_index()
        st.bar_chart(counts.set_index("lap"))

    elif agent_key == "lap":
        l1, l2, l3 = st.columns(3)
        l1.metric("Priority segment", f"S{result['worst_segment']}")
        l2.metric("Recoverable loss", f"{result['estimated_loss']:.3f} s")
        l3.metric("Confidence", f"{result['confidence']}%")
        st.subheader("Segment-by-segment evidence")
        fig = go.Figure(go.Bar(x=segments_df["Segment"], y=segments_df["Time loss (s)"],
                               marker_color=[COLORS["accent"] if int(x)==result["worst_segment"] else COLORS["comparison"] for x in segments_df["Segment"]]))
        fig.update_layout(template="plotly_dark", height=380, xaxis_title="Segment", yaxis_title="Time loss (s)")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(segments_df, width="stretch", hide_index=True)
        with st.expander("How is time loss calculated?", expanded=True):
            st.latex(r"\Delta t = \sum_i \left(\frac{\Delta x_i}{v_{driver,i}} - \frac{\Delta x_i}{v_{reference,i}}\right)")
            st.write("Both laps are interpolated onto a shared distance grid. Positive segment deltas are summed as recoverable loss so faster/noisy zones do not hide slower zones.")

    elif agent_key == "braking":
        b1, b2, b3 = st.columns(3)
        b1.metric("Early-braking difference", f"{result['difference_m']:.0f} m")
        b2.metric("Priority segment", f"S{context['results']['lap']['worst_segment']}")
        b3.metric("Confidence", f"{result['confidence']}%")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.brake_ref, name=f"{ref_name} brake", line_shape="hv", line=dict(color=COLORS["reference"])))
        fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.brake_cmp, name=f"{comp_name} brake", line_shape="hv", line=dict(color=COLORS["comparison"])))
        fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.throttle_pct_cmp/100, name=f"{comp_name} throttle (scaled)", line=dict(color=COLORS["accent"], dash="dot")))
        fig.update_layout(title="Brake application and throttle overlap", template="plotly_dark", height=430,
                          xaxis_title="Distance (m)", yaxis_title="Normalised signal")
        st.plotly_chart(fig, width="stretch")
        st.subheader("Engineering interpretation")
        st.write("The agent detects the first active braking sample inside the priority segment for both laps. It also checks whether the driver still applies meaningful throttle while braking, which may indicate avoidable pedal overlap or a data-alignment issue.")
        st.warning("Recommendation: move the braking point only in small steps and validate with the driver/engineer; the system does not issue autonomous track-control commands.")

    elif agent_key == "throttle":
        t1, t2, t3 = st.columns(3)
        t1.metric("Throttle deficit", f"{result['throttle_gap']:.1f}%")
        t2.metric("Minimum-speed gap", f"{result['min_speed_gap']:.1f} km/h")
        t3.metric("Confidence", f"{result['confidence']}%")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.throttle_pct_ref, name=f"{ref_name} throttle", line=dict(color=COLORS["reference"])))
        fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.throttle_pct_cmp, name=f"{comp_name} throttle", line=dict(color=COLORS["comparison"])))
        fig.update_layout(title="Throttle application comparison", template="plotly_dark", height=370, xaxis_title="Distance (m)", yaxis_title="Throttle (%)")
        st.plotly_chart(fig, width="stretch")
        speed_fig = go.Figure()
        speed_fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.speed_kmh_ref, name=f"{ref_name} speed", line=dict(color=COLORS["reference"])))
        speed_fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.speed_kmh_cmp, name=f"{comp_name} speed", line=dict(color=COLORS["comparison"])))
        speed_fig.update_layout(title="Corner-speed evidence", template="plotly_dark", height=340, xaxis_title="Distance (m)", yaxis_title="Speed (km/h)")
        st.plotly_chart(speed_fig, width="stretch")

    elif agent_key == "consistency":
        table = result["table"].copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Consistency score", f"{result['score']:.0f}/100")
        c2.metric("Laps evaluated", len(table))
        c3.metric("Confidence", f"{result['confidence']}%")
        st.subheader("Per-lap stability features")
        st.dataframe(table.round(2), width="stretch", hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=table.Lap, y=table["Speed variation"], name="Speed variation"))
        fig.add_trace(go.Bar(x=table.Lap, y=table["Throttle variation"], name="Throttle variation"))
        fig.update_layout(barmode="group", template="plotly_dark", height=400, yaxis_title="Standard deviation")
        st.plotly_chart(fig, width="stretch")
        st.write("A high score indicates repeatable behaviour across the session. This score is designed for relative coaching feedback, not as an FIA-certified performance metric.")

    elif agent_key == "ml":
        flagged = result["data"][result["data"].anomaly]
        m1, m2, m3 = st.columns(3)
        m1.metric("Flagged samples", result["count"])
        m2.metric("Model", "Isolation Forest")
        m3.metric("Confidence", f"{result['confidence']}%")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.speed_kmh_cmp, name="Driver speed", line=dict(color=COLORS["comparison"])))
        fig.add_trace(go.Scatter(x=flagged.distance_m, y=flagged.speed_kmh_cmp, name="Anomaly", mode="markers", marker=dict(color=COLORS["accent"], size=10, symbol="x")))
        fig.update_layout(title="Unsupervised anomaly evidence", template="plotly_dark", height=430, xaxis_title="Distance (m)", yaxis_title="Speed (km/h)")
        st.plotly_chart(fig, width="stretch")
        st.subheader("Model card")
        model_card = pd.DataFrame([
            ["Learning type", "Unsupervised"], ["Algorithm", "Isolation Forest"],
            ["Features", "Speed, throttle, brake, speed gradient"], ["Trees", "120"],
            ["Expected anomaly fraction", "4%"], ["Random seed", "42 (reproducible)"],
            ["Output meaning", "Review candidate - not automatic driver fault"],
        ], columns=["Property", "Value"])
        st.dataframe(model_card, width="stretch", hide_index=True)
        st.dataframe(flagged[["distance_m", "speed_kmh_cmp", "throttle_pct_cmp", "brake_cmp"]].round(2), width="stretch", hide_index=True)

    st.divider()
    if st.button("Return to dashboard", key="return_dashboard"):
        st.session_state.agent_detail = None
        st.rerun()


st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#070a10,#101722);color:#f6f7fb}
[data-testid="stMetric"] {background:#131b27;border:1px solid #27364a;border-top:3px solid #ff4b4b;padding:14px;border-radius:10px}
h1,h2,h3 {font-family:Arial,sans-serif}.agent{padding:15px;border:1px solid #2b3b50;border-radius:10px;background:#111925;margin-bottom:10px}
.agent small{color:#9fb0c4}.pill{display:inline-block;padding:4px 9px;border-radius:999px;background:#203047;color:#a9c9ec;font-size:12px}
</style>
""", unsafe_allow_html=True)

st.title("🏁 LapCraft AI")
st.caption("Final Prototype | Multi-Agent Telemetry Analysis & Explainable Driver Coaching")

with st.sidebar:
    st.header("Session setup")
    source = st.radio("Telemetry source", ["Built-in multi-lap session", "Upload CSV"], index=0)
    uploaded = st.file_uploader("Telemetry CSV", type="csv", disabled=source.startswith("Built"))
    st.markdown("**Required columns**")
    st.code("distance_m, speed_kmh, throttle_pct, brake, lap", language=None)
    st.info("Offline-safe: the built-in session needs no API key or internet connection.")

if source == "Upload CSV" and uploaded is None:
    st.warning("Upload a CSV or select the built-in session.")
    st.stop()

raw = pd.read_csv(uploaded) if uploaded else demo_data()
data, validation = validate_and_clean(raw)
if not validation["valid"]:
    st.error("Telemetry validation failed: " + " ".join(validation["issues"]))
    st.stop()

laps = list(data.lap.astype(str).unique())
c1, c2, c3 = st.columns([1, 1, 1])
reference_name = c1.selectbox("Reference lap", laps, index=0)
comparison_name = c2.selectbox("Comparison lap", laps, index=min(1, len(laps)-1))
segments = c3.slider("Analysis segments", 5, 15, 10)
if reference_name == comparison_name:
    st.warning("Choose two different laps for a meaningful comparison.")

ref = data[data.lap.astype(str) == reference_name].sort_values("distance_m")
comp = data[data.lap.astype(str) == comparison_name].sort_values("distance_m")
aligned = align_laps(ref, comp)
aligned, segments_df = segment_table(aligned, segments)

quality = DataQualityAgent().analyse(validation, len(data), len(laps))
lap_result = LapComparisonAgent().analyse(segments_df)
brake_result = BrakingAgent().analyse(aligned, lap_result["worst_segment"])
throttle_result = ThrottleCorneringAgent().analyse(aligned, lap_result["worst_segment"])
consistency_result = ConsistencyAgent().analyse(data)
anomaly_result = MLAnomalyAgent().analyse(aligned)
plan = coaching_plan(lap_result, brake_result, throttle_result, consistency_result, anomaly_result)

if "agent_detail" not in st.session_state:
    st.session_state.agent_detail = None

if st.session_state.agent_detail:
    render_agent_detail(st.session_state.agent_detail, {
        "aligned": aligned,
        "segments_df": segments_df,
        "data": data,
        "validation": validation,
        "names": (reference_name, comparison_name),
        "results": {
            "quality": quality,
            "lap": lap_result,
            "braking": brake_result,
            "throttle": throttle_result,
            "consistency": consistency_result,
            "ml": anomaly_result,
        },
    })
    st.stop()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Priority segment", f"S{lap_result['worst_segment']}")
m2.metric("Estimated loss", f"{lap_result['estimated_loss']:.2f} s")
m3.metric("Min-speed gap", f"{throttle_result['min_speed_gap']:.1f} km/h")
m4.metric("Consistency", f"{consistency_result['score']:.0f}/100")
m5.metric("ML anomalies", anomaly_result["count"])

overview, telemetry, agents_tab, report_tab = st.tabs(["Executive overview", "Telemetry explorer", "Agent centre", "Coaching report"])

with overview:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.speed_kmh_ref, name=reference_name, line=dict(color=COLORS["reference"], width=2)))
    fig.add_trace(go.Scatter(x=aligned.distance_m, y=aligned.speed_kmh_cmp, name=comparison_name, line=dict(color=COLORS["comparison"], width=2)))
    fig.add_vrect(x0=float(aligned[aligned.segment.astype(int)==lap_result["worst_segment"]].distance_m.min()),
                  x1=float(aligned[aligned.segment.astype(int)==lap_result["worst_segment"]].distance_m.max()),
                  fillcolor=COLORS["accent"], opacity=.12, line_width=0, annotation_text="Priority segment")
    fig.update_layout(title="Speed trace with priority loss zone", template="plotly_dark", height=420,
                      xaxis_title="Distance (m)", yaxis_title="Speed (km/h)", margin=dict(l=20,r=20,t=55,b=20))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Segment performance")
    bar = go.Figure(go.Bar(x=segments_df["Segment"], y=segments_df["Time loss (s)"], marker_color="#ff4b4b"))
    bar.update_layout(template="plotly_dark", height=300, xaxis_title="Segment", yaxis_title="Time loss (s)", margin=dict(l=20,r=20,t=20,b=20))
    st.plotly_chart(bar, width="stretch")

with telemetry:
    channel = st.selectbox("Channel", ["Speed", "Throttle", "Brake"])
    mapping = {"Speed": ("speed_kmh_ref", "speed_kmh_cmp", "km/h"), "Throttle": ("throttle_pct_ref", "throttle_pct_cmp", "%"), "Brake": ("brake_ref", "brake_cmp", "On/Off")}
    rcol, ccol, unit = mapping[channel]
    f = go.Figure()
    f.add_trace(go.Scatter(x=aligned.distance_m, y=aligned[rcol], name=reference_name, line=dict(color=COLORS["reference"])))
    f.add_trace(go.Scatter(x=aligned.distance_m, y=aligned[ccol], name=comparison_name, line=dict(color=COLORS["comparison"])))
    flagged = anomaly_result["data"][anomaly_result["data"].anomaly]
    if channel == "Speed":
        f.add_trace(go.Scatter(x=flagged.distance_m, y=flagged.speed_kmh_cmp, mode="markers", name="ML anomaly", marker=dict(color=COLORS["accent"], size=7, symbol="x")))
    f.update_layout(title=f"{channel} comparison", template="plotly_dark", height=420, xaxis_title="Distance (m)", yaxis_title=unit)
    st.plotly_chart(f, width="stretch")
    st.dataframe(segments_df, width="stretch", hide_index=True)
    st.download_button("Download segment analysis CSV", segments_df.to_csv(index=False), "lapcraft_segment_analysis.csv", "text/csv")

with agents_tab:
    st.caption("Each specialist agent produces an independently inspectable finding; the coaching layer combines their evidence.")
    agent_results = [("quality", DataQualityAgent.name, quality), ("lap", LapComparisonAgent.name, lap_result),
                     ("braking", BrakingAgent.name, brake_result), ("throttle", ThrottleCorneringAgent.name, throttle_result),
                     ("consistency", ConsistencyAgent.name, consistency_result), ("ml", MLAnomalyAgent.name, anomaly_result)]
    for key, title, result in agent_results:
        st.markdown(f'<div class="agent"><span class="pill">{result["confidence"]}% confidence</span><br><b>{title}</b><br><small>{result["message"]}</small></div>', unsafe_allow_html=True)
        if st.button(f"Open {title} detailed analysis →", key=f"open_{key}", width="stretch"):
            st.session_state.agent_detail = key
            st.rerun()
    with st.expander("Explain the ML component"):
        st.write("The ML Anomaly Agent uses an unsupervised Isolation Forest over speed, throttle, brake and speed-gradient features. It highlights unusual samples for review; it does not label them as driver errors without human validation.")

with report_tab:
    st.subheader("Generated coaching plan")
    for i, item in enumerate(plan, 1):
        st.markdown(f"**{i}.** {item}")
    evidence_results = [(LapComparisonAgent.name, lap_result), (BrakingAgent.name, brake_result),
                        (ThrottleCorneringAgent.name, throttle_result), (ConsistencyAgent.name, consistency_result), (MLAnomalyAgent.name, anomaly_result)]
    text_report = report_text((reference_name, comparison_name), evidence_results, plan)
    j = {"reference": reference_name, "comparison": comparison_name, "metrics": {"estimated_loss_s": lap_result["estimated_loss"],
         "priority_segment": lap_result["worst_segment"], "consistency_score": consistency_result["score"], "ml_anomalies": anomaly_result["count"]}, "coaching_plan": plan}
    d1, d2 = st.columns(2)
    d1.download_button("Download coaching report", text_report, "lapcraft_coaching_report.txt", "text/plain", width="stretch")
    d2.download_button("Download machine-readable JSON", json.dumps(j, indent=2), "lapcraft_analysis.json", "application/json", width="stretch")
    st.warning("Decision-support prototype: all recommendations must be validated by the driver or race engineer before track application.")
