from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


SAMPLE_SIZE = 20_000
DATA_PATH = Path(__file__).resolve().parent / "final_student_dataset.csv"

st.set_page_config(
    page_title="Student Stress Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101b35; }
    [data-testid="stSidebar"] * { color: #eef3ff; }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e6eaf2;
        padding: 18px 20px;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(20, 35, 70, 0.04);
    }
    div[data-testid="stPlotlyChart"] {
        background: #ffffff;
        border: 1px solid #e6eaf2;
        border-radius: 14px;
        padding: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading the 20,000-row dashboard sample...")
def load_data(csv_path: str) -> pd.DataFrame:
    data = pd.read_csv(csv_path, nrows=SAMPLE_SIZE)
    numeric_columns = [
        "age",
        "gender_encoded",
        "disability_flag",
        "international_student",
        "first_generation",
        "stress_level_scale",
        "stress_level_3class",
        "anxiety_score",
        "depression_score",
        "burnout_score",
        "sleep_hours_per_day",
        "social_support_score",
        "academic_pressure_score",
        "at_risk",
        "needs_help_score",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    required_columns = {
        "age",
        "gender_encoded",
        "international_student",
        "first_generation",
        "stress_level_scale",
        "stress_level_3class",
        "sleep_hours_per_day",
        "at_risk",
        "needs_help_band",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    return data


try:
    df = load_data(str(DATA_PATH))
except FileNotFoundError:
    st.error(f"Could not find the dataset at `{DATA_PATH}`.")
    st.stop()
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
    st.error(f"Could not load the student dataset: {error}")
    st.stop()

if df.empty:
    st.error("The dataset contains no rows to display.")
    st.stop()

st.sidebar.title("Dashboard filters")
st.sidebar.caption(f"Fast preview: first {len(df):,} rows in the CSV")

valid_ages = df["age"].dropna()
if not valid_ages.empty and valid_ages.min() < valid_ages.max():
    age_range = st.sidebar.slider(
        "Age range",
        min_value=int(valid_ages.min()),
        max_value=int(valid_ages.max()),
        value=(int(valid_ages.min()), int(valid_ages.max())),
    )
else:
    age_range = None

gender_codes = sorted(df["gender_encoded"].dropna().unique().tolist())
selected_gender_codes = st.sidebar.multiselect(
    "Gender code",
    options=gender_codes,
    default=gender_codes,
    format_func=lambda value: f"Code {value:g}",
)

stress_classes = sorted(df["stress_level_3class"].dropna().unique().tolist())
selected_stress_classes = st.sidebar.multiselect(
    "Stress class",
    options=stress_classes,
    default=stress_classes,
    format_func=lambda value: f"Class {value:g}",
)

needs_help_bands = sorted(df["needs_help_band"].dropna().astype(str).unique())
selected_help_bands = st.sidebar.multiselect(
    "Needs-help band",
    options=needs_help_bands,
    default=needs_help_bands,
)

international_filter = st.sidebar.selectbox(
    "International student",
    ["All", "Yes", "No"],
)
first_generation_filter = st.sidebar.selectbox(
    "First-generation student",
    ["All", "Yes", "No"],
)
at_risk_filter = st.sidebar.selectbox(
    "Academic risk",
    ["All", "At risk", "Not at risk"],
)
stress_threshold = st.sidebar.slider(
    "High-stress threshold",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.5,
    help="Students at or above this stress score count as high stress.",
)

filtered = df.copy()
if age_range is not None:
    filtered = filtered[filtered["age"].between(*age_range)]
filtered = filtered[filtered["gender_encoded"].isin(selected_gender_codes)]
filtered = filtered[filtered["stress_level_3class"].isin(selected_stress_classes)]
filtered = filtered[
    filtered["needs_help_band"].astype(str).isin(selected_help_bands)
]
if international_filter != "All":
    expected = 1 if international_filter == "Yes" else 0
    filtered = filtered[filtered["international_student"] == expected]
if first_generation_filter != "All":
    expected = 1 if first_generation_filter == "Yes" else 0
    filtered = filtered[filtered["first_generation"] == expected]
if at_risk_filter != "All":
    expected = 1 if at_risk_filter == "At risk" else 0
    filtered = filtered[filtered["at_risk"] == expected]

st.title("Student Stress & Wellbeing")
st.markdown(
    "Explore stress levels and related wellbeing indicators across the student sample."
)
st.caption(
    "This dashboard analyzes up to the first 20,000 CSV rows for faster loading. "
    "Encoded demographic values are shown as codes, not inferred labels."
)

if filtered.empty:
    st.warning("No students match the selected filters. Adjust the sidebar to continue.")
    st.stop()

stress_average = filtered["stress_level_scale"].mean()
high_stress_share = (
    filtered["stress_level_scale"].ge(stress_threshold).mean() * 100
)
at_risk_share = filtered["at_risk"].eq(1).mean() * 100
anxiety_average = filtered["anxiety_score"].mean()

metric_columns = st.columns(4)
metric_columns[0].metric("Students in view", f"{len(filtered):,}")
metric_columns[1].metric(
    "Average stress",
    f"{stress_average:.1f} / 10" if pd.notna(stress_average) else "N/A",
)
metric_columns[2].metric(
    "High stress",
    f"{high_stress_share:.1f}%",
    help=f"Stress score at or above {stress_threshold:g}.",
)
metric_columns[3].metric(
    "At academic risk",
    f"{at_risk_share:.1f}%",
)

st.markdown("")
left_chart, right_chart = st.columns(2)

with left_chart:
    st.subheader("Stress class distribution")
    class_counts = (
        filtered["stress_level_3class"]
        .dropna()
        .value_counts()
        .sort_index()
        .rename_axis("Stress class")
        .reset_index(name="Students")
    )
    class_counts["Stress class"] = class_counts["Stress class"].map(
        lambda value: f"Class {value:g}"
    )
    class_figure = px.bar(
        class_counts,
        x="Stress class",
        y="Students",
        color="Stress class",
        color_discrete_sequence=["#4f7cff", "#8b6cff", "#ef6b78"],
        text_auto=True,
    )
    class_figure.update_layout(
        showlegend=False,
        xaxis_title="Encoded stress class",
        yaxis_title="Number of students",
        margin=dict(l=12, r=12, t=24, b=12),
    )
    st.plotly_chart(class_figure, width="stretch")

with right_chart:
    st.subheader("Stress score distribution")
    stress_figure = px.histogram(
        filtered.dropna(subset=["stress_level_scale"]),
        x="stress_level_scale",
        nbins=20,
        color_discrete_sequence=["#4f7cff"],
    )
    stress_figure.update_layout(
        xaxis_title="Stress score (0–10)",
        yaxis_title="Number of students",
        bargap=0.08,
        margin=dict(l=12, r=12, t=24, b=12),
    )
    st.plotly_chart(stress_figure, width="stretch")

lower_left, lower_right = st.columns(2)

with lower_left:
    st.subheader("Average stress by age")
    age_stress = (
        filtered.dropna(subset=["age", "stress_level_scale"])
        .groupby("age", as_index=False)["stress_level_scale"]
        .mean()
        .sort_values("age")
    )
    age_figure = px.line(
        age_stress,
        x="age",
        y="stress_level_scale",
        markers=True,
        color_discrete_sequence=["#8b6cff"],
    )
    age_figure.update_layout(
        xaxis_title="Age",
        yaxis_title="Average stress score",
        yaxis=dict(range=[0, 10]),
        margin=dict(l=12, r=12, t=24, b=12),
    )
    st.plotly_chart(age_figure, width="stretch")

with lower_right:
    st.subheader("Stress and sleep")
    scatter_data = filtered.dropna(
        subset=["sleep_hours_per_day", "stress_level_scale", "at_risk"]
    )
    scatter_data = scatter_data.sample(
        n=min(2_000, len(scatter_data)),
        random_state=42,
    )
    scatter_data["Academic risk"] = scatter_data["at_risk"].map(
        {0: "Not at risk", 1: "At risk"}
    )
    sleep_figure = px.scatter(
        scatter_data,
        x="sleep_hours_per_day",
        y="stress_level_scale",
        color="Academic risk",
        opacity=0.65,
        color_discrete_map={"Not at risk": "#4f7cff", "At risk": "#ef6b78"},
        hover_data=["age"],
    )
    sleep_figure.update_layout(
        xaxis_title="Sleep (hours per day)",
        yaxis_title="Stress score",
        yaxis=dict(range=[0, 10]),
        margin=dict(l=12, r=12, t=24, b=12),
    )
    st.plotly_chart(sleep_figure, width="stretch")

st.markdown("---")
st.caption(
    f"Based on {len(filtered):,} of {len(df):,} loaded rows · "
    f"Mean anxiety score: {anxiety_average:.1f}"
    if pd.notna(anxiety_average)
    else f"Based on {len(filtered):,} of {len(df):,} loaded rows."
)
