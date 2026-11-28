"""
Railway Fleet Sensor Analytics Dashboard
Streamlit deployment entry point: app.py

Analyses:
Q1 - Operational load and sensor metrics across railway lines
Q2 - Wheel wear progression and wear rate per 1,000 km
Q3 - Telemetry anomaly detection using Z-scores
Q4 - Pearson correlations and multiple linear regression
"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------- Page setup -----------------------------
st.set_page_config(
    page_title="Railway Fleet Sensor Analytics",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🚆 Railway Fleet Sensor Analytics")
st.caption(
    "Operational performance, wheel wear, telemetry anomalies, "
    "correlations and regression analysis."
)

REQUIRED_COLUMNS = [
    "date", "train_id", "line", "vibration_mm_s", "brake_temp_c",
    "wheel_wear_mm", "motor_current_a", "mileage_km"
]
SENSOR_COLUMNS = ["vibration_mm_s", "brake_temp_c", "motor_current_a"]
NUMERIC_COLUMNS = [
    "vibration_mm_s", "brake_temp_c", "wheel_wear_mm",
    "motor_current_a", "mileage_km"
]


# ----------------------------- Data loading -----------------------------
@st.cache_data
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO
    data = pd.read_csv(BytesIO(file_bytes))
    return prepare_data(data)


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["line"] = data["line"].astype("string").str.strip()
    data["train_id"] = data["train_id"].astype("string").str.strip()

    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["date", "train_id", "line"])
    if data.empty:
        raise ValueError("No valid records remain after data preparation.")
    return data.sort_values(["train_id", "date"]).reset_index(drop=True)


def get_dataset():
    uploaded = st.sidebar.file_uploader(
        "Upload fleet sensor CSV",
        type=["csv"],
        help="Upload the supplied fleet sensor dataset or another CSV with the same columns.",
    )
    if uploaded is not None:
        try:
            return load_csv(uploaded.getvalue()), uploaded.name
        except Exception as exc:
            st.error(f"Unable to load uploaded file: {exc}")
            st.stop()

    # The supplied CSV should be committed to the GitHub repository
    # in the same directory as app.py, named fleet_sensors.csv.
    local_path = Path(__file__).parent / "fleet_sensors.csv"
    if local_path.exists():
        try:
            return load_csv(local_path.read_bytes()), local_path.name
        except Exception as exc:
            st.error(f"Unable to load fleet_sensors.csv: {exc}")
            st.stop()

    st.info(
        "Upload your fleet sensor CSV in the sidebar, or add "
        "`fleet_sensors.csv` to the GitHub repository beside `app.py`."
    )
    st.stop()


# ----------------------------- Q1 -----------------------------
def analyze_q1(data: pd.DataFrame) -> pd.DataFrame:
    work = data.dropna(subset=["line"]).copy()
    summary = (
        work.groupby("line")
        .agg(
            records=("train_id", "size"),
            trains=("train_id", "nunique"),
            vib_mean=("vibration_mm_s", "mean"),
            vib_max=("vibration_mm_s", "max"),
            brake_mean=("brake_temp_c", "mean"),
            brake_max=("brake_temp_c", "max"),
            curr_mean=("motor_current_a", "mean"),
            curr_max=("motor_current_a", "max"),
            mileage_mean=("mileage_km", "mean"),
            mileage_total=("mileage_km", "sum"),
        )
        .round(3)
        .sort_index()
    )
    return summary


# ----------------------------- Q2 -----------------------------
def analyze_q2(data: pd.DataFrame):
    records = []
    sorted_data = data.sort_values(["train_id", "date"]).copy()

    for train_id, group in sorted_data.groupby("train_id"):
        group = group.dropna(subset=["wheel_wear_mm", "mileage_km"])
        if len(group) < 2:
            continue

        start_wear = group["wheel_wear_mm"].iloc[0]
        end_wear = group["wheel_wear_mm"].iloc[-1]
        wear_delta = end_wear - start_wear
        cumulative_mileage = group["mileage_km"].iloc[1:].sum()

        if cumulative_mileage <= 0 or pd.isna(cumulative_mileage):
            wear_rate = np.nan
        else:
            wear_rate = (wear_delta / cumulative_mileage) * 1000.0

        records.append({
            "train_id": train_id,
            "line": group["line"].iloc[0],
            "start_wear_mm": round(start_wear, 3),
            "end_wear_mm": round(end_wear, 3),
            "wear_delta_mm": round(wear_delta, 3),
            "cum_mileage_km": round(cumulative_mileage, 1),
            "wear_per_1000km": round(wear_rate, 4) if pd.notna(wear_rate) else np.nan,
        })

    wear = pd.DataFrame(records)
    if wear.empty:
        return wear, pd.DataFrame(), sorted_data

    wear = wear.sort_values("wear_per_1000km", ascending=False)
    by_line = (
        wear.groupby("line")["wear_per_1000km"]
        .agg(["mean", "min", "max"])
        .round(4)
    )
    return wear, by_line, sorted_data


# ----------------------------- Q3 -----------------------------
def analyze_q3(data: pd.DataFrame, threshold: float):
    sensors = [col for col in SENSOR_COLUMNS if col in data.columns]
    sensor_data = data[sensors]
    standard_deviation = sensor_data.std().replace(0, np.nan)
    z_scores = (sensor_data - sensor_data.mean()) / standard_deviation

    results = {}
    for sensor in sensors:
        mask = z_scores[sensor].abs() > threshold
        cols = ["date", "train_id", "line", sensor]
        outliers = data.loc[mask, cols].copy()
        outliers["z_score"] = z_scores.loc[mask, sensor].round(2)
        results[sensor] = outliers.sort_values(sensor, ascending=False)

    multi_mask = (z_scores.abs() > threshold).sum(axis=1) >= 2
    results["multi_sensor"] = data.loc[multi_mask].copy()
    return results


# ----------------------------- Q4 -----------------------------
def analyze_q4(data: pd.DataFrame):
    corr = data[NUMERIC_COLUMNS].corr(method="pearson").round(4)
    regression_results = []

    predictor_cols = ["line", "mileage_km", "wheel_wear_mm", "motor_current_a"]
    target_cols = ["vibration_mm_s", "brake_temp_c"]

    for target in target_cols:
        model_data = data[predictor_cols + [target]].dropna().copy()
        if len(model_data) < 2:
            continue

        X_df = pd.get_dummies(
            model_data[predictor_cols],
            columns=["line"],
            drop_first=True,
            dtype=float,
        ).astype(float)

        X = np.column_stack([np.ones(len(X_df)), X_df.to_numpy()])
        y = model_data[target].to_numpy(dtype=float)

        coefficients, residuals, rank, singular_values = np.linalg.lstsq(
            X, y, rcond=None
        )
        predictions = X @ coefficients
        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rmse = np.sqrt(np.mean((y - predictions) ** 2))

        regression_results.append({
            "Target": target,
            "Records": len(y),
            "R_squared": round(r_squared, 4),
            "RMSE": round(rmse, 4),
            "Model_Rank": int(rank),
        })

    return corr, pd.DataFrame(regression_results)


# ----------------------------- Sidebar and data -----------------------------
with st.sidebar:
    st.header("Dashboard controls")
    st.write("Select an analysis section from the navigation menu below.")

df, source_name = get_dataset()
st.sidebar.success(f"Loaded: {source_name}")

with st.expander("Dataset overview", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Unique trains", f"{df['train_id'].nunique():,}")
    c3.metric("Railway lines", f"{df['line'].nunique():,}")
    c4.metric("Date range", f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")
    st.dataframe(df.head(10), use_container_width=True)
    st.download_button(
        "Download cleaned dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_fleet_sensors.csv",
        mime="text/csv",
    )

section = st.sidebar.radio(
    "Choose analysis",
    [
        "Overview",
        "Q1 – Line comparison",
        "Q2 – Wheel wear",
        "Q3 – Anomaly detection",
        "Q4 – Correlation & regression",
        "Explore data",
    ],
)

# ----------------------------- Overview -----------------------------
if section == "Overview":
    st.subheader("Fleet performance overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Records analysed", f"{len(df):,}")
    col2.metric("Trains monitored", f"{df['train_id'].nunique():,}")
    col3.metric("Railway lines", f"{df['line'].nunique():,}")

    st.markdown(
        """
        This dashboard implements the four analyses from the supplied Jupyter Notebook.

        - **Q1:** Compares operational load and sensor readings across railway lines.
        - **Q2:** Estimates wheel wear progression and wear rate per 1,000 km for each train.
        - **Q3:** Flags unusual sensor readings using absolute Z-scores.
        - **Q4:** Examines Pearson correlations and fits multiple linear regression models
          for vibration and brake temperature.

        Use the navigation menu on the left to open an analysis.
        """
    )
    st.subheader("Records by railway line")
    counts = df.groupby("line").size().sort_values(ascending=False)
    st.bar_chart(counts)

# ----------------------------- Q1 -----------------------------
elif section == "Q1 – Line comparison":
    st.subheader("Q1: Operational load and sensor metrics by railway line")
    summary = analyze_q1(df)
    st.dataframe(summary, use_container_width=True)
    st.download_button(
        "Download Q1 line summary",
        summary.to_csv().encode("utf-8"),
        "q1_line_summary.csv",
        "text/csv",
    )

    plot_metrics = [
        ("vibration_mm_s", "Vibration (mm/s) by line"),
        ("brake_temp_c", "Brake temperature (°C) by line"),
        ("motor_current_a", "Motor current (A) by line"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (metric, title) in zip(axes, plot_metrics):
        plot_data = df[["line", metric]].dropna()
        sns.boxplot(
            data=plot_data,
            x="line",
            y=metric,
            order=summary.index.tolist(),
            ax=ax,
            color="lightsteelblue",
            showfliers=True,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Railway line")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------- Q2 -----------------------------
elif section == "Q2 – Wheel wear":
    st.subheader("Q2: Wheel wear progression and wear rate")
    wear, by_line, sorted_data = analyze_q2(df)
    if wear.empty:
        st.warning("There are insufficient valid wheel-wear records to calculate wear rates.")
    else:
        st.markdown("**Five trains with the highest calculated wheel-wear rates**")
        st.dataframe(wear.head(5), use_container_width=True)
        st.markdown("**Average, minimum and maximum wear rate by line (mm per 1,000 km)**")
        st.dataframe(by_line, use_container_width=True)
        st.download_button(
            "Download Q2 train wear results",
            wear.to_csv(index=False).encode("utf-8"),
            "q2_wheel_wear_by_train.csv",
            "text/csv",
        )
        top_ids = wear.head(5)["train_id"].tolist()
        trend = sorted_data[sorted_data["train_id"].isin(top_ids)].dropna(
            subset=["date", "wheel_wear_mm"]
        )
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.lineplot(data=trend, x="date", y="wheel_wear_mm", hue="train_id", ax=ax)
        ax.set_title("Wheel wear progression – five highest wear-rate trains")
        ax.set_ylabel("Wheel wear (mm)")
        ax.set_xlabel("Date")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ----------------------------- Q3 -----------------------------
elif section == "Q3 – Anomaly detection":
    st.subheader("Q3: Telemetry anomaly detection")
    threshold = st.slider("Absolute Z-score threshold", 1.0, 5.0, 3.0, 0.1)
    anomalies = analyze_q3(df, threshold)

    metric_cols = st.columns(4)
    for col, sensor in zip(metric_cols[:3], SENSOR_COLUMNS):
        col.metric(f"{sensor} anomalies", f"{len(anomalies[sensor]):,}")
    metric_cols[3].metric(
        "Multi-sensor anomalies", f"{len(anomalies['multi_sensor']):,}"
    )

    for sensor in SENSOR_COLUMNS:
        with st.expander(f"{sensor}: {len(anomalies[sensor]):,} flagged records", expanded=True):
            if anomalies[sensor].empty:
                st.write("No anomalies detected at this threshold.")
            else:
                st.dataframe(anomalies[sensor], use_container_width=True)
                st.download_button(
                    f"Download {sensor} anomalies",
                    anomalies[sensor].to_csv(index=False).encode("utf-8"),
                    f"q3_{sensor}_anomalies.csv",
                    "text/csv",
                    key=f"download_{sensor}",
                )

    st.markdown("**Records with simultaneous anomalies in at least two sensors**")
    multi = anomalies["multi_sensor"]
    if multi.empty:
        st.write("No simultaneous multi-sensor anomalies detected.")
    else:
        st.dataframe(multi, use_container_width=True)
        st.download_button(
            "Download multi-sensor anomalies",
            multi.to_csv(index=False).encode("utf-8"),
            "q3_multi_sensor_anomalies.csv",
            "text/csv",
        )

# ----------------------------- Q4 -----------------------------
elif section == "Q4 – Correlation & regression":
    st.subheader("Q4: Pearson correlations and multiple linear regression")
    corr, regression = analyze_q4(df)
    st.markdown("**Pearson correlation matrix**")
    st.dataframe(corr, use_container_width=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1,
        center=0, fmt=".3f", linewidths=0.5, square=True, ax=ax,
    )
    ax.set_title("Sensor, wheel wear and mileage correlation matrix")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Multiple linear regression model summary**")
    if regression.empty:
        st.warning("Insufficient valid records to fit the regression models.")
    else:
        st.dataframe(regression, use_container_width=True)
        st.download_button(
            "Download regression summary",
            regression.to_csv(index=False).encode("utf-8"),
            "q4_regression_summary.csv",
            "text/csv",
        )

# ----------------------------- Explore data -----------------------------
elif section == "Explore data":
    st.subheader("Explore fleet sensor records")
    line_options = ["All"] + sorted(df["line"].dropna().unique().tolist())
    selected_line = st.selectbox("Filter by railway line", line_options)
    train_options = ["All"] + sorted(df["train_id"].dropna().unique().tolist())
    selected_train = st.selectbox("Filter by train", train_options)

    filtered = df.copy()
    if selected_line != "All":
        filtered = filtered[filtered["line"] == selected_line]
    if selected_train != "All":
        filtered = filtered[filtered["train_id"] == selected_train]

    st.write(f"Showing **{len(filtered):,}** records")
    st.dataframe(filtered, use_container_width=True, height=500)
    st.download_button(
        "Download filtered records",
        filtered.to_csv(index=False).encode("utf-8"),
        "filtered_fleet_sensor_records.csv",
        "text/csv",
    )

st.divider()
st.caption("Railway Fleet Sensor Analytics | Built with Streamlit, Pandas, NumPy, Matplotlib and Seaborn")
