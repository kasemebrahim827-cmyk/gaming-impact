
import streamlit as st
import pandas as pd
import plotly.express as px

# ==================================================
# 1. PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Gaming Impact | Data Insights",
    layout="wide"
)

# ==================================================
# 2. LOAD DATA
# ==================================================
@st.cache_data
def load_data():
    return pd.read_csv("data/data-featured.csv")

df = load_data()

# ==================================================
# 3. SIDEBAR FILTERS
# ==================================================
st.sidebar.header("Filters")

genders = st.sidebar.multiselect(
    "Gender",
    options=sorted(df["gender"].dropna().unique()),
    default=sorted(df["gender"].dropna().unique())
)

platforms = st.sidebar.multiselect(
    "Platform",
    options=sorted(df["platform"].dropna().unique()),
    default=sorted(df["platform"].dropna().unique())
)

filtered_df = df[
    df["gender"].isin(genders) &
    df["platform"].isin(platforms)
]

# ==================================================
# 4. HEADER
# ==================================================
st.title("Data Insights")
st.caption("Explore gaming behavior and academic performance")

# ==================================================
# 5. KPI SECTION
# ==================================================
if not filtered_df.empty:

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Avg. Gaming Hours",
        f"{filtered_df['daily_gaming_hours'].mean():.2f}"
    )

    col3.metric(
        "Avg. CGPA",
        f"{filtered_df['cgpa'].mean():.2f}"
    )

    col4.metric(
        "Platforms",
        filtered_df["platform"].nunique()
    )

else:
    st.warning("No data available for the selected filters.")

st.divider()

# ==================================================
# 6. DISTRIBUTION CHARTS
# ==================================================
if not filtered_df.empty:

    st.subheader("Gaming & Academic Overview")

    col1, col2 = st.columns(2)

    # ----------------------------------------------
    # Daily Gaming Hours
    # ----------------------------------------------
    with col1:

        st.markdown("#### Daily Gaming Hours")

        gaming_bins = pd.cut(
            filtered_df["daily_gaming_hours"],
            bins=range(0, 10),
            right=False
        )

        gaming_counts = (
            gaming_bins
            .value_counts()
            .sort_index()
        )

        gaming_chart = pd.DataFrame({
            "Gaming Hours": gaming_counts.index.astype(str),
            "Students": gaming_counts.values
        })

        fig_gaming = px.bar(
            gaming_chart,
            x="Gaming Hours",
            y="Students",
            title="Daily Gaming Hours Distribution",
            labels={
                "Gaming Hours": "Gaming Hours per Day",
                "Students": "Number of Students"
            }
        )

        fig_gaming.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig_gaming,
            width="stretch"
        )

    # ----------------------------------------------
    # CGPA Distribution
    # ----------------------------------------------
    with col2:

        st.markdown("#### CGPA Distribution")

        cgpa_bins = pd.cut(
            filtered_df["cgpa"],
            bins=10
        )

        cgpa_counts = (
            cgpa_bins
            .value_counts()
            .sort_index()
        )

        cgpa_chart = pd.DataFrame({
            "CGPA Range": cgpa_counts.index.astype(str),
            "Students": cgpa_counts.values
        })

        fig_cgpa = px.bar(
            cgpa_chart,
            x="CGPA Range",
            y="Students",
            title="CGPA Distribution",
            labels={
                "CGPA Range": "CGPA Range",
                "Students": "Number of Students"
            }
        )

        fig_cgpa.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig_cgpa,
            width="stretch"
        )

    st.divider()

    col1, col2 = st.columns(2)

    # ----------------------------------------------
    # Platform Distribution
    # ----------------------------------------------
    with col1:

        st.markdown("#### Gaming Platforms")

        platform_counts = (
            filtered_df["platform"]
            .value_counts()
            .reset_index()
        )

        platform_counts.columns = [
            "Platform",
            "Students"
        ]

        fig_platform = px.bar(
            platform_counts,
            x="Platform",
            y="Students",
            color="Platform",
            title="Gaming Platform Distribution"
        )

        fig_platform.update_layout(
            template="plotly_white",
            height=400,
            showlegend=False
        )

        st.plotly_chart(
            fig_platform,
            width="stretch"
        )

    # ----------------------------------------------
    # Gender Distribution
    # ----------------------------------------------
    with col2:

        st.markdown("#### Gender Distribution")

        gender_counts = (
            filtered_df["gender"]
            .value_counts()
            .reset_index()
        )

        gender_counts.columns = [
            "Gender",
            "Students"
        ]

        fig_gender = px.pie(
            gender_counts,
            names="Gender",
            values="Students",
            title="Gender Distribution",
            hole=0.4
        )

        fig_gender.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig_gender,
            width="stretch"
        )

    st.divider()

    # ==================================================
    # 7. CORRELATION & SCATTER ANALYSIS
    # ==================================================
    st.subheader("Gaming Hours vs Academic Performance")

    col1, col2 = st.columns([1, 2])

    # ----------------------------------------------
    # Correlation Analysis
    # ----------------------------------------------
    with col1:

        st.markdown("#### Correlation Analysis")

        correlation = filtered_df[
            ["daily_gaming_hours", "cgpa"]
        ].corr().iloc[0, 1]

        st.metric(
            "Pearson Correlation",
            f"{correlation:.3f}"
        )

        if correlation > 0.7:
            st.success("Strong positive relationship")

        elif correlation > 0.3:
            st.info("Moderate positive relationship")

        elif correlation > 0:
            st.info("Weak positive relationship")

        elif correlation < -0.7:
            st.warning("Strong negative relationship")

        elif correlation < -0.3:
            st.info("Moderate negative relationship")

        elif correlation < 0:
            st.info("Weak negative relationship")

        else:
            st.info("No linear relationship detected")

        st.caption("Correlation does not imply causation.")

    # ----------------------------------------------
    # Interactive Scatter Plot + Trendline
    # ----------------------------------------------
    with col2:

        st.markdown("#### Interactive Scatter Plot")

        scatter_df = filtered_df.dropna(
            subset=[
                "daily_gaming_hours",
                "cgpa",
                "gender"
            ]
        )

        fig_scatter = px.scatter(
            scatter_df,
            x="daily_gaming_hours",
            y="cgpa",
            color="gender",
            trendline="ols",
            hover_data=[
                "age",
                "platform",
                "most_played_game_type"
            ],
            title="Gaming Hours vs CGPA",
            labels={
                "daily_gaming_hours": "Daily Gaming Hours",
                "cgpa": "CGPA",
                "gender": "Gender"
            }
        )

        fig_scatter.update_layout(
            template="plotly_white",
            height=500,
            legend_title="Gender"
        )

        fig_scatter.update_traces(
            marker=dict(
                size=9,
                opacity=0.7
            )
        )

        st.plotly_chart(
            fig_scatter,
            width="stretch"
        )

    st.divider()

    # ==================================================
    # 8. DATA PREVIEW
    # ==================================================
    st.subheader("Filtered Dataset")

    st.dataframe(
        filtered_df,
        width="stretch"
    )

else:

    st.info("Adjust the filters to display the data.")
