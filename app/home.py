import streamlit as st

st.set_page_config(
    page_title="Gaming Impact AI",

    layout="wide"
)

# Header
st.title("Gaming Impact AI")
st.caption("Machine Learning Insights into Gaming Behavior & Academic Performance")

st.divider()

# KPIs
col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset Size", "609", "Valid records")
col2.metric("Avg. Gaming Hours", "3.74", "Hours / day")
col3.metric("Avg. CGPA", "3.18")
col4.metric("Features", "Cleaned Dataset")

st.divider()

# Main sections
left, right = st.columns([2, 1])

with left:
    st.subheader("Project Overview")

    st.markdown("""
    This project investigates the relationship between:

    - Gaming habits and academic performance.
    - Daily gaming duration and student lifestyle.
    - Gaming behavior and stress relief.
    """)

    st.info(
        "This dashboard uses Machine Learning "
        "to explore patterns and predict academic outcomes."
    )

with right:
    st.subheader("Project Objectives")

    st.markdown("""
    -  Exploratory Data Analysis
    - Machine Learning Prediction
    - Academic Performance Analysis
    - Gaming Behavior Insights
    """)

st.divider()

st.subheader("Explore the Project")

col1, col2 = st.columns(2)

with col1:
    st.markdown("###  Data Insights")
    st.write("Explore patterns and relationships in gaming data.")

with col2:
    st.markdown("###  Prediction")
    st.write("Predict academic performance using ML models.")