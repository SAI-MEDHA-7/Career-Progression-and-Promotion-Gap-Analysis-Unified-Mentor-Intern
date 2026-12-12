import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.cluster import KMeans

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Career Progression & Retention Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("Career Progression and Promotion Gap Analysis")
st.subheader("Retention Optimization | Palo Alto Networks Case Study")
st.caption(
    "Interactive workforce career analytics based on the supplied HR dataset. "
    "This is a case-study dataset, not verified Palo Alto Networks employee data."
)

# ---------------------------------------------------------
# DATA LOADING AND ANALYSIS
# ---------------------------------------------------------
DATA_FILE = "Palo Alto Networks.csv"

@st.cache_data
def load_and_prepare_data(file_path):
    data = pd.read_csv(file_path)
    data = data.drop_duplicates().copy()

    required_columns = [
        "Age", "Attrition", "Department", "JobRole", "JobLevel",
        "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "YearsWithCurrManager",
        "TrainingTimesLastYear", "JobSatisfaction",
        "EnvironmentSatisfaction"
    ]

    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Feature engineering - following the notebook methodology
    tenure = data["YearsAtCompany"].replace(0, np.nan)

    data["Promotion_Gap_Ratio"] = (
        data["YearsSinceLastPromotion"] / tenure
    ).fillna(0)

    data["Role_Stagnation_Index"] = (
        data["YearsInCurrentRole"] / tenure
    ).fillna(0)

    data["Training_Intensity_Score"] = (
        data["TrainingTimesLastYear"] / tenure
    ).fillna(0)

    data["Manager_Stability_Indicator"] = (
        data["YearsWithCurrManager"] / tenure
    ).fillna(0)

    def career_stage(years):
        if years <= 2:
            return "Early Career"
        elif years <= 7:
            return "Mid Career"
        return "Late Career"

    data["Career_Stage"] = data["YearsAtCompany"].apply(career_stage)

    data["Training_Need_Indicator"] = np.where(
        data["TrainingTimesLastYear"] <= 1,
        "High Training Need",
        "Regular Training"
    )

    # Outlier capping consistent with the analysis notebook
    outlier_columns = [
        "TotalWorkingYears",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager"
    ]

    for col in outlier_columns:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        data[col] = data[col].clip(lower, upper)

    # K-Means preprocessing - same feature set as notebook
    numerical_features = [
        "Age", "JobLevel", "TotalWorkingYears", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion",
        "YearsWithCurrManager", "TrainingTimesLastYear",
        "Promotion_Gap_Ratio", "Role_Stagnation_Index",
        "Training_Intensity_Score", "Manager_Stability_Indicator"
    ]

    categorical_features = ["Department", "JobRole", "Career_Stage"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", StandardScaler(), numerical_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ],
        sparse_threshold=0
    )

    features = data[numerical_features + categorical_features]
    transformed = preprocessor.fit_transform(features)

    # Four clusters as selected in the notebook
    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    data["Career_Cluster"] = model.fit_predict(transformed)

    # Cluster names based on the profile interpretation from the notebook.
    # Cluster numbering is model-specific and should be revalidated if the model changes.
    cluster_names = {
        0: "Senior Established Contributors",
        1: "Early-Career Entrants",
        2: "Promotion-Stagnation Profile",
        3: "Developing Career Professionals"
    }
    data["Career_Cluster_Name"] = data["Career_Cluster"].map(cluster_names)

    # Promotion gap categories: proposed project thresholds
    def promotion_risk(years):
        if years <= 2:
            return "Low"
        elif years <= 5:
            return "Medium"
        return "High"

    data["Promotion_Gap_Score"] = data["YearsSinceLastPromotion"].apply(
        promotion_risk
    )

    # Stagnation indicator
    data["Stagnation_Flag"] = (
        (data["YearsSinceLastPromotion"] >= 3) &
        (data["YearsInCurrentRole"] >= 3)
    ).astype(int)

    data["Satisfaction_Score"] = (
        data["JobSatisfaction"] + data["EnvironmentSatisfaction"]
    ) / 2

    # Retention opportunity index: proposed heuristic, not a prediction probability
    components = pd.DataFrame(index=data.index)
    components["Promotion_Gap_Ratio"] = data["Promotion_Gap_Ratio"]
    components["Role_Stagnation_Index"] = data["Role_Stagnation_Index"]
    components["Training_Need"] = 1 - data["Training_Intensity_Score"]
    components["Manager_Instability"] = 1 - data["Manager_Stability_Indicator"]

    scaler = MinMaxScaler()
    normalized = pd.DataFrame(
        scaler.fit_transform(components),
        columns=components.columns,
        index=data.index
    )

    data["Retention_Opportunity_Index"] = (
        normalized["Promotion_Gap_Ratio"] * 30
        + normalized["Role_Stagnation_Index"] * 30
        + normalized["Training_Need"] * 20
        + normalized["Manager_Instability"] * 20
    )

    def retention_category(score):
        if score >= 70:
            return "High Opportunity"
        elif score >= 40:
            return "Medium Opportunity"
        return "Low Opportunity"

    data["Retention_Category"] = data[
        "Retention_Opportunity_Index"
    ].apply(retention_category)

    return data


# ---------------------------------------------------------
# LOAD DATA OR SHOW SETUP HELP
# ---------------------------------------------------------
if not Path(DATA_FILE).exists():
    st.error(f"Dataset not found: {DATA_FILE}")
    st.info(
        "Place the original CSV file named 'Palo Alto Networks.csv' "
        "in the same folder as app.py, then restart the app."
    )
    st.stop()

try:
    df = load_and_prepare_data(DATA_FILE)
except Exception as error:
    st.error(f"Could not load or process the dataset: {error}")
    st.stop()

# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------
st.sidebar.title("Dashboard Filters")

filtered = df.copy()

departments = sorted(filtered["Department"].dropna().unique().tolist())
selected_departments = st.sidebar.multiselect(
    "Department",
    departments,
    default=departments
)
filtered = filtered[filtered["Department"].isin(selected_departments)]

roles = sorted(filtered["JobRole"].dropna().unique().tolist())
selected_roles = st.sidebar.multiselect(
    "Job Role",
    roles,
    default=roles
)
filtered = filtered[filtered["JobRole"].isin(selected_roles)]

stages = ["Early Career", "Mid Career", "Late Career"]
selected_stages = st.sidebar.multiselect(
    "Career Stage",
    stages,
    default=stages
)
filtered = filtered[filtered["Career_Stage"].isin(selected_stages)]

max_promotion_gap = int(
    max(1, filtered["YearsSinceLastPromotion"].max())
) if not filtered.empty else 1

promotion_threshold = st.sidebar.slider(
    "Minimum years since last promotion",
    min_value=0,
    max_value=max_promotion_gap,
    value=0
)
filtered = filtered[
    filtered["YearsSinceLastPromotion"] >= promotion_threshold
]

if filtered.empty:
    st.warning("No employees match the selected filters. Adjust the sidebar filters.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption(f"Employees in current view: {len(filtered):,}")
st.sidebar.caption(f"Total dataset records: {len(df):,}")

# ---------------------------------------------------------
# TOP-LEVEL KPIs
# ---------------------------------------------------------
high_gap_count = (filtered["Promotion_Gap_Score"] == "High").sum()

intervention = filtered[
    (filtered["Attrition"] == 0) &
    (filtered["Stagnation_Flag"] == 1) &
    (filtered["Retention_Category"].isin(
        ["Medium Opportunity", "High Opportunity"]
    ))
]

avg_tenure = filtered["YearsAtCompany"].mean()
avg_index = filtered["Retention_Opportunity_Index"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Employees", f"{len(filtered):,}")
k2.metric("High promotion gap", f"{high_gap_count:,}")
k3.metric("Intervention opportunities", f"{len(intervention):,}")
k4.metric("Average tenure", f"{avg_tenure:.1f} years")
k5.metric("Average opportunity index", f"{avg_index:.1f}/100")

st.markdown("---")

# ---------------------------------------------------------
# DASHBOARD NAVIGATION
# ---------------------------------------------------------
page = st.sidebar.radio(
    "Dashboard Module",
    [
        "Overview",
        "Career Path Clustering",
        "Promotion Gap Monitor",
        "Retention Opportunity Panel",
        "Managerial Insights",
        "Employee Explorer"
    ]
)

# ---------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    st.header("Workforce Career Progression Overview")

    col1, col2 = st.columns(2)

    with col1:
        cluster_counts = (
            filtered["Career_Cluster_Name"]
            .value_counts()
            .rename_axis("Career Cluster")
            .reset_index(name="Employees")
        )
        fig = px.bar(
            cluster_counts,
            x="Career Cluster",
            y="Employees",
            text="Employees",
            title="Employee Distribution by Career Cluster"
        )
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        risk_order = ["Low", "Medium", "High"]
        risk_counts = (
            filtered["Promotion_Gap_Score"]
            .value_counts()
            .reindex(risk_order, fill_value=0)
            .rename_axis("Promotion Gap Score")
            .reset_index(name="Employees")
        )
        fig = px.bar(
            risk_counts,
            x="Promotion Gap Score",
            y="Employees",
            text="Employees",
            category_orders={"Promotion Gap Score": risk_order},
            title="Promotion Gap Risk Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    dept_summary = filtered.groupby("Department", as_index=False).agg(
        Average_Promotion_Gap=("YearsSinceLastPromotion", "mean"),
        Average_Role_Tenure=("YearsInCurrentRole", "mean"),
        Employee_Count=("Department", "size")
    ).round(2)

    fig = px.bar(
        dept_summary,
        x="Department",
        y="Average_Promotion_Gap",
        text="Average_Promotion_Gap",
        title="Average Years Since Last Promotion by Department"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(dept_summary, use_container_width=True)

# ---------------------------------------------------------
# 2. CAREER PATH CLUSTERING
# ---------------------------------------------------------
elif page == "Career Path Clustering":
    st.header("Career Path Clustering Dashboard")

    cluster_summary = filtered.groupby(
        ["Career_Cluster", "Career_Cluster_Name"],
        as_index=False
    ).agg(
        Employees=("Career_Cluster", "size"),
        Average_Age=("Age", "mean"),
        Average_Job_Level=("JobLevel", "mean"),
        Average_Tenure=("YearsAtCompany", "mean"),
        Average_Role_Tenure=("YearsInCurrentRole", "mean"),
        Average_Promotion_Gap=("YearsSinceLastPromotion", "mean"),
        Average_Training=("TrainingTimesLastYear", "mean"),
        Average_Manager_Tenure=("YearsWithCurrManager", "mean")
    ).round(2)

    st.subheader("Career Cluster Profile")
    st.dataframe(cluster_summary, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            filtered,
            x="YearsAtCompany",
            y="YearsSinceLastPromotion",
            color="Career_Cluster_Name",
            hover_data=["Department", "JobRole", "JobLevel"],
            title="Company Tenure vs Promotion Gap"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            filtered,
            x="Career_Cluster_Name",
            y="Role_Stagnation_Index",
            title="Role Stagnation by Career Cluster"
        )
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    cluster_counts = filtered["Career_Cluster_Name"].value_counts().reset_index()
    cluster_counts.columns = ["Career Cluster", "Employees"]
    fig = px.pie(
        cluster_counts,
        names="Career Cluster",
        values="Employees",
        title="Career Cluster Composition"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# 3. PROMOTION GAP MONITOR
# ---------------------------------------------------------
elif page == "Promotion Gap Monitor":
    st.header("Promotion Gap Monitor")

    risk_order = ["Low", "Medium", "High"]
    risk_counts = (
        filtered["Promotion_Gap_Score"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
        .rename_axis("Promotion Gap Risk")
        .reset_index(name="Employees")
    )

    fig = px.bar(
        risk_counts,
        x="Promotion Gap Risk",
        y="Employees",
        color="Promotion Gap Risk",
        text="Employees",
        category_orders={"Promotion Gap Risk": risk_order},
        title="Employees by Promotion Gap Risk"
    )
    st.plotly_chart(fig, use_container_width=True)

    role_gap = filtered.groupby("JobRole", as_index=False).agg(
        Average_Promotion_Gap=("YearsSinceLastPromotion", "mean"),
        Average_Role_Tenure=("YearsInCurrentRole", "mean"),
        Employees=("JobRole", "size")
    ).sort_values("Average_Promotion_Gap", ascending=False).round(2)

    st.subheader("Role-wise Promotion Gap")
    st.dataframe(role_gap, use_container_width=True)

    high_gap = filtered[
        filtered["Promotion_Gap_Score"] == "High"
    ].sort_values("YearsSinceLastPromotion", ascending=False)

    st.subheader("Employees with High Promotion Gaps")
    display_columns = [
        "Department", "JobRole", "JobLevel", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion",
        "Career_Cluster_Name", "Promotion_Gap_Score"
    ]
    st.dataframe(high_gap[display_columns], use_container_width=True)

# ---------------------------------------------------------
# 4. RETENTION OPPORTUNITY PANEL
# ---------------------------------------------------------
elif page == "Retention Opportunity Panel":
    st.header("Retention Opportunity Panel")
    st.warning(
        "The Retention Opportunity Index is a rule-based career-intervention "
        "screening score. It is not a probability of attrition or a validated "
        "prediction of whether an employee will stay or leave."
    )

    col1, col2 = st.columns(2)

    with col1:
        category_counts = (
            filtered["Retention_Category"]
            .value_counts()
            .rename_axis("Opportunity Category")
            .reset_index(name="Employees")
        )
        fig = px.bar(
            category_counts,
            x="Opportunity Category",
            y="Employees",
            text="Employees",
            title="Retention Opportunity Categories"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            filtered,
            x="Retention_Opportunity_Index",
            nbins=20,
            title="Retention Opportunity Index Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    intervention_filtered = filtered[
        (filtered["Attrition"] == 0) &
        (filtered["Stagnation_Flag"] == 1) &
        (filtered["Retention_Category"].isin(
            ["Medium Opportunity", "High Opportunity"]
        ))
    ].sort_values("Retention_Opportunity_Index", ascending=False)

    st.subheader("Employees Flagged for Career Intervention")
    intervention_columns = [
        "Department", "JobRole", "JobLevel", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion",
        "TrainingTimesLastYear", "YearsWithCurrManager",
        "Retention_Opportunity_Index", "Retention_Category"
    ]
    st.dataframe(
        intervention_filtered[intervention_columns],
        use_container_width=True
    )

    st.subheader("Suggested Intervention Themes")
    st.markdown(
        """
        - **Promotion review:** Review role expectations, performance evidence and internal opportunities.
        - **Skill development:** Identify role-relevant training and development plans.
        - **Career mobility:** Consider mentoring, job rotation or internal mobility discussions.
        - **Manager conversation:** Discuss career goals and identify development barriers.
        """
    )

    csv_bytes = intervention_filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download intervention employee list",
        data=csv_bytes,
        file_name="Retention_Intervention_Employees.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------
# 5. MANAGERIAL INSIGHTS
# ---------------------------------------------------------
elif page == "Managerial Insights":
    st.header("Managerial Insight Dashboard")

    manager_summary = filtered.groupby(
        "Department", as_index=False
    ).agg(
        Average_Manager_Tenure=("YearsWithCurrManager", "mean"),
        Average_Company_Tenure=("YearsAtCompany", "mean"),
        Average_Promotion_Gap=("YearsSinceLastPromotion", "mean"),
        Average_Manager_Stability=("Manager_Stability_Indicator", "mean"),
        Employees=("Department", "size")
    ).round(2)

    st.subheader("Department-level Managerial Summary")
    st.dataframe(manager_summary, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            manager_summary,
            x="Average_Manager_Tenure",
            y="Average_Promotion_Gap",
            size="Employees",
            color="Department",
            hover_name="Department",
            title="Manager Tenure vs Promotion Gap",
            labels={
                "Average_Manager_Tenure": "Average years with current manager",
                "Average_Promotion_Gap": "Average years since last promotion"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            manager_summary,
            x="Department",
            y="Average_Manager_Stability",
            title="Manager Stability Indicator by Department"
        )
        st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        filtered,
        x="YearsWithCurrManager",
        y="YearsSinceLastPromotion",
        color="Department",
        hover_data=["JobRole", "JobLevel"],
        title="Employee-level Manager Tenure vs Promotion Gap"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# 6. EMPLOYEE EXPLORER
# ---------------------------------------------------------
elif page == "Employee Explorer":
    st.header("Employee Career Record Explorer")
    st.caption(
        "The supplied dataset does not include employee names or unique employee IDs. "
        "Records are displayed using the available fields only."
    )

    search_text = st.text_input(
        "Search by department, job role or career cluster"
    )

    explorer = filtered.copy()

    if search_text:
        mask = (
            explorer["Department"].astype(str).str.contains(
                search_text, case=False, na=False
            )
            | explorer["JobRole"].astype(str).str.contains(
                search_text, case=False, na=False
            )
            | explorer["Career_Cluster_Name"].astype(str).str.contains(
                search_text, case=False, na=False
            )
        )
        explorer = explorer[mask]

    display_columns = [
        "Department", "JobRole", "Age", "JobLevel",
        "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "YearsWithCurrManager",
        "Career_Cluster_Name", "Promotion_Gap_Score",
        "Retention_Opportunity_Index", "Retention_Category"
    ]

    st.dataframe(
        explorer[display_columns],
        use_container_width=True,
        height=550
    )

    st.download_button(
        "Download filtered employee records",
        data=explorer.to_csv(index=False).encode("utf-8"),
        file_name="Filtered_Career_Progression_Records.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.caption(
    "Career progression analytics case study. Cluster labels, promotion-gap "
    "thresholds and retention opportunity weights are analytical assumptions "
    "that should be reviewed before operational use."
)
