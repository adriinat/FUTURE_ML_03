import streamlit as st
import pandas as pd
import ast
import os
import plotly.express as px
import plotly.graph_objects as go


# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)

OUTPUT_DIR = "outputs"
PROCESSED_DIR = "data/processed"

job_files = {
    "Python Developer": "python_developer_final_ranking.csv",
    "Data Scientist": "data_scientist_final_ranking.csv",
    "HR Manager": "hr_manager_final_ranking.csv",
    "Graphic Designer": "graphic_designer_final_ranking.csv",
    "Chef": "chef_final_ranking.csv"
}

job_gap_files = {
    "Python Developer": "python_developer_skill_gap_report.csv",
    "Data Scientist": "data_scientist_skill_gap_report.csv",
    "HR Manager": "hr_manager_skill_gap_report.csv",
    "Graphic Designer": "graphic_designer_skill_gap_report.csv",
    "Chef": "chef_skill_gap_report.csv"
}

resume_file = os.path.join(
    PROCESSED_DIR,
    "resumes_with_extracted_skills.csv"
)


# ---------------------------------------------------------
# 2. SKILL CATEGORY MAPPING
# ---------------------------------------------------------
# These categories are used only to group the skills already
# extracted by the NLP pipeline. Unmapped skills are shown
# as "Other / Unclassified".
skill_categories = {
    "Programming": [
        "python", "java", "c", "c++", "c#", "javascript",
        "typescript", "r"
    ],
    "Data Analysis": [
        "sql", "nosql", "excel", "pandas", "numpy",
        "matplotlib", "seaborn", "power bi", "tableau"
    ],
    "Machine Learning": [
        "machine learning", "deep learning", "scikit-learn",
        "tensorflow", "pytorch", "xgboost", "random forest",
        "decision tree", "computer vision"
    ],
    "NLP": [
        "spacy", "nltk", "hugging face", "transformers",
        "natural language processing", "text classification"
    ],
    "Databases": [
        "mysql", "postgresql", "mongodb", "sqlite"
    ],
    "Cloud and DevOps": [
        "aws", "azure", "google cloud platform", "docker",
        "kubernetes"
    ],
    "Tools": [
        "git", "github", "linux", "jupyter",
        "visual studio code"
    ],
    "Web and Deployment": [
        "flask", "fastapi", "streamlit", "rest api",
        "model deployment"
    ],
    "Professional Skills": [
        "communication", "leadership", "customer service",
        "team management", "project management",
        "problem solving", "marketing", "recruitment",
        "human resources", "employee relations",
        "time management", "training and development",
        "inventory control", "loss prevention",
        "performance assessment", "benefits administration",
        "compensation", "mediation", "sharepoint",
        "organizational development", "compliance",
        "onboarding", "talent acquisition", "business analysis",
        "sales management", "team building", "conflict resolution",
        "inventory management", "technical support",
        "troubleshooting", "system administration",
        "network administration", "software installation",
        "food preparation", "food safety", "menu planning",
        "food service", "kitchen management", "cooking", "baking",
        "food production", "classroom management",
        "curriculum development", "lesson planning",
        "student assessment", "educational technology",
        "academic advising", "microbiology", "biology",
        "science education"
    ],
    "Design and Creative": [
        "graphic design", "textile engineering", "fashion design",
        "floral design", "instructional design", "interior design",
        "product design", "web design", "photoshop", "illustrator",
        "adobe illustrator", "adobe photoshop", "autocad", "cad",
        "pattern making", "garment construction", "3d modeling",
        "3d modelling", "virtual reality", "game development",
        "unity", "unreal engine", "video editing", "animation",
        "visual design", "typography", "color theory",
        "fashion illustration", "event decoration",
        "course development", "floral arrangement",
        "visual communication", "creative design"
    ]
}

skill_to_category = {
    skill: category
    for category, skills in skill_categories.items()
    for skill in skills
}


# ---------------------------------------------------------
# 3. HELPER FUNCTIONS
# ---------------------------------------------------------
def parse_list(value):
    """Convert a list saved as CSV text back into a Python list."""
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def check_required_files():
    """Stop with a helpful message if an expected input file is absent."""
    required_paths = [resume_file]

    for file_name in job_files.values():
        required_paths.append(os.path.join(OUTPUT_DIR, file_name))

    for file_name in job_gap_files.values():
        required_paths.append(os.path.join(OUTPUT_DIR, file_name))

    missing = [path for path in required_paths if not os.path.exists(path)]

    if missing:
        st.error("Some project data files could not be found:")
        for path in missing:
            st.write(f"- `{path}`")
        st.info(
            "Check that this Streamlit file is being run from the "
            "FUTURE_ML_03 project root and that the CSV files are in "
            "the expected folders."
        )
        st.stop()


@st.cache_data
def load_resumes():
    df = pd.read_csv(resume_file)

    if "extracted_skills" in df.columns:
        df["extracted_skills"] = df["extracted_skills"].apply(parse_list)

    df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
    return df


@st.cache_data
def load_ranking(file_name):
    df = pd.read_csv(os.path.join(OUTPUT_DIR, file_name))

    numeric_columns = [
        "Candidate_ID", "Rank", "Required_Coverage",
        "Preferred_Coverage", "Text_Similarity", "Combined_Score"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


@st.cache_data
def load_skill_gaps(file_name):
    df = pd.read_csv(os.path.join(OUTPUT_DIR, file_name))

    list_columns = [
        "Matched_Required",
        "Missing_Required",
        "Matched_Preferred",
        "Missing_Preferred"
    ]

    for column in list_columns:
        if column in df.columns:
            df[column] = df[column].apply(parse_list)

    df["Candidate_ID"] = pd.to_numeric(
        df["Candidate_ID"], errors="coerce"
    )
    return df


def make_donut_chart(labels, values, title):
    """Create a reusable Plotly donut chart."""
    chart_df = pd.DataFrame({
        "Label": labels,
        "Count": values
    })
    chart_df = chart_df[chart_df["Count"] > 0]

    if chart_df.empty:
        st.info("There is no data available for this chart.")
        return

    fig = px.pie(
        chart_df,
        names="Label",
        values="Count",
        hole=0.58,
        title=title
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )
    fig.update_layout(
        legend_title_text="",
        margin=dict(t=55, b=10, l=10, r=10),
        height=380
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# 4. LOAD PROJECT DATA
# ---------------------------------------------------------
st.title("📄 AI-Powered Resume Screening System")
st.write(
    "An intelligent candidate screening platform using "
    "NLP-based skill extraction, skill matching and TF-IDF similarity."
)

check_required_files()

selected_job = st.selectbox(
    "Select Job Role",
    list(job_files.keys())
)

ranking_df = load_ranking(job_files[selected_job])
gap_df = load_skill_gaps(job_gap_files[selected_job])
resume_df = load_resumes()

if ranking_df.empty:
    st.warning("No candidate ranking data is available for this job role.")
    st.stop()

top_candidate = ranking_df.iloc[0]


# ---------------------------------------------------------
# 5. OVERALL JOB DASHBOARD
# ---------------------------------------------------------
st.divider()
st.subheader("📌 Job Role Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Candidates", f"{len(ranking_df):,}")
col2.metric(
    "Top Candidate Score",
    f"{top_candidate['Combined_Score']:.2f}/100"
)
col3.metric(
    "Required Coverage",
    f"{top_candidate['Required_Coverage']:.2f}%"
)
col4.metric(
    "Text Similarity",
    f"{top_candidate['Text_Similarity']:.2f}%"
)


# ---------------------------------------------------------
# 6. TOP CANDIDATE SCORE BY JOB ROLE
# ---------------------------------------------------------
st.divider()
st.subheader("📈 Top Candidate Score by Job Role")

top_scores = []

for job_title, file_name in job_files.items():
    job_ranking = load_ranking(file_name)

    if not job_ranking.empty:
        top_scores.append({
            "Job Role": job_title,
            "Top Candidate Score": job_ranking.iloc[0]["Combined_Score"]
        })

top_scores_df = pd.DataFrame(top_scores)

if not top_scores_df.empty:
    fig = px.bar(
        top_scores_df,
        x="Job Role",
        y="Top Candidate Score",
        text="Top Candidate Score",
        title="Highest Combined Score for Each Job Role"
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(
        yaxis_title="Combined Score (out of 100)",
        xaxis_title="Job Role",
        yaxis_range=[
            0,
            max(100, float(top_scores_df["Top Candidate Score"].max()) * 1.15)
        ],
        height=430
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# 7. CANDIDATE RANKINGS
# ---------------------------------------------------------
st.divider()
st.subheader("🏆 Candidate Rankings")

ranking_columns = [
    "Rank", "Candidate_ID", "Category",
    "Required_Coverage", "Preferred_Coverage",
    "Text_Similarity", "Combined_Score"
]

available_columns = [
    column for column in ranking_columns
    if column in ranking_df.columns
]

st.dataframe(
    ranking_df[available_columns].head(20),
    use_container_width=True,
    hide_index=True
)


st.subheader("📊 Top 10 Candidate Scores")

top_10 = ranking_df.head(10).copy()

if not top_10.empty:
    # Treat candidate IDs as labels, not numerical values
    top_10["Candidate_ID"] = (
        top_10["Candidate_ID"]
        .astype("Int64")
        .astype(str)
    )

    fig = px.bar(
        top_10,
        x="Combined_Score",
        y="Candidate_ID",
        orientation="h",
        text="Combined_Score",
        title="Top 10 Candidates by Combined Score"
    )

    fig.update_layout(
        xaxis_title="Combined Score (out of 100)",
        yaxis_title="Candidate ID",
        xaxis_range=[0, 100],
        yaxis={"categoryorder": "total ascending"},
        height=500
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside",
        cliponaxis=False
    )

    st.plotly_chart(fig, use_container_width=True)


csv_data = ranking_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Candidate Rankings",
    data=csv_data,
    file_name=f"{selected_job.replace(' ', '_')}_ranking.csv",
    mime="text/csv"
)


# ---------------------------------------------------------
# 8. CANDIDATE SEARCH AND ANALYSIS
# ---------------------------------------------------------
st.divider()
st.subheader("🔎 Candidate Skill Gap Analysis")

candidate_id = st.number_input(
    "Enter Candidate ID",
    min_value=1,
    step=1,
    value=int(top_candidate["Candidate_ID"])
)

if st.button("Analyze Candidate", type="primary"):

    candidate_id = int(candidate_id)

    candidate_result = ranking_df[
        ranking_df["Candidate_ID"] == candidate_id
    ]

    gap_result = gap_df[
        gap_df["Candidate_ID"] == candidate_id
    ]

    resume_result = resume_df[
        resume_df["ID"] == candidate_id
    ]

    if (
        candidate_result.empty
        or gap_result.empty
        or resume_result.empty
    ):
        st.error(
            "Candidate ID not found in all required datasets for this job role."
        )

    else:
        candidate = candidate_result.iloc[0]
        gap = gap_result.iloc[0]
        resume = resume_result.iloc[0]

        matched_required = gap["Matched_Required"]
        missing_required = gap["Missing_Required"]
        matched_preferred = gap["Matched_Preferred"]
        missing_preferred = gap["Missing_Preferred"]
        extracted_skills = resume["extracted_skills"]

        st.success("Candidate found!")

        # -------------------------------------------------
        # 8A. CANDIDATE OVERVIEW
        # -------------------------------------------------
        st.subheader("👤 Candidate Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Candidate ID", str(candidate_id))
        col2.metric("Resume Category", candidate["Category"])
        col3.metric("Rank", f"#{int(candidate['Rank'])}")
        col4.metric(
            "Combined Score",
            f"{candidate['Combined_Score']:.2f}/100"
        )

        # -------------------------------------------------
        # 8B. SKILL GAP ANALYSIS
        # -------------------------------------------------
        st.subheader("✅ Skill Gap Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Matched Required Skills**")
            st.success(" • ".join(matched_required) or "None")

            st.write("**Missing Required Skills**")
            if missing_required:
                st.error(" • ".join(missing_required))
            else:
                st.success("No missing required skills.")

        with col2:
            st.write("**Matched Preferred Skills**")
            st.success(" • ".join(matched_preferred) or "None")

            st.write("**Missing Preferred Skills**")
            if missing_preferred:
                st.warning(" • ".join(missing_preferred))
            else:
                st.success("No missing preferred skills.")

        st.subheader("🧠 Extracted Resume Skills")
        st.write(", ".join(extracted_skills) or "No skills detected.")

        # -------------------------------------------------
        # 8C. CANDIDATE ANALYTICS
        # -------------------------------------------------
        st.divider()
        st.subheader("📊 Candidate Analytics Dashboard")

        # Score breakdown
        st.write("**1. Candidate Score Breakdown**")

        score_data = pd.DataFrame({
            "Metric": [
                "Required Coverage",
                "Preferred Coverage",
                "Text Similarity"
            ],
            "Score": [
                candidate["Required_Coverage"],
                candidate["Preferred_Coverage"],
                candidate["Text_Similarity"]
            ]
        })

        fig = px.bar(
            score_data,
            x="Score",
            y="Metric",
            orientation="h",
            text="Score",
            range_x=[0, 100],
            title="Candidate Matching Metrics"
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(height=330, xaxis_title="Score (%)")
        st.plotly_chart(fig, use_container_width=True)

        # Radar chart
        st.write("**2. Candidate Matching Radar Chart**")

        radar_categories = [
            "Required Coverage",
            "Preferred Coverage",
            "Text Similarity"
        ]
        radar_values = [
            float(candidate["Required_Coverage"]),
            float(candidate["Preferred_Coverage"]),
            float(candidate["Text_Similarity"])
        ]

        radar_categories_closed = radar_categories + [radar_categories[0]]
        radar_values_closed = radar_values + [radar_values[0]]

        radar_fig = go.Figure()
        radar_fig.add_trace(go.Scatterpolar(
            r=radar_values_closed,
            theta=radar_categories_closed,
            fill="toself",
            name="Candidate Scores",
            hovertemplate="%{theta}: %{r:.2f}%<extra></extra>"
        ))
        radar_fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    ticksuffix="%"
                )
            ),
            showlegend=False,
            height=440,
            margin=dict(t=40, b=40, l=60, r=60)
        )
        st.plotly_chart(radar_fig, use_container_width=True)

        # Required/preferred match counts
        st.write("**3. Required vs Preferred Skill Match**")

        skill_comparison = pd.DataFrame({
            "Skill Type": ["Required", "Preferred"],
            "Matched": [
                len(matched_required),
                len(matched_preferred)
            ],
            "Missing": [
                len(missing_required),
                len(missing_preferred)
            ]
        })

        fig = px.bar(
            skill_comparison,
            x="Skill Type",
            y=["Matched", "Missing"],
            barmode="stack",
            title="Matched and Missing Skills"
        )
        fig.update_layout(
            yaxis_title="Number of Skills",
            xaxis_title="",
            height=380
        )
        st.plotly_chart(fig, use_container_width=True)

        # Donut chart: matched vs missing
        st.write("**4. Required and Preferred Skill Match Donut**")

        total_matched = (
            len(matched_required) + len(matched_preferred)
        )
        total_missing = (
            len(missing_required) + len(missing_preferred)
        )

        donut_col1, donut_col2 = st.columns(2)

        with donut_col1:
            make_donut_chart(
                ["Matched Skills", "Missing Skills"],
                [total_matched, total_missing],
                "Overall Skill Match"
            )

        with donut_col2:
            make_donut_chart(
                ["Matched Required", "Missing Required",
                 "Matched Preferred", "Missing Preferred"],
                [
                    len(matched_required),
                    len(missing_required),
                    len(matched_preferred),
                    len(missing_preferred)
                ],
                "Required vs Preferred Skill Status"
            )

        # Skill category distribution donut
        st.write("**5. Candidate Skill Category Distribution**")

        skill_counts = {}

        for skill in extracted_skills:
            category = skill_to_category.get(
                str(skill).lower(),
                "Other / Unclassified"
            )
            skill_counts[category] = skill_counts.get(category, 0) + 1

        category_col1, category_col2 = st.columns([1.2, 1])

        with category_col1:
            if skill_counts:
                category_df = pd.DataFrame({
                    "Skill Category": list(skill_counts.keys()),
                    "Number of Skills": list(skill_counts.values())
                }).sort_values("Number of Skills", ascending=False)

                fig = px.bar(
                    category_df,
                    x="Number of Skills",
                    y="Skill Category",
                    orientation="h",
                    text="Number of Skills",
                    title="Skills by Category"
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed"),
                    height=420
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No extracted skills are available.")

        with category_col2:
            make_donut_chart(
                list(skill_counts.keys()),
                list(skill_counts.values()),
                "Skill Category Share"
            )

        

        st.write("**6. Candidate Score Compared with Other Candidates**")


        scores = pd.to_numeric(
            ranking_df["Combined_Score"],
            errors="coerce"
        ).dropna()

        selected_score = float(candidate["Combined_Score"])

        if not scores.empty:

            top10_average = float(
                scores.nlargest(10).mean()
            )

            overall_average = float(scores.mean())
            median_score = float(scores.median())
            highest_score = float(scores.max())

            zero_count = int((scores == 0).sum())
            low_score_count = int((scores < 10).sum())

            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

            metric_col1.metric(
                "Selected Candidate",
                f"{selected_score:.2f}/100"
            )

            metric_col2.metric(
                "Top 10 Average",
                f"{top10_average:.2f}/100"
            )

            metric_col3.metric(
                "Overall Average",
                f"{overall_average:.2f}/100"
            )

            metric_col4.metric(
                "Median Score",
                f"{median_score:.2f}/100"
            )

    
        st.write("**Score Distribution Diagnostics**")

        diag_col1, diag_col2, diag_col3 = st.columns(3)

        diag_col1.metric(
            "Candidates with Zero Score",
            f"{zero_count:,}"
        )

        diag_col2.metric(
            "Candidates Below 10",
            f"{low_score_count:,}"
        )

        diag_col3.metric(
            "Highest Score",
            f"{highest_score:.2f}/100"
        )

        if overall_average < 10:
            st.warning(
                "The average candidate score is low. "
                "This may indicate limited overlap between the "
                "resume dataset and the selected job requirements. "
                "Review the score distribution and skill extraction "
                "before changing the scoring formula."
            )

    
        histogram_fig = px.histogram(
            ranking_df,
            x="Combined_Score",
            nbins=30,
            title="Distribution of Candidate Combined Scores",
            labels={
                "Combined_Score": "Combined Score (out of 100)"
            }
        )

        histogram_fig.add_vline(
            x=selected_score,
            line_dash="dash",
            line_width=3,
            annotation_text=f"Selected: {selected_score:.2f}",
            annotation_position="top"
        )

        histogram_fig.add_vline(
            x=overall_average,
            line_dash="dot",
            line_width=2,
            annotation_text=f"Average: {overall_average:.2f}",
            annotation_position="bottom"
        )

        histogram_fig.update_layout(
            xaxis_title="Combined Score (out of 100)",
            yaxis_title="Number of Candidates",
            xaxis_range=[0, 100],
            height=430
        )

        st.plotly_chart(
            histogram_fig,
            use_container_width=True
        )




        
        # -------------------------------------------------
        # 8D. FINAL SCORE SUMMARY
        # -------------------------------------------------
        st.divider()
        st.subheader("📋 Final Score Summary")

        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

        summary_col1.metric(
            "Required Coverage",
            f"{candidate['Required_Coverage']:.2f}%"
        )
        summary_col2.metric(
            "Preferred Coverage",
            f"{candidate['Preferred_Coverage']:.2f}%"
        )
        summary_col3.metric(
            "Text Similarity",
            f"{candidate['Text_Similarity']:.2f}%"
        )
        summary_col4.metric(
            "Combined Score",
            f"{candidate['Combined_Score']:.2f}/100"
        )

        st.caption(
            "Note: These scores measure overlap with the selected job "
            "description and its configured skill list. They should support, "
            "not replace, human review of the full resume."
        )
