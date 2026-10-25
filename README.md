# AI-Powered Resume Screening and Candidate Ranking System

An NLP-based resume screening system that extracts candidate skills, compares resumes with job descriptions, ranks candidates, and identifies skill gaps using Python, spaCy, TF-IDF, and Streamlit.

## Project Overview

Recruiters often receive hundreds of resumes for a single job opening. Manually reviewing each resume can be time-consuming.

This project automates the initial screening process by:

- Cleaning and preprocessing resume data.
- Extracting technical and professional skills using NLP.
- Parsing job descriptions and identifying required and preferred skills.
- Matching candidate skills against job requirements.
- Calculating TF-IDF and cosine similarity scores.
- Ranking candidates based on a combined scoring system.
- Identifying matched and missing skills.
- Presenting results through an interactive Streamlit dashboard.

## Key Features

- Resume preprocessing and cleaning.
- NLP-based skill extraction using spaCy PhraseMatcher.
- Support for five job roles.
- Required and preferred skill matching.
- TF-IDF-based text similarity.
- Automated candidate ranking.
- Candidate skill gap analysis.
- Interactive Streamlit dashboard.
- Downloadable candidate ranking reports.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| spaCy | NLP and skill extraction |
| Scikit-learn | TF-IDF and cosine similarity |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Streamlit | Interactive web application |
| Jupyter Notebook | Development and experimentation |

## Project Architecture

```text
FUTURE_ML_03/
│
├── app.py
│
├── data/
│   ├── raw/
│   │   ├── resume_dataset/
│   │   │   └── Resume.csv
│   │   └── job_descriptions.csv
│   │
│   └── processed/
│       ├── cleaned_resumes.csv
│       ├── preprocessed_resumes.csv
│       └── resumes_with_extracted_skills.csv
│
├── notebooks/
│   └── Resume_Screening.ipynb
│
├── models/
│
├── outputs/
│   ├── python_developer_final_ranking.csv
│   ├── data_scientist_final_ranking.csv
│   ├── hr_manager_final_ranking.csv
│   ├── graphic_designer_final_ranking.csv
│   ├── chef_final_ranking.csv
│   └── [corresponding skill gap reports]
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

The project uses a resume dataset containing 2,484 original resume records across 24 professional categories.

After preprocessing:

- Original resumes: 2,484
- Cleaned resumes: 2,481
- Removed records: 3
- Resume categories: 24

The project also uses five curated job descriptions:

1. Python Developer
2. Data Scientist
3. HR Manager
4. Graphic Designer
5. Chef

## Methodology

### 1. Resume Preprocessing

Resume text is cleaned by:

- Removing unnecessary whitespace.
- Decoding HTML entities.
- Converting text to lowercase.
- Removing empty resumes.
- Removing duplicate resume text.

spaCy is used for tokenization and lemmatization.

### 2. Skill Extraction

A custom skill dictionary is created with technical and professional skill categories.

spaCy PhraseMatcher identifies skill phrases in resumes and job descriptions.

The extraction system includes programming, data analysis, machine learning, NLP, databases, cloud technologies, professional skills, design, culinary skills, teaching, and IT skills.

### 3. Job Description Parsing

Each job description contains:

- Job title
- Job category
- Job description
- Required skills
- Preferred skills

The skill extraction system identifies relevant skill phrases from each description.

### 4. Skill Matching

Candidate skills are compared with the required and preferred skills of a selected job.

Required Skill Coverage:

Required Coverage = (Matched Required Skills / Total Required Skills) × 100

Preferred Skill Coverage:

Preferred Coverage = (Matched Preferred Skills / Total Preferred Skills) × 100

### 5. TF-IDF and Cosine Similarity

TF-IDF converts resume and job description text into numerical vectors.

Cosine similarity measures the textual similarity between a resume and a job description.

The resulting similarity score is converted into a percentage.

### 6. Combined Candidate Scoring

The system uses the following initial scoring weights:

- Required skill coverage: 70%
- Preferred skill coverage: 30%
- Skill score contribution to final score: 80%
- Text similarity contribution to final score: 20%

Skill Score:

Skill Score = (0.70 × Required Coverage) + (0.30 × Preferred Coverage)

Combined Score:

Combined Score = (0.80 × Skill Score) + (0.20 × Text Similarity)

Candidates are ranked in descending order of their combined scores.

These weights are initial design choices and have not been experimentally optimized.

### 7. Skill Gap Analysis

For each candidate, the system identifies:

- Matched required skills.
- Missing required skills.
- Matched preferred skills.
- Missing preferred skills.

This helps recruiters understand the strengths and skill gaps of individual candidates.

## Streamlit Application

The Streamlit dashboard provides:

- Job role selection.
- Total candidate count.
- Top candidate score.
- Required skill coverage.
- Text similarity score.
- Candidate ranking table.
- Candidate ID-based search.
- Individual candidate skill gap analysis.
- Resume skill display.
- Score breakdown.
- Candidate ranking CSV download.

## Installation and Execution

### Prerequisites

- Python 3.11 or compatible Python version
- VS Code
- Git

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/FUTURE_ML_03.git
cd FUTURE_ML_03
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the spaCy English language model

```bash
python -m spacy download en_core_web_sm
```

### 5. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Evaluation

The implementation was validated across five job roles.

| Validation | Result |
|---|---:|
| Candidates evaluated per role | 2,481 |
| Job roles evaluated | 5 |
| Unique candidates per role | 2,481 |
| Scores within 0–100 | Passed |
| Rankings in descending order | Passed |

These are implementation validation checks, not measurements of real-world hiring accuracy.

## Limitations

- Skill extraction depends on a predefined skill dictionary.
- Unlisted skills and alternative terminology may not be detected.
- TF-IDF measures lexical similarity and does not fully understand semantic meaning.
- Scoring weights are manually selected initial values.
- The system has not been validated against verified hiring outcomes.
- Resume category labels should not be treated as a definitive measure of candidate suitability.

This system is intended to support initial resume screening, not replace human recruitment decisions.

## Future Improvements

- Upload and parse PDF and DOCX resumes directly.
- Expand the skill dictionary.
- Add semantic similarity using sentence embeddings.
- Allow recruiters to create custom job descriptions.
- Evaluate ranking quality using human-reviewed relevance labels.
- Improve candidate explanations and reporting.

## Author

Developed as part of an internship project.

**Project:** AI-Powered Resume Screening and Candidate Ranking System  
**Repository:** FUTURE_ML_03
