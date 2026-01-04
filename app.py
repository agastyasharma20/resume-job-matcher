import streamlit as st
import pdfplumber
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords

# Download stopwords (only first time)
nltk.download("stopwords")

# Page config
st.set_page_config(
    page_title="AI Resume–Job Matching System",
    layout="centered"
)

# App Title
st.title("AI Resume–Job Matching & Skill Gap Analyzer")
st.write(
    "This system analyzes how well a resume matches a given job description, "
    "identifies skill gaps, and provides actionable improvement suggestions."
)

# Inputs
resume_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("📝 Paste Job Description")

analyze_btn = st.button("🔍 Analyze Resume")

# ------------------ Helper Functions ------------------ #

def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text


def clean_text(text):
    text = text.lower()
    stop_words = set(stopwords.words("english"))
    words = text.split()
    words = [w for w in words if w.isalpha() and w not in stop_words]
    return " ".join(words)

# ------------------ Main Logic ------------------ #

if analyze_btn:
    st.markdown("---")

    if resume_file is None or job_description.strip() == "":
        st.warning("⚠️ Please upload a resume and paste a job description.")
    else:
        # Extract & clean text
        resume_text = extract_text_from_pdf(resume_file)
        clean_resume = clean_text(resume_text)
        clean_jd = clean_text(job_description)

        # TF-IDF & similarity
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([clean_resume, clean_jd])

        similarity_score = cosine_similarity(
            vectors[0:1], vectors[1:2]
        )[0][0]

        match_percentage = round(similarity_score * 100, 2)

        # Display Match Score
        st.subheader("📊 Resume–Job Match Score")
        st.success(
            f"Your resume matches **{match_percentage}%** of the job requirements."
        )

        # Skill Gap Analysis
        resume_words = set(clean_resume.split())
        jd_words = set(clean_jd.split())
        missing_skills = list(jd_words - resume_words)

        high = missing_skills[:5]
        medium = missing_skills[5:10]
        low = missing_skills[10:15]

        st.subheader("🧠 Identified Skill Gaps")

        st.write("### 🔴 High Priority (Critical for this role)")
        st.write(", ".join(high) if high else "None")

        st.write("### 🟡 Medium Priority (Good to have)")
        st.write(", ".join(medium) if medium else "None")

        st.write("### 🟢 Low Priority (Optional / Nice to have)")
        st.write(", ".join(low) if low else "None")

        # Improvement Suggestions
        st.subheader("✅ Improvement Suggestions")

        if match_percentage < 50:
            st.info(
                "Your resume needs significant improvement. "
                "Focus on adding missing core skills, relevant experience, "
                "and aligning keywords with the job description."
            )
        elif match_percentage < 75:
            st.info(
                "Your resume partially matches the role. "
                "Improve skill alignment, add relevant projects, "
                "and optimize keywords for ATS systems."
            )
        else:
            st.info(
                "Your resume is well aligned with the job. "
                "Minor refinements and clearer impact statements "
                "can further improve your chances."
            )

# Footer
st.markdown("---")
st.caption(
    "Built for GDG Hackathon | Powered by NLP & Google Cloud–ready architecture"
)
