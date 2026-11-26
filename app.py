import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")

st.title("🤖 AI-Powered Resume Analyzer & Job Matcher")
st.write("Upload your resume and compare it with a job description.")


# =====================================
# 2. SESSION STATE
# =====================================

if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None


# =====================================
# 3. SKILLS DATABASE
# =====================================

skills_list = [
    "Python",
    "Java",
    "C",
    "C++",
    "SQL",
    "Machine Learning",
    "Deep Learning",
    "Data Analysis",
    "Pandas",
    "NumPy",
    "Matplotlib",
    "Power BI",
    "Excel",
    "HTML",
    "CSS",
    "JavaScript",
    "TensorFlow",
    "PyTorch",
    "Scikit-learn",
]


# =====================================
# 4. LOAD SEMANTIC MODEL
# =====================================


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# =====================================
# 5. RESUME UPLOAD
# =====================================

uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

if uploaded_file is not None:

    # =====================================
    # 6. EXTRACT RESUME TEXT
    # =====================================

    pdf_reader = PdfReader(uploaded_file)

    resume_text = ""

    for page in pdf_reader.pages:
        resume_text += page.extract_text() or ""

    st.success("Resume uploaded successfully!")

    # =====================================
    # 7. DETECT SKILLS
    # =====================================

    resume_lower = resume_text.lower()

    detected_skills = [skill for skill in skills_list if skill.lower() in resume_lower]

    st.subheader("🛠️ Skills Detected in Resume")

    if detected_skills:
        st.write(detected_skills)
    else:
        st.warning("No recognized skills found.")

    # =====================================
    # 8. JOB DESCRIPTION
    # =====================================

    st.subheader("💼 Job Description")

    job_description = st.text_area("Paste the Job Description here")

    if job_description.strip():

        # Reset previous analysis if JD changes
        if (
            st.session_state.analysis_results is not None
            and st.session_state.analysis_results["job_description"] != job_description
        ):
            st.session_state.analyzed = False
            st.session_state.analysis_results = None

        # =====================================
        # 9. ANALYZE BUTTON
        # =====================================

        if st.button("Analyze Resume"):

            job_lower = job_description.lower()

            # Required Skills
            required_skills = [
                skill for skill in skills_list if skill.lower() in job_lower
            ]

            # Matched Skills
            matched_skills = [
                skill for skill in detected_skills if skill in required_skills
            ]

            # Missing Skills
            missing_skills = [
                skill for skill in required_skills if skill not in detected_skills
            ]

            # Keyword Match Score
            if required_skills:
                match_score = (len(matched_skills) / len(required_skills)) * 100
            else:
                match_score = 0

            # TF-IDF Similarity
            similarity_score = 0

            try:
                documents = [resume_text, job_description]

                vectorizer = TfidfVectorizer()

                tfidf_matrix = vectorizer.fit_transform(documents)

                similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

                similarity_score = similarity[0][0] * 100

            except ValueError:
                st.warning("Unable to calculate TF-IDF similarity.")

            # Semantic Similarity
            semantic_score = 0

            try:
                model = load_model()

                resume_embedding = model.encode(resume_text)

                job_embedding = model.encode(job_description)

                semantic_similarity = cosine_similarity(
                    [resume_embedding], [job_embedding]
                )

                semantic_score = semantic_similarity[0][0] * 100

            except Exception as e:
                st.warning(f"Unable to calculate semantic similarity: {e}")

            # Store results in Session State
            st.session_state.analysis_results = {
                "job_description": job_description,
                "detected_skills": detected_skills,
                "required_skills": required_skills,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "match_score": match_score,
                "similarity_score": similarity_score,
                "semantic_score": semantic_score,
            }

            st.session_state.analyzed = True

        # =====================================
        # 10. DISPLAY ANALYSIS RESULTS
        # =====================================

        if st.session_state.analyzed:

            results = st.session_state.analysis_results

            detected_skills = results["detected_skills"]
            matched_skills = results["matched_skills"]
            missing_skills = results["missing_skills"]

            match_score = results["match_score"]
            similarity_score = results["similarity_score"]
            semantic_score = results["semantic_score"]

            st.subheader("📊 Skill Analysis")

            col1, col2 = st.columns(2)

            with col1:
                st.success("Matched Skills")
                st.write(matched_skills)

            with col2:
                st.error("Missing Skills")
                st.write(missing_skills)

            # Keyword Score
            st.subheader("📈 Keyword Match Score")

            st.metric("Keyword Match", f"{match_score:.1f}%")

            st.progress(int(match_score))

            # Recommendations
            st.subheader("🎯 Recommended Skills to Learn")

            if missing_skills:
                for skill in missing_skills:
                    st.info(f"Consider learning: {skill}")
            else:
                st.success("Your resume covers all recognized required skills!")

            # TF-IDF
            st.subheader("📝 TF-IDF Text Similarity")

            st.metric("TF-IDF Similarity", f"{similarity_score:.1f}%")

            # Semantic Similarity
            st.subheader("🧠 Semantic Similarity")

            st.metric("Semantic Similarity", f"{semantic_score:.1f}%")

            st.subheader("📥 Download Analysis Report")

            if st.button("Generate PDF Report"):

                buffer = BytesIO()
                pdf = canvas.Canvas(buffer, pagesize=A4)

                width, height = A4
                y = height - 50

                # Report Title
                pdf.setFont("Helvetica-Bold", 18)
                pdf.drawString(50, y, "AI Resume Analysis Report")
                y -= 40

                # Analysis Scores
                pdf.setFont("Helvetica-Bold", 12)
                pdf.drawString(50, y, "Analysis Scores")
                y -= 25

                pdf.setFont("Helvetica", 11)
                pdf.drawString(50, y, f"Keyword Match Score: {match_score:.1f}%")
                y -= 20

                pdf.drawString(50, y, f"TF-IDF Similarity: {similarity_score:.1f}%")
                y -= 20

                pdf.drawString(50, y, f"Semantic Similarity: {semantic_score:.1f}%")
                y -= 40

                # Detected Skills
                pdf.setFont("Helvetica-Bold", 12)
                pdf.drawString(50, y, "Detected Skills")
                y -= 25

                pdf.setFont("Helvetica", 10)

                for skill in detected_skills:
                    if y < 50:
                        pdf.showPage()
                        y = height - 50
                        pdf.setFont("Helvetica", 10)

                    pdf.drawString(60, y, f"- {skill}")
                    y -= 18

                y -= 20

                # Missing Skills
                if y < 70:
                    pdf.showPage()
                    y = height - 50

                pdf.setFont("Helvetica-Bold", 12)
                pdf.drawString(50, y, "Missing Skills")
                y -= 25

                pdf.setFont("Helvetica", 10)

                for skill in missing_skills:
                    if y < 50:
                        pdf.showPage()
                        y = height - 50
                        pdf.setFont("Helvetica", 10)

                    pdf.drawString(60, y, f"- {skill}")
                    y -= 18

                # Finish PDF
                pdf.save()

                st.session_state.pdf_report = buffer.getvalue()

                st.success("PDF report generated successfully!")

            # Show download button outside Generate button
            if "pdf_report" in st.session_state:
                st.download_button(
                    label="⬇️ Download PDF",
                    data=st.session_state.pdf_report,
                    file_name="Resume_Analysis_Report.pdf",
                    mime="application/pdf",
                )


else:
    st.session_state.analyzed = False
    st.session_state.analysis_results = None
    st.info("Please upload your resume to continue.")
