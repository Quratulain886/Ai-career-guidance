import os
import re
import json
import hmac
import hashlib
import sqlite3
from datetime import datetime
from io import BytesIO

import pandas as pd
import streamlit as st
from google import genai
from docx import Document
from PyPDF2 import PdfReader
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------
# APP CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Career Guidance System",
    page_icon="🎯",
    layout="wide"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "career_guidance.db")
CAREER_DATA_PATH = os.path.join(APP_DIR, "career_data.csv")
JOBS_DATA_PATH = os.path.join(APP_DIR, "jobs.csv")

LANGUAGES = ["English", "Urdu", "Easy English", "Roman Urdu"]

# ---------------------------------------------------------
# DATABASE
# ---------------------------------------------------------
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                feature_name TEXT NOT NULL,
                result TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interview_results (
                result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                score REAL NOT NULL,
                feedback TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                education TEXT,
                skills TEXT,
                interests TEXT,
                result TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()

def password_digest(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    ).hex()

def register_user(name, email, password):
    name, email = name.strip(), email.strip().lower()
    if not name or not email or len(password) < 8:
        return False, "Enter your name, email and a password of at least 8 characters."
    salt = os.urandom(16).hex()
    digest = password_digest(password, salt)
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users(name,email,password_hash,salt,created_at) VALUES(?,?,?,?,?)",
                (name, email, digest, salt, datetime.now().isoformat(timespec="seconds"))
            )
            conn.commit()
        return True, "Account created. You can now log in."
    except sqlite3.IntegrityError:
        return False, "This email is already registered."

def authenticate_user(email, password):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT user_id,name,email,password_hash,salt FROM users WHERE email=?",
            (email.strip().lower(),)
        ).fetchone()
    if not row:
        return None
    if hmac.compare_digest(password_digest(password, row[4]), row[3]):
        return {"user_id": row[0], "name": row[1], "email": row[2], "guest": False}
    return None

def save_history(feature, result):
    user = st.session_state.get("user")
    if not user or user.get("guest"):
        return
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO history(user_id,feature_name,result,created_at) VALUES(?,?,?,?)",
            (user["user_id"], feature, str(result)[:15000],
             datetime.now().isoformat(timespec="seconds"))
        )
        conn.commit()

def get_history():
    user = st.session_state.get("user")
    if not user or user.get("guest"):
        return pd.DataFrame(columns=["feature_name", "result", "created_at"])
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT feature_name,result,created_at FROM history WHERE user_id=? ORDER BY history_id DESC",
            conn, params=(user["user_id"],)
        )

def save_assessment(education, skills, interests, result):
    user = st.session_state.get("user")
    if not user or user.get("guest"):
        return
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO assessments(user_id,education,skills,interests,result,created_at) VALUES(?,?,?,?,?,?)",
            (user["user_id"], education, skills, interests, result,
             datetime.now().isoformat(timespec="seconds"))
        )
        conn.commit()

def save_interview_score(score, feedback):
    user = st.session_state.get("user")
    if not user or user.get("guest"):
        return
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO interview_results(user_id,score,feedback,created_at) VALUES(?,?,?,?)",
            (user["user_id"], float(score), str(feedback)[:5000],
             datetime.now().isoformat(timespec="seconds"))
        )
        conn.commit()

# ---------------------------------------------------------
# GEMINI AI
# ---------------------------------------------------------
def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "")
    try:
        if not api_key:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None

def ask_ai(prompt, language=None):
    client = get_gemini_client()
    if client is None:
        return (
            "Gemini API is not configured. Add GEMINI_API_KEY in "
            "Streamlit Cloud Secrets or your local .streamlit/secrets.toml."
        )
    selected_language = language or st.session_state.get("language", "English")
    language_instruction = {
        "English": "Answer in clear English.",
        "Urdu": "Answer in Urdu script.",
        "Easy English": "Answer in very simple, easy-to-understand English.",
        "Roman Urdu": "Answer in Roman Urdu."
    }.get(selected_language, "Answer in clear English.")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=f"{prompt}\n\nResponse language: {language_instruction}"
        )
        return (response.text or "The AI returned an empty response.").strip()
    except Exception as exc:
        return f"Gemini request failed: {exc}"

# ---------------------------------------------------------
# CAREER ML MODEL
# ---------------------------------------------------------
@st.cache_resource
def load_career_model():
    data = pd.read_csv(CAREER_DATA_PATH)
    feature_cols = ["Education", "Skills", "Interest"]
    X = data[feature_cols].astype(str)
    y = data["Career"].astype(str)
    preprocessor = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), feature_cols)]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ))
    ])
    model.fit(X, y)
    return model, data

def predict_career(education, skills, interest):
    model, _ = load_career_model()
    sample = pd.DataFrame([{
        "Education": education,
        "Skills": skills,
        "Interest": interest
    }])
    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    confidence = float(max(probabilities) * 100)
    return prediction, confidence

# ---------------------------------------------------------
# JOBS
# ---------------------------------------------------------
def load_jobs():
    return pd.read_csv(JOBS_DATA_PATH)

def match_jobs(user_skills):
    jobs_df = load_jobs()
    user_tokens = {x.strip().lower() for x in re.split(r"[,;]", user_skills) if x.strip()}
    rows = []
    for _, job in jobs_df.iterrows():
        required = {x.strip().lower() for x in str(job["Required Skills"]).split(",") if x.strip()}
        matched = sorted(user_tokens.intersection(required))
        percent = (len(matched) / len(required) * 100) if required else 0
        rows.append({
            "Job": job["Job"],
            "Location": job["Location"],
            "Level": job["Level"],
            "Matched Skills": ", ".join(matched) if matched else "None",
            "Matching Percentage": round(percent, 1)
        })
    return pd.DataFrame(rows).sort_values("Matching Percentage", ascending=False)

# ---------------------------------------------------------
# RESUME HELPERS
# ---------------------------------------------------------
def extract_resume(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    if suffix == ".pdf":
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        document = Document(uploaded_file)
        return "\n".join(p.text for p in document.paragraphs)
    raise ValueError("Please upload a PDF or DOCX resume.")

def make_cv_docx(name, email, content):
    doc = Document()
    doc.add_heading(name, 0)
    doc.add_paragraph(email)
    doc.add_heading("Professional CV", level=1)
    for line in content.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if clean.endswith(":") and len(clean) < 60:
            doc.add_heading(clean.rstrip(":"), level=2)
        else:
            doc.add_paragraph(clean)
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer

# ---------------------------------------------------------
# UI HELPERS
# ---------------------------------------------------------
def show_result(title, result, feature=None):
    st.subheader(title)
    st.markdown(result)
    if feature:
        save_history(feature, result)

def require_login_note():
    user = st.session_state.get("user")
    if not user or user.get("guest"):
        st.info("You are using Guest Mode. Log in to save your history.")
        return False
    return True

# ---------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------
init_database()
if "user" not in st.session_state:
    st.session_state.user = None
if "language" not in st.session_state:
    st.session_state.language = "English"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None

# ---------------------------------------------------------
# SIDEBAR: LOGIN + NAVIGATION
# ---------------------------------------------------------
st.sidebar.title("🎯 AI Career Guidance")
st.sidebar.caption("Career planning, AI tools and job preparation")

st.sidebar.selectbox("Language", LANGUAGES, key="language")

if st.session_state.user is None:
    auth_mode = st.sidebar.radio("Account", ["Login", "Register", "Skip Login"])
    if auth_mode == "Register":
        with st.sidebar.form("register_form"):
            reg_name = st.text_input("Full name")
            reg_email = st.text_input("Email")
            reg_password = st.text_input("Password (minimum 8 characters)", type="password")
            reg_submit = st.form_submit_button("Create account")
        if reg_submit:
            ok, message = register_user(reg_name, reg_email, reg_password)
            st.sidebar.success(message) if ok else st.sidebar.error(message)
    elif auth_mode == "Login":
        with st.sidebar.form("login_form"):
            login_email = st.text_input("Email")
            login_password = st.text_input("Password", type="password")
            login_submit = st.form_submit_button("Login")
        if login_submit:
            user = authenticate_user(login_email, login_password)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.sidebar.error("Invalid email or password.")
    else:
        if st.sidebar.button("Continue as Guest"):
            st.session_state.user = {"user_id": 0, "name": "Guest", "email": "", "guest": True}
            st.rerun()
else:
    st.sidebar.success(f"Signed in: {st.session_state.user['name']}")
    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.rerun()

pages = [
    "Dashboard",
    "Career Assessment",
    "AI Career Finder",
    "ML Career Prediction",
    "AI Job Search",
    "Smart Job Matching",
    "AI Resume Analyzer",
    "AI CV Generator",
    "Cover Letter Generator",
    "Skill Gap Analyzer",
    "Learning Roadmap",
    "AI Interview Preparation",
    "Interview Practice Test",
    "AI Answer Feedback",
    "Career Guidance Chatbot",
    "Saved History"
]
page = st.sidebar.selectbox("Go to feature", pages)

st.title("🎯 AI Career Guidance & Job Recommendation System")
st.caption("Explore careers, prepare for jobs and build your professional profile.")
st.divider()

# ---------------------------------------------------------
# PAGE 17: DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":
    user = st.session_state.user
    st.header("User Dashboard")
    st.write(f"Welcome, **{user['name'] if user else 'Guest'}**!")
    if user and not user.get("guest"):
        history_df = get_history()
        with get_connection() as conn:
            assessments = conn.execute(
                "SELECT COUNT(*) FROM assessments WHERE user_id=?", (user["user_id"],)
            ).fetchone()[0]
            interviews = conn.execute(
                "SELECT COUNT(*) FROM interview_results WHERE user_id=?", (user["user_id"],)
            ).fetchone()[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Saved Activities", len(history_df))
        c2.metric("Career Assessments", assessments)
        c3.metric("Interview Attempts", interviews)
        st.subheader("Recent Activity")
        st.dataframe(history_df.head(10), use_container_width=True)
    else:
        st.info("Log in to see your saved activities and personal dashboard.")
    st.subheader("Available Features")
    st.write("Career assessment • AI career finder • ML prediction • Job search • Resume tools • Interview preparation • Chatbot")

# ---------------------------------------------------------
# PAGE 2: CAREER ASSESSMENT
# ---------------------------------------------------------
elif page == "Career Assessment":
    st.header("Career Assessment")
    with st.form("assessment_form"):
        education = st.selectbox("Education", ["Computer Science", "IT", "Business", "Arts", "Science", "Other"])
        skills = st.text_input("Your skills (comma-separated)", "Python, Coding")
        interests = st.selectbox("Your interests", ["Technology", "Analysis", "Business", "Design", "Research", "Other"])
        submitted = st.form_submit_button("Get Career Recommendations")
    if submitted:
        prompt = f"""Act as a career advisor. Education: {education}. Skills: {skills}. Interests: {interests}.
Suggest five realistic career paths, explain why each may fit, list skills to build, and remind the user this is guidance rather than a guaranteed result."""
        result = ask_ai(prompt)
        show_result("Your Career Assessment", result, "Career Assessment")
        save_assessment(education, skills, interests, result)

# ---------------------------------------------------------
# PAGE 3: AI CAREER FINDER
# ---------------------------------------------------------
elif page == "AI Career Finder":
    st.header("AI Career Finder")
    career = st.text_input("Enter a career field", "Data Analyst")
    if st.button("Explore Career"):
        result = ask_ai(f"Explain the career {career}: role overview, typical tasks, education, skills, entry-level path, related roles and realistic challenges.")
        show_result("Career Information", result, "AI Career Finder")

# ---------------------------------------------------------
# PAGE 4: ML CAREER PREDICTION
# ---------------------------------------------------------
elif page == "ML Career Prediction":
    st.header("Machine Learning Career Prediction")
    st.warning("This is an educational prototype trained on a small sample dataset. Its prediction is not a validated career assessment.")
    education = st.selectbox("Education background", ["Computer Science", "IT", "Business", "Arts", "Science", "Other"])
    skills = st.text_input("Skills (use comma-separated words)", "Python, Coding")
    interest = st.selectbox("Main interest", ["Technology", "Analysis", "Business", "Design", "Research", "Other"])
    if st.button("Predict Suitable Career"):
        try:
            prediction, confidence = predict_career(education, skills, interest)
            st.success(f"Suggested career category: {prediction}")
            st.metric("Model confidence (not accuracy)", f"{confidence:.1f}%")
            save_history("ML Career Prediction", f"{prediction} ({confidence:.1f}%)")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# ---------------------------------------------------------
# PAGE 5: JOB SEARCH
# ---------------------------------------------------------
elif page == "AI Job Search":
    st.header("AI Job Search")
    st.info("This starter version searches a local sample jobs file. These are examples, not verified live vacancies.")
    query = st.text_input("Search job title or required skill", "Python")
    jobs_df = load_jobs()
    filtered = jobs_df[
        jobs_df["Job"].str.contains(query, case=False, na=False) |
        jobs_df["Required Skills"].str.contains(query, case=False, na=False)
    ]
    st.dataframe(filtered, use_container_width=True)
    if st.button("Ask AI for job-search advice"):
        result = ask_ai(f"Give a practical job search strategy for someone searching for {query}. Do not invent live vacancies or links.")
        show_result("Job Search Guidance", result, "AI Job Search")

# ---------------------------------------------------------
# PAGE 6: JOB MATCHING
# ---------------------------------------------------------
elif page == "Smart Job Matching":
    st.header("Smart Job Matching")
    user_skills = st.text_input("Enter your skills, separated by commas", "Python, SQL, Excel")
    if st.button("Find Matching Jobs"):
        result_df = match_jobs(user_skills)
        st.dataframe(result_df, use_container_width=True)
        save_history("Smart Job Matching", result_df.to_string(index=False))

# ---------------------------------------------------------
# PAGE 7: RESUME ANALYZER
# ---------------------------------------------------------
elif page == "AI Resume Analyzer":
    st.header("AI Resume Analyzer")
    uploaded = st.file_uploader("Upload your resume", type=["pdf", "docx"])
    if uploaded and st.button("Analyze Resume"):
        try:
            resume_text = extract_resume(uploaded)
            if not resume_text.strip():
                st.warning("No readable text found. The PDF may be scanned; OCR is not included.")
            else:
                result = ask_ai(f"""Review this resume. Identify strengths, unclear sections, missing details, relevant skill gaps and improvements. Do not invent facts or guarantee hiring outcomes.
Resume text:
{resume_text[:14000]}""")
                show_result("Resume Analysis", result, "AI Resume Analyzer")
        except Exception as exc:
            st.error(f"Could not read resume: {exc}")

# ---------------------------------------------------------
# PAGE 8: CV GENERATOR
# ---------------------------------------------------------
elif page == "AI CV Generator":
    st.header("AI CV Generator")
    with st.form("cv_form"):
        name = st.text_input("Full name")
        email = st.text_input("Email")
        education = st.text_area("Education")
        skills = st.text_area("Skills")
        experience = st.text_area("Experience (write None if you are a beginner)")
        projects = st.text_area("Projects")
        create_cv = st.form_submit_button("Generate CV")
    if create_cv:
        if not name.strip() or not email.strip():
            st.error("Name and email are required.")
        else:
            content = ask_ai(f"""Create clear professional CV content using ONLY the information below. Do not invent experience, dates, qualifications or achievements.
Name: {name}
Email: {email}
Education: {education}
Skills: {skills}
Experience: {experience}
Projects: {projects}
Use headings: Professional Summary, Education, Skills, Experience, Projects.""")
            st.markdown(content)
            docx_buffer = make_cv_docx(name, email, content)
            st.download_button("Download CV (DOCX)", docx_buffer, file_name="generated_cv.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            save_history("AI CV Generator", content)

# ---------------------------------------------------------
# PAGE 9: COVER LETTER
# ---------------------------------------------------------
elif page == "Cover Letter Generator":
    st.header("Cover Letter Generator")
    name = st.text_input("Your name")
    job_title = st.text_input("Job title")
    company = st.text_input("Company name")
    skills = st.text_area("Relevant skills and experience")
    if st.button("Generate Cover Letter"):
        result = ask_ai(f"""Write a professional cover letter for {name}, applying for {job_title} at {company}. Relevant details: {skills}. Do not invent experience or achievements.""")
        show_result("Your Cover Letter", result, "Cover Letter Generator")

# ---------------------------------------------------------
# PAGE 10: SKILL GAP
# ---------------------------------------------------------
elif page == "Skill Gap Analyzer":
    st.header("Skill Gap Analyzer")
    current_skills = st.text_area("Your current skills")
    desired_career = st.text_input("Your target career", "Software Developer")
    if st.button("Analyze Skill Gap"):
        result = ask_ai(f"Compare current skills ({current_skills}) with skills commonly needed for {desired_career}. Separate existing skills, missing skills and priority areas. Be realistic for a beginner.")
        show_result("Skill Gap Analysis", result, "Skill Gap Analyzer")

# ---------------------------------------------------------
# PAGE 11: ROADMAP
# ---------------------------------------------------------
elif page == "Learning Roadmap":
    st.header("Personalized Learning Roadmap")
    target_career = st.text_input("Target career", "Data Analyst")
    missing_skills = st.text_area("Skills you want to learn", "SQL, Python, Excel, Data Visualization")
    if st.button("Create Learning Roadmap"):
        result = ask_ai(f"Create a beginner-friendly 8-week learning roadmap for {target_career}. Skills to learn: {missing_skills}. Include weekly topics, small projects and free learning resource suggestions. Do not fabricate URLs.")
        show_result("Your Learning Roadmap", result, "Learning Roadmap")

# ---------------------------------------------------------
# PAGE 12: INTERVIEW PREPARATION
# ---------------------------------------------------------
elif page == "AI Interview Preparation":
    st.header("AI Interview Preparation")
    job_title = st.text_input("Job title", "Junior Python Developer")
    level = st.selectbox("Experience level", ["Student", "Beginner", "Entry Level", "Experienced"])
    if st.button("Generate Interview Questions"):
        result = ask_ai(f"Generate 10 interview questions for {job_title} at {level} level. Include technical, problem-solving and HR questions. Number them.")
        show_result("Interview Questions", result, "AI Interview Preparation")

# ---------------------------------------------------------
# PAGE 13: PRACTICE TEST
# ---------------------------------------------------------
elif page == "Interview Practice Test":
    st.header("Interview Practice Test")
    topic = st.text_input("Practice topic", "Python basics")
    if st.button("Generate 5 MCQs"):
        raw = ask_ai(f"""Create exactly 5 multiple-choice questions about {topic}. Return ONLY valid JSON array. Each item must have keys: question, options (object with A, B, C, D), answer (A/B/C/D), explanation.""")
        try:
            match = re.search(r"\[.*\]", raw, re.S)
            quiz = json.loads(match.group(0) if match else raw)
            if not isinstance(quiz, list) or not quiz:
                raise ValueError("No questions in JSON.")
            st.session_state.quiz_data = quiz
            st.rerun()
        except Exception:
            st.error("The AI response was not valid quiz JSON. Please generate again.")
            st.code(raw)
    quiz = st.session_state.quiz_data
    if quiz:
        with st.form("quiz_form"):
            answers = {}
            for idx, item in enumerate(quiz):
                st.markdown(f"**Q{idx+1}. {item['question']}**")
                options = item.get("options", {})
                labels = [f"{key}: {value}" for key, value in options.items()]
                answers[idx] = st.radio(f"Choose answer for Q{idx+1}", labels, key=f"quiz_{idx}")
            submit_quiz = st.form_submit_button("Submit Test")
        if submit_quiz:
            score = 0
            feedback_lines = []
            for idx, item in enumerate(quiz):
                selected = answers[idx].split(":")[0].strip()
                correct = str(item.get("answer", "")).strip().upper()
                if selected == correct:
                    score += 1
                feedback_lines.append(
                    f"Q{idx+1}: Correct answer {correct}. {item.get('explanation', '')}"
                )
            st.success(f"Your score: {score}/{len(quiz)}")
            feedback = "\n".join(feedback_lines)
            st.markdown(feedback)
            save_interview_score(score / len(quiz) * 100, feedback)
            save_history("Interview Practice Test", f"Score: {score}/{len(quiz)}")
            st.session_state.quiz_data = None

# ---------------------------------------------------------
# PAGE 14: ANSWER FEEDBACK
# ---------------------------------------------------------
elif page == "AI Answer Feedback":
    st.header("AI Interview Answer Feedback")
    question = st.text_area("Interview question")
    answer = st.text_area("Your answer")
    if st.button("Evaluate My Answer"):
        result = ask_ai(f"""Evaluate this interview answer constructively. Give strengths, missing points, clarity suggestions, an improved sample answer and a suggested score out of 10. Do not judge the person.
Question: {question}
Answer: {answer}""")
        show_result("Answer Feedback", result, "AI Answer Feedback")

# ---------------------------------------------------------
# PAGE 15: CHATBOT
# ---------------------------------------------------------
elif page == "Career Guidance Chatbot":
    st.header("Career Guidance Chatbot")
    st.caption("Ask about careers, education, skills, jobs or interview preparation.")
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.write(item["content"])
    user_message = st.chat_input("Ask a career-related question...")
    if user_message:
        st.session_state.chat_history.append({"role": "user", "content": user_message})
        with st.chat_message("user"):
            st.write(user_message)
        context = "\n".join(
            f"{m['role']}: {m['content']}" for m in st.session_state.chat_history[-8:]
        )
        answer = ask_ai("You are a helpful career guidance assistant. Stay focused on careers, education, skills, jobs and interviews.\n" + context)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.write(answer)
        save_history("Career Guidance Chatbot", f"Q: {user_message}\nA: {answer}")

# ---------------------------------------------------------
# PAGE 16: SAVED HISTORY
# ---------------------------------------------------------
elif page == "Saved History":
    st.header("Saved History")
    if require_login_note():
        history_df = get_history()
        if history_df.empty:
            st.info("No saved activity yet.")
        else:
            st.dataframe(history_df, use_container_width=True)
            csv_data = history_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download History CSV", csv_data, "career_history.csv", "text/csv")

st.sidebar.divider()
st.sidebar.caption("Prototype notice: AI output and sample job data should be checked before real-world decisions.")
