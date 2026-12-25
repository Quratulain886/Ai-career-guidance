# AI Career Guidance & Job Recommendation System

A Streamlit prototype with 17 career and job-support features powered by Google Gemini and a small scikit-learn career-classification demo.

## Features

1. User registration, login and guest mode
2. Career assessment
3. AI career finder
4. ML career prediction
5. Job search (sample dataset)
6. Skill-to-job matching
7. Resume analyzer (PDF/DOCX text extraction)
8. CV generator (DOCX download)
9. Cover letter generator
10. Skill gap analyzer
11. Learning roadmap
12. Interview preparation
13. Interview practice MCQ test
14. AI interview-answer feedback
15. Career guidance chatbot
16. Saved history
17. User dashboard

Language options: English, Urdu, Easy English and Roman Urdu.

## Important limitations

- The included job listings are sample records, not verified live vacancies.
- The career ML model is trained on a small illustrative dataset. Its confidence score is not real-world accuracy and should not be used as a high-stakes career decision.
- Resume PDF extraction reads selectable text; scanned PDFs need OCR, which is not included.
- AI output can be inaccurate. Verify important career, job and application information.
- Guest-mode activity is not saved permanently.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Add your Gemini API key as an environment variable:

   **Windows PowerShell**
   ```powershell
   $env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
   ```

   **macOS/Linux**
   ```bash
   export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
   ```

5. Run:

   ```bash
   streamlit run app.py
   ```

The app defaults to the `gemini-2.5-flash` model. If your Google AI Studio account uses another supported model, set `GEMINI_MODEL` to that model name.

## Deploy on Streamlit Community Cloud

1. Upload these project files to a GitHub repository.
2. In Streamlit Community Cloud, create a new app and select this repository.
3. Set the main file path to `app.py`.
4. In the app's Secrets settings, add:

   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```

5. Deploy.

**Never upload your real API key, `secrets.toml`, database file, passwords or private user data to GitHub.**

## Kaggle notebook note

The Kaggle notebook is useful for experimentation and model testing. This folder is the separate Streamlit application package for GitHub deployment. The app trains its small demo model from `career_data.csv` when needed, so a `.pkl` model file does not need to be committed.

## Database

SQLite creates `career_guidance.db` automatically at runtime. For a production multi-user application, use a managed database and add appropriate privacy, security, backup and account-management controls.
