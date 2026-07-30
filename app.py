from flask import Flask, render_template, request
import os
import re
import joblib
import PyPDF2
import docx

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# APP SETUP
# =========================

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# =========================
# LOAD MODEL
# =========================

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# =========================
# TEXT EXTRACTION
# =========================

def extract_text(file_path):

    ext = os.path.splitext(file_path)[1].lower()

    try:

        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        elif ext == ".pdf":
            text = ""
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    if page.extract_text():
                        text += page.extract_text()
            return text

        elif ext == ".docx":
            doc = docx.Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs])

    except:
        return ""

    return ""

# =========================
# CLEAN TEXT
# =========================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

# =========================
# ML PREDICTION
# =========================

def predict_resume(text):

    vec = vectorizer.transform([text])

    prediction = model.predict(vec)[0]

    probability = model.predict_proba(vec)[0][1]

    return prediction, round(probability * 100, 2)

# =========================
# TF-IDF JOB MATCH (SAFE FIXED)
# =========================

def get_job_match_score(job_desc, resume_text):

    job_desc = job_desc.strip()
    resume_text = resume_text.strip()

    # 🚨 SAFETY CHECK (IMPORTANT)
    if job_desc == "" or resume_text == "":
        return 0.0

    tfidf = TfidfVectorizer(stop_words="english")

    docs = [job_desc, resume_text]

    matrix = tfidf.fit_transform(docs)

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )[0][0]

    return round(similarity * 100, 2)

# =========================
# ROUTES
# =========================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    # ✅ SAFE INPUT (IMPORTANT FIX)
    job_desc = request.form.get("job_desc", "").strip()

    print("DEBUG JOB DESC:", job_desc)  # 🔥 debug

    resumes = request.files.getlist("resumes")

    results = []

    for resume in resumes:

        filename = resume.filename

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        resume.save(file_path)

        resume_text = extract_text(file_path)

        if not resume_text:
            resume_text = "no data"

        clean_resume = clean_text(resume_text)
        clean_job = clean_text(job_desc)

        # ML prediction
        prediction, ml_score = predict_resume(clean_resume)

        # Job match
        job_score = get_job_match_score(clean_job, clean_resume)

        # Final score
        final_score = round((ml_score * 0.7) + (job_score * 0.3), 2)

        status = "Selected ✅" if prediction == 1 else "Not Selected ❌"

        results.append({
            "name": filename,
            "score": final_score,
            "ml_score": ml_score,
            "job_score": job_score,
            "status": status
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    return render_template("results.html", results=results)

# =========================
# RUN SERVER
# =========================

if __name__ == "__main__":
    app.run(debug=True, port=5000)