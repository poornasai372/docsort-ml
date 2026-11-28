# DocSort — ML Document Organizer

DocSort is a lightweight web application that automatically groups and sorts uploaded documents into topic-based folders using Machine Learning — without requiring predefined categories.

## Features

- **Unsupervised Auto-Discovery (Default):** Computes sublinear TF-IDF vectors and clusters uploaded documents using bottom-up agglomerative cosine clustering (`_agglomerative_cosine`), automatically naming folders from each cluster's top keywords.
- **Seeded + Discovery Mode:** Optionally classifies against starter categories (`School Documents`, `Finance & Bills`, `Work & Projects`, `Medical & Health`, `Legal & Contracts`, `Personal & Travel`, `Technical & Code`) and clusters any unmatched documents into newly discovered folders.
- **Human-in-the-Loop Learning:** Moving a document to another folder (or a custom folder) teaches the ML model for future sorting.
- **Multi-Format Text Extraction:** Supports `.pdf` (`pypdf`), `.docx` (`python-docx`), and text-based formats (`.txt`, `.md`, `.csv`, `.json`, `.log`, `.html`, `.xml`).
- **Authentication & Session Security:** Includes `/login` with salted PBKDF2-SHA256 password hashing and HMAC-SHA256 signed `httponly` session cookies.
- **Export as ZIP:** Download all auto-sorted folders and files in one `sorted_documents.zip` archive.
- **Zero C-Extension ML Dependencies:** Pure-Python TF-IDF and clustering implementation in `classifier.py` (no `scipy` / `scikit-learn` DLL dependencies).

## Project Structure

```text
doc-sorter/
├── app.py               # FastAPI server, auth, file storage, and API routes
├── classifier.py        # Text extraction, TF-IDF, agglomerative clustering & ML learning
├── requirements.txt     # Python dependencies
├── start_website.bat    # One-click Windows launcher
├── Dockerfile           # Container config for Render / Railway
├── render.yaml          # Render Blueprint config
├── Procfile             # PaaS start command
├── vercel.json          # Vercel Python serverless routing
└── static/
    ├── index.html       # Main bento-grid workspace UI
    ├── login.html       # Sign In / Create Account UI
    ├── style.css        # Dark bento-grid styling
    └── app.js           # Frontend interactions & API calls
```

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** in your browser (or double-click `start_website.bat` on Windows).

## Deploy

- **Render / Railway:** Connect your GitHub repository — `render.yaml`, `Dockerfile`, and `Procfile` are ready out of the box.
- **Vercel:** `vercel.json` is configured for `@vercel/python` (runtime files are stored in `/tmp/docsort`).
