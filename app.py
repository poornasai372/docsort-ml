import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from classifier import DocumentSorter, _sanitize_folder_name, extract_text

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
    RUNTIME_DIR = Path(tempfile.gettempdir()) / "docsort"
else:
    RUNTIME_DIR = BASE_DIR

SORTED_DIR = RUNTIME_DIR / "sorted_documents"
DATA_DIR = RUNTIME_DIR / "data"
METADATA_FILE = DATA_DIR / "metadata.json"
LEARNED_FILE = DATA_DIR / "learned_examples.json"
USERS_FILE = DATA_DIR / "users.json"
SECRET_FILE = DATA_DIR / "secret.key"

SORTED_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ML Document Sorter")
sorter = DocumentSorter(LEARNED_FILE)

SESSION_COOKIE = "docsort_session"


def _get_secret_key() -> bytes:
    if SECRET_FILE.exists():
        return SECRET_FILE.read_bytes()
    key = secrets.token_bytes(32)
    SECRET_FILE.write_bytes(key)
    return key


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()


def _load_users() -> dict[str, dict[str, str]]:
    if USERS_FILE.exists():
        try:
            return json.loads(USERS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_users(users: dict[str, dict[str, str]]) -> None:
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def _sign_session(username: str) -> str:
    sig = hmac.new(_get_secret_key(), username.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{username}|{sig}"


def _verify_session(token: str | None) -> str | None:
    if not token or "|" not in token:
        return None
    username, sig = token.rsplit("|", 1)
    expected = hmac.new(_get_secret_key(), username.encode("utf-8"), hashlib.sha256).hexdigest()
    if hmac.compare_digest(sig, expected) and username in _load_users():
        return username
    return None


def _require_user(docsort_session: str | None = Cookie(default=None)) -> str:
    user = _verify_session(docsort_session)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def _load_metadata() -> list[dict[str, Any]]:
    if METADATA_FILE.exists():
        try:
            return json.loads(METADATA_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_metadata(records: list[dict[str, Any]]) -> None:
    METADATA_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _unique_target_path(folder_dir: Path, filename: str) -> Path:
    safe_name = Path(filename).name or "document.txt"
    candidate = folder_dir / safe_name
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        alt = folder_dir / f"{stem}_{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1


def _build_state_response() -> dict[str, Any]:
    records = _load_metadata()
    folders: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        folders.setdefault(rec["folder"], []).append(rec)

    folder_summaries = [
        {
            "name": name,
            "count": len(items),
            "documents": items,
        }
        for name, items in sorted(folders.items(), key=lambda x: (-len(x[1]), x[0]))
    ]
    return {
        "total_documents": len(records),
        "total_folders": len(folder_summaries),
        "known_categories": sorter.get_known_categories(),
        "folders": folder_summaries,
    }


def _process_and_store(
    raw_items: list[tuple[str, bytes]], mode: str = "cluster"
) -> dict[str, Any]:
    records = _load_metadata()
    now = datetime.now(timezone.utc).isoformat()

    new_items: list[dict[str, Any]] = []
    for filename, content in raw_items:
        text = extract_text(filename, content)
        new_items.append(
            {
                "id": uuid.uuid4().hex[:10],
                "filename": Path(filename).name or "document.txt",
                "content": content,
                "text": text,
                "size_bytes": len(content),
            }
        )

    if mode == "cluster":
        unpinned = [r for r in records if r.get("method") != "User Taught ML"]
        batch = [
            {
                "id": r["id"],
                "filename": r["filename"],
                "text": r.get("preview", ""),
            }
            for r in unpinned
        ] + [
            {
                "id": item["id"],
                "filename": item["filename"],
                "text": item["text"],
            }
            for item in new_items
        ]
        predictions = sorter.sort_batch(batch, mode="cluster")
        pred_by_id = {p["id"]: p for p in predictions}

        # Relocate any existing unpinned documents whose cluster folder changed
        for rec in unpinned:
            pred = pred_by_id[rec["id"]]
            new_folder = _sanitize_folder_name(pred["folder"])
            old_folder = rec["folder"]
            if new_folder != old_folder:
                old_path = SORTED_DIR / old_folder / rec["filename"]
                new_dir = SORTED_DIR / new_folder
                new_dir.mkdir(parents=True, exist_ok=True)
                new_path = _unique_target_path(new_dir, rec["filename"])
                if old_path.exists():
                    shutil.move(str(old_path), str(new_path))
                    old_dir = SORTED_DIR / old_folder
                    if old_dir.exists() and not any(old_dir.iterdir()):
                        old_dir.rmdir()
                rec["filename"] = new_path.name
                rec["folder"] = new_folder
            rec["confidence"] = pred["confidence"]
            rec["keywords"] = pred["keywords"]
            rec["method"] = pred["method"]
    else:
        predictions = sorter.sort_batch(new_items, mode=mode)
        pred_by_id = {p["id"]: p for p in predictions}

    for item in new_items:
        pred = pred_by_id[item["id"]]
        folder_name = _sanitize_folder_name(pred["folder"])
        folder_dir = SORTED_DIR / folder_name
        folder_dir.mkdir(parents=True, exist_ok=True)

        dest = _unique_target_path(folder_dir, item["filename"])
        dest.write_bytes(item["content"])

        records.append(
            {
                "id": item["id"],
                "filename": dest.name,
                "folder": folder_name,
                "confidence": pred["confidence"],
                "keywords": pred["keywords"],
                "method": pred["method"],
                "size_bytes": item["size_bytes"],
                "preview": item["text"][:3000],
                "created_at": now,
            }
        )

    _save_metadata(records)
    return _build_state_response()


class MoveRequest(BaseModel):
    doc_id: str
    target_folder: str


class AuthRequest(BaseModel):
    username: str
    password: str


@app.get("/login")
def login_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "login.html")


@app.post("/api/register")
def register(req: AuthRequest, response: Response) -> dict[str, str]:
    username = req.username.strip()
    if len(username) < 2 or len(req.password) < 4:
        raise HTTPException(status_code=400, detail="Username (2+ chars) and password (4+ chars) required.")
    users = _load_users()
    if username in users:
        raise HTTPException(status_code=409, detail="Username already exists.")
    salt = secrets.token_hex(16)
    users[username] = {"salt": salt, "hash": _hash_password(req.password, salt)}
    _save_users(users)
    response.set_cookie(SESSION_COOKIE, _sign_session(username), httponly=True, samesite="lax")
    return {"username": username}


@app.post("/api/login")
def login(req: AuthRequest, response: Response) -> dict[str, str]:
    username = req.username.strip()
    users = _load_users()
    record = users.get(username)
    if not record or not hmac.compare_digest(_hash_password(req.password, record["salt"]), record["hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    response.set_cookie(SESSION_COOKIE, _sign_session(username), httponly=True, samesite="lax")
    return {"username": username}


@app.post("/api/logout")
def logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@app.get("/api/me")
def me(user: str = Depends(_require_user)) -> dict[str, str]:
    return {"username": user}


@app.get("/", response_model=None)
def index(docsort_session: str | None = Cookie(default=None)) -> FileResponse | RedirectResponse:
    if not _verify_session(docsort_session):
        return RedirectResponse(url="/login", status_code=302)
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/documents")
def get_documents(_user: str = Depends(_require_user)) -> dict[str, Any]:
    return _build_state_response()


@app.post("/api/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    mode: str = Form("cluster"),
    _user: str = Depends(_require_user),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    raw_items: list[tuple[str, bytes]] = []
    for f in files:
        content = await f.read()
        raw_items.append((f.filename or "untitled.txt", content))

    return _process_and_store(raw_items, mode=mode)


@app.post("/api/move")
def move_document(req: MoveRequest, _user: str = Depends(_require_user)) -> dict[str, Any]:
    records = _load_metadata()
    target = _sanitize_folder_name(req.target_folder)
    if not target:
        raise HTTPException(status_code=400, detail="Invalid folder name.")

    found = None
    for rec in records:
        if rec["id"] == req.doc_id:
            found = rec
            break

    if not found:
        raise HTTPException(status_code=404, detail="Document not found.")

    old_path = SORTED_DIR / found["folder"] / found["filename"]
    new_dir = SORTED_DIR / target
    new_dir.mkdir(parents=True, exist_ok=True)
    new_path = _unique_target_path(new_dir, found["filename"])

    if old_path.exists():
        shutil.move(str(old_path), str(new_path))
        old_dir = SORTED_DIR / found["folder"]
        if old_dir.exists() and not any(old_dir.iterdir()):
            old_dir.rmdir()

    found["folder"] = target
    found["filename"] = new_path.name
    found["method"] = "User Taught ML"
    found["confidence"] = 1.0

    sorter.learn(found.get("preview", ""), target)
    _save_metadata(records)
    return _build_state_response()


@app.get("/api/download-zip")
def download_zip(_user: str = Depends(_require_user)) -> StreamingResponse:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in SORTED_DIR.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(SORTED_DIR)
                zf.write(file_path, arcname=str(arcname))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=sorted_documents.zip"},
    )


@app.post("/api/reset")
def reset_all(_user: str = Depends(_require_user)) -> dict[str, Any]:
    if METADATA_FILE.exists():
        METADATA_FILE.unlink()
    if SORTED_DIR.exists():
        for item in list(SORTED_DIR.iterdir()):
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                try:
                    item.unlink()
                except OSError:
                    pass
    SORTED_DIR.mkdir(parents=True, exist_ok=True)
    return _build_state_response()


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
