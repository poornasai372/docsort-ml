import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

STOP_WORDS: set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
    # Common document / date / formatting noise
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
    "date", "page", "total", "number", "amount", "name", "per", "day", "month", "year",
    "usd", "inr", "eur", "gbp", "rs", "www", "http", "https", "com", "org", "net",
    "pdf", "txt", "docx", "doc", "csv", "sample", "file", "document", "documents",
}

SEED_CATEGORIES: dict[str, list[str]] = {
    "School Documents": [
        "homework assignment due date student name grade teacher classroom syllabus",
        "lecture notes chapter summary midterm exam final exam study guide university college",
        "course curriculum semester credit hours professor office hours academic calendar",
        "lab report experiment hypothesis methodology results conclusion biology chemistry physics",
        "math calculus algebra geometry worksheet problem set equation theorem proof",
        "essay thesis statement bibliography citations literature review history class",
        "report card transcript GPA semester grades honor roll school district",
    ],
    "Finance & Bills": [
        "invoice amount due payment due date billing period account number total balance",
        "bank statement checking savings account deposit withdrawal transaction interest rate",
        "electricity water gas utility bill kilowatt hours meter reading autopay",
        "tax return W2 1099 IRS deduction taxable income refund filing",
        "receipt subtotal sales tax total paid credit card visa mastercard",
        "budget expense report reimbursement payroll salary direct deposit paystub",
    ],
    "Work & Projects": [
        "meeting minutes agenda action items attendees follow up next steps",
        "project proposal roadmap milestone deliverables timeline stakeholder",
        "resume curriculum vitae work experience skills education references",
        "quarterly business review KPI metrics revenue growth strategy presentation",
        "offer letter employment contract onboarding employee handbook HR policy",
        "sprint planning standup ticket backlog jira release notes deployment",
    ],
    "Medical & Health": [
        "patient diagnosis prescription medication dosage pharmacy refill doctor",
        "lab test results blood panel cholesterol glucose normal range physician",
        "medical insurance claim explanation of benefits copay deductible provider",
        "vaccination immunization record clinic hospital appointment discharge summary",
        "dental checkup vision exam optometry health screening",
    ],
    "Legal & Contracts": [
        "lease agreement landlord tenant monthly rent security deposit term",
        "non-disclosure agreement NDA confidential information party obligations",
        "terms of service privacy policy liability indemnification governing law",
        "contract signature effective date witness notary arbitration clause",
        "warranty certificate terms conditions coverage claim",
    ],
    "Personal & Travel": [
        "flight itinerary boarding pass airline confirmation number departure arrival gate",
        "hotel reservation check-in check-out booking confirmation room rate",
        "travel itinerary passport visa vacation trip packing list",
        "grocery list recipe ingredients cooking instructions baking",
        "journal diary personal reflection goals",
    ],
    "Technical & Code": [
        "API documentation endpoint request response JSON authentication token",
        "server log error exception stack trace debugging timeout",
        "database schema SQL query table index migration",
        "software architecture README installation dependencies configuration",
    ],
}

SparseVec = dict[str, float]


def extract_text(filename: str, content: bytes) -> str:
    """Extract readable text from uploaded bytes based on file extension."""
    ext = Path(filename).suffix.lower()
    extracted = ""

    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            extracted = "\n".join(pages).strip()
        except Exception:
            extracted = ""
    elif ext == ".docx":
        try:
            doc = DocxDocument(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            extracted = "\n".join(paragraphs).strip()
        except Exception:
            extracted = ""
    else:
        for encoding in ("utf-8", "utf-16", "latin-1"):
            try:
                extracted = content.decode(encoding).strip()
                break
            except UnicodeDecodeError:
                continue

    stem_tokens = re.sub(r"[_\-.]+", " ", Path(filename).stem)
    if extracted:
        return f"{stem_tokens} {extracted}".strip()
    return stem_tokens.strip()


def _tokenize(text: str) -> list[str]:
    """Tokenize into clean alphabetic unigrams and bigrams excluding stop words."""
    words = [
        w for w in re.findall(r"[a-zA-Z]{3,}", text.lower()) if w not in STOP_WORDS
    ]
    bigrams = [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def _compute_tfidf(texts: list[str]) -> list[SparseVec]:
    """Compute L2-normalized sublinear TF-IDF sparse vectors in pure Python."""
    tokenized = [_tokenize(t) for t in texts]
    n_docs = len(tokenized)
    df: Counter[str] = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    vectors: list[SparseVec] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        vec: SparseVec = {}
        norm_sq = 0.0
        for term, count in tf.items():
            idf = math.log((1 + n_docs) / (1 + df[term])) + 1.0
            weight = (1.0 + math.log(count)) * idf
            vec[term] = weight
            norm_sq += weight * weight

        norm = math.sqrt(norm_sq)
        if norm > 0:
            for term in vec:
                vec[term] /= norm
        vectors.append(vec)
    return vectors


def _cosine_sim(a: SparseVec, b: SparseVec) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(val * b.get(term, 0.0) for term, val in a.items())


def _mean_centroid(vecs: list[SparseVec]) -> SparseVec:
    if not vecs:
        return {}
    sums: dict[str, float] = defaultdict(float)
    for vec in vecs:
        for term, val in vec.items():
            sums[term] += val
    n = float(len(vecs))
    norm_sq = sum((val / n) ** 2 for val in sums.values())
    norm = math.sqrt(norm_sq)
    if norm == 0:
        return {}
    return {term: (val / n) / norm for term, val in sums.items()}


def _top_terms(vec: SparseVec, top_n: int = 4, unigrams_only: bool = False) -> list[str]:
    items = vec.items()
    if unigrams_only:
        items = [(k, v) for k, v in items if " " not in k]
    return [term for term, _ in sorted(items, key=lambda x: x[1], reverse=True)[:top_n]]


def _sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip()
    return cleaned or "Uncategorized"


def _agglomerative_cosine(
    vectors: list[SparseVec], merge_threshold: float = 0.075
) -> list[int]:
    """
    Bottom-up agglomerative clustering using centroid cosine similarity.
    Merges documents that share meaningful topic similarity without forcing
    unrelated documents together or splitting similar documents apart.
    """
    n = len(vectors)
    if n <= 1:
        return [0] * n

    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    centroids: dict[int, SparseVec] = {i: vectors[i] for i in range(n)}

    while len(clusters) > 1:
        cids = list(clusters.keys())
        best_pair: tuple[int, int] | None = None
        best_sim = -1.0

        for idx_a in range(len(cids)):
            ca = cids[idx_a]
            for idx_b in range(idx_a + 1, len(cids)):
                cb = cids[idx_b]
                sim = _cosine_sim(centroids[ca], centroids[cb])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (ca, cb)

        if best_pair is None or best_sim < merge_threshold:
            break

        ca, cb = best_pair
        clusters[ca].extend(clusters[cb])
        del clusters[cb]
        del centroids[cb]
        centroids[ca] = _mean_centroid([vectors[i] for i in clusters[ca]])

    labels = [0] * n
    for new_cid, (_, members) in enumerate(clusters.items()):
        for m in members:
            labels[m] = new_cid
    return labels


class DocumentSorter:
    """ML-based document classifier with unsupervised cluster discovery and online learning."""

    def __init__(self, learned_path: Path) -> None:
        self.learned_path = learned_path
        self.learned_examples: dict[str, list[str]] = self._load_learned()

    def _load_learned(self) -> dict[str, list[str]]:
        if self.learned_path.exists():
            try:
                data = json.loads(self.learned_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {str(k): list(v) for k, v in data.items()}
            except Exception:
                pass
        return {}

    def _save_learned(self) -> None:
        self.learned_path.parent.mkdir(parents=True, exist_ok=True)
        self.learned_path.write_text(
            json.dumps(self.learned_examples, indent=2), encoding="utf-8"
        )

    def learn(self, text: str, folder: str) -> None:
        """Record a user-corrected document into the training set for future sorting."""
        folder = _sanitize_folder_name(folder)
        snippet = text[:2000].strip()
        if not snippet:
            return
        bucket = self.learned_examples.setdefault(folder, [])
        if snippet not in bucket:
            bucket.append(snippet)
            if len(bucket) > 50:
                bucket.pop(0)
            self._save_learned()

    def reset_learned(self) -> None:
        self.learned_examples = {}
        if self.learned_path.exists():
            self.learned_path.unlink()

    def get_known_categories(self) -> list[str]:
        cats = list(SEED_CATEGORIES.keys())
        for k in self.learned_examples:
            if k not in cats:
                cats.append(k)
        return cats

    def sort_batch(
        self, documents: list[dict[str, Any]], mode: str = "cluster"
    ) -> list[dict[str, Any]]:
        if not documents:
            return []
        if mode == "smart":
            return self._smart_classify_and_discover(documents)
        return self._cluster_documents(documents)

    def _smart_classify_and_discover(
        self, documents: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        category_texts: dict[str, list[str]] = {
            k: list(v) for k, v in SEED_CATEGORIES.items()
        }
        for cat, examples in self.learned_examples.items():
            category_texts.setdefault(cat, []).extend(examples)

        corpus_texts: list[str] = []
        corpus_labels: list[str] = []
        for cat, texts in category_texts.items():
            for t in texts:
                corpus_texts.append(t)
                corpus_labels.append(cat)

        doc_texts = [d["text"] or d["filename"] for d in documents]
        all_vecs = _compute_tfidf(corpus_texts + doc_texts)
        n_ref = len(corpus_texts)
        ref_vecs = all_vecs[:n_ref]
        doc_vecs = all_vecs[n_ref:]

        categories = sorted(category_texts.keys())
        centroids: dict[str, SparseVec] = {}
        for cat in categories:
            cat_vecs = [ref_vecs[i] for i, lbl in enumerate(corpus_labels) if lbl == cat]
            centroids[cat] = _mean_centroid(cat_vecs)

        results: list[dict[str, Any]] = []
        unknown_indices: list[int] = []
        similarity_threshold = 0.085

        for i, doc in enumerate(documents):
            dvec = doc_vecs[i]
            best_cat = categories[0]
            best_score = -1.0
            for cat in categories:
                score = _cosine_sim(dvec, centroids[cat])
                if score > best_score:
                    best_score = score
                    best_cat = cat

            keywords = _top_terms(dvec, top_n=4, unigrams_only=True)
            if best_score >= similarity_threshold:
                confidence = min(0.99, round(0.45 + best_score * 1.4, 2))
                results.append(
                    {
                        "id": doc["id"],
                        "folder": best_cat,
                        "confidence": confidence,
                        "keywords": keywords,
                        "method": "ML Classifier",
                    }
                )
            else:
                unknown_indices.append(i)
                results.append(
                    {
                        "id": doc["id"],
                        "folder": "General Documents",
                        "confidence": 0.4,
                        "keywords": keywords,
                        "method": "ML Fallback",
                    }
                )

        if len(unknown_indices) >= 2:
            unknown_docs = [documents[i] for i in unknown_indices]
            clustered = self._cluster_documents(unknown_docs, prefix="Discovered: ")
            for idx, cres in zip(unknown_indices, clustered):
                results[idx] = cres

        return results

    def _cluster_documents(
        self, documents: list[dict[str, Any]], prefix: str = ""
    ) -> list[dict[str, Any]]:
        n_docs = len(documents)
        doc_texts = [d["text"] or d["filename"] for d in documents]
        doc_vecs = _compute_tfidf(doc_texts)

        if n_docs == 1:
            kws = _top_terms(doc_vecs[0], top_n=3, unigrams_only=True)
            label = " & ".join(w.title() for w in kws[:2]) if kws else "General"
            return [
                {
                    "id": documents[0]["id"],
                    "folder": _sanitize_folder_name(f"{prefix}{label}"),
                    "confidence": 0.75,
                    "keywords": kws,
                    "method": "ML Clustering",
                }
            ]

        labels = _agglomerative_cosine(doc_vecs, merge_threshold=0.075)

        cluster_names: dict[int, str] = {}
        cluster_centroids: dict[int, SparseVec] = {}
        for cid in sorted(set(labels)):
            member_vecs = [doc_vecs[i] for i, lbl in enumerate(labels) if lbl == cid]
            centroid = _mean_centroid(member_vecs)
            cluster_centroids[cid] = centroid
            top_kws = _top_terms(centroid, top_n=2, unigrams_only=True)
            name = " & ".join(w.title() for w in top_kws) if top_kws else f"Group {cid + 1}"
            cluster_names[cid] = _sanitize_folder_name(f"{prefix}{name}")

        results: list[dict[str, Any]] = []
        for i, doc in enumerate(documents):
            cid = labels[i]
            sim_to_center = _cosine_sim(doc_vecs[i], cluster_centroids[cid])
            confidence = round(min(0.98, max(0.55, 0.45 + sim_to_center * 0.65)), 2)
            kws = _top_terms(doc_vecs[i], top_n=4, unigrams_only=True)
            results.append(
                {
                    "id": doc["id"],
                    "folder": cluster_names[cid],
                    "confidence": confidence,
                    "keywords": kws,
                    "method": "ML Clustering",
                }
            )
        return results
